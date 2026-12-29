"""Batch 016 XGBoost with shared vector leaves, a task ID and a task-specific output mask."""

import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
import xgboost as xgb

from .config import SMALL_TASKS
from .data import Collator, TaskBatchSampler, load_data
from .engine import TopCheckpoints, append_metrics, evaluate, write_json
from .metrics import compute_rul_references, selection_score
from .model import NUMERIC_RUL_VALUES, dependency_info, numeric_rul_output
from .small_models import stat_features


THREADS = 4
CPU = torch.device("cpu")
RUL = torch.tensor(NUMERIC_RUL_VALUES, dtype=torch.float32)
OUTPUT_SIZE = len(NUMERIC_RUL_VALUES)
HEADS = {"cwru-v4": slice(0, 10), "cmapss-full": slice(0, OUTPUT_SIZE), "tep-v4": slice(0, 21)}
FEATURES = 168 + len(SMALL_TASKS)


def tree_features(batch):
    series = batch["series"]
    task_id = series.new_zeros((len(series), len(SMALL_TASKS)))
    task_id[:, SMALL_TASKS.index(batch["task"])] = 1
    return torch.cat([stat_features(series), task_id], dim=1).numpy()


def tree_params(config):
    return dict(tree_method="hist", device="cpu", nthread=THREADS, seed=config.seed,
                max_depth=6, eta=config.learning_rate, multi_strategy="multi_output_tree",
                num_target=OUTPUT_SIZE, base_score=0.0, max_cached_hist_node=32, disable_default_eval_metric=1)


def class_labels(task, targets):
    if task == "cmapss-full":
        return (targets[:, None] - RUL).abs().argmin(dim=1)
    if not torch.equal(targets.long().float(), targets):
        raise ValueError("Non-integer class")
    return targets.long()


def training_matrix(datasets, collator):
    """Preserve WindowDataset normalization and exactly the sampler's concatenation order."""
    n = sum(len(datasets[t]) for t in SMALL_TASKS)
    features = np.empty((n, FEATURES), dtype=np.float32)
    labels = {}
    offset = 0
    for task in SMALL_TASKS:
        batches = DataLoader(datasets[task], batch_size=1024, shuffle=False, collate_fn=collator)
        targets = []
        for batch in batches:
            x = tree_features(batch)
            features[offset:offset + len(x)] = x
            offset += len(x)
            targets.append(class_labels(task, batch["targets"]))
        y = torch.cat(targets).numpy()
        head = HEADS[task]
        if y.min() < 0 or y.max() >= head.stop - head.start:
            raise ValueError(f"Out-of-range {task} target")
        labels[task] = y
    if offset != n or not np.isfinite(features).all():
        raise ValueError("Invalid XGBoost feature matrix")
    # No scalar target. The objective supplies derivatives for all shared coordinates.
    return xgb.DMatrix(features, nthread=THREADS), labels


def sample_counts(sampler, epoch):
    """One tree per round. Repeated draws contribute identical repeated CE gradients."""
    sampler.set_epoch(epoch)
    indices = np.concatenate(list(sampler))
    return np.bincount(indices, minlength=int(sampler.sizes.sum())).astype(np.float32)


def masked_derivatives(margins, labels, counts):
    """Multiclass CE and its diagonal curvature bound restricted to the active task."""
    grad = np.zeros_like(margins)
    hess = np.zeros_like(margins)
    offset = 0
    for task, head in HEADS.items():
        target = labels[task]
        rows = slice(offset, offset + len(target))
        prob = softmax(margins[rows, head], axis=1)
        weight = counts[rows, None]
        hess[rows, head] = np.maximum(2 * prob * (1 - prob), 1e-16) * weight
        prob[np.arange(len(target)), target] -= 1
        grad[rows, head] = prob * weight
        offset += len(target)
    if margins.shape != (offset, OUTPUT_SIZE) or counts.shape != (offset,):
        raise ValueError("Unaligned training rows or output heads")
    return grad, hess


class JointTrees(torch.nn.Module):
    """Reuse the neural runs' evaluation, top-K validation policy and prediction export."""

    def __init__(self, booster):
        super().__init__()
        self.booster = booster

    def trainable_state(self):
        return {"ubj": bytes(self.booster.save_raw(raw_format="ubj"))}

    def forward(self, batch):
        features = tree_features(batch)
        margins = self.booster.inplace_predict(features, predict_type="margin")
        task = batch["task"]
        logits = torch.from_numpy(margins[:, HEADS[task]])
        targets = batch["targets"]
        if task == "cmapss-full":
            return numeric_rul_output(logits, targets, RUL)
        return {"loss": F.cross_entropy(logits, targets.long()), "predictions": logits.argmax(dim=-1)}


def evaluate_checkpoint(state, datasets, classes, config, output_dir=None):
    booster = xgb.Booster()
    booster.load_model(bytearray(state["parameters"]["ubj"]))
    booster.set_param({"device": "cpu", "nthread": THREADS})
    if booster.num_features() != FEATURES:
        raise ValueError("Checkpoint feature width mismatch")
    if booster.num_boosted_rounds() != state["epoch"]:
        raise ValueError("Boosting round mismatch in restored model")
    return evaluate(JointTrees(booster), datasets, Collator(None, config), None, classes,
                    config, CPU, output_dir)


def train(config, run):
    """Each 016 epoch supplies weighted rows for one joint tree, without early stopping."""
    started = time.perf_counter()
    run = Path(run)
    config.validate()
    if config.method != "small_xgboost" or config.early_stopping or config.selection_mode != "equal_relative":
        raise ValueError("XGBoost requires the 016 validation and stopping policy")
    params = tree_params(config)
    write_json(run / "device.json", {"device": "cpu", "precision": "fp32", "nthread": THREADS})
    write_json(run / "dependencies.json", {**dependency_info(), "xgboost": xgb.__version__})
    write_json(run / "backbone_sha256.json", {})
    write_json(run / "parameters.json", {"trainable": None, "total": None, "tree_params": params,
                                        "boosting_rounds": config.epochs})
    write_json(run / "adapter_groups.json", {
        "architecture": "shared_vector_leaf_xgboost", "input_width": FEATURES,
        "features": "168 window statistics + 3 task indicators", "task_indicator_order": list(SMALL_TASKS),
        "output_width": OUTPUT_SIZE, "shared_output": True,
        "site_count": 0, "tree_params": params, "objective": "masked_multiclass_cross_entropy",
        "heads": {k: [v.start, v.stop] for k, v in HEADS.items()},
        "numeric_rul_values": list(NUMERIC_RUL_VALUES), "rul": "cross_entropy_expectation",
    })
    datasets, manifest, classes, _ = load_data(config)
    write_json(run / "validation_manifest.json", manifest)
    sizes = {t: len(datasets["train"][t]) for t in config.tasks}
    sampler = TaskBatchSampler(list(sizes.values()), config.batch_size, config.seed, config.sampling)
    refs = compute_rul_references(datasets["train"], config.selection_rul_reference)
    selection = {"mode": config.selection_mode, "balance_weight": config.balance_weight,
                 "rul_references": refs}
    write_json(run / "sampling.json", {
        "policy": config.sampling, "train_sizes": sizes, "selection_policy": selection,
        "task_probabilities": dict(zip(config.tasks, sampler.probabilities.tolist())),
        "steps_per_epoch": 1, "max_steps": config.epochs, "batches_per_round": len(sampler),
        "epoch_definition": "One joint tree using 016 task sampler row counts as derivative weights.",
    })
    collator = Collator(None, config)
    matrix, labels = training_matrix(datasets["train"], collator)
    model = JointTrees(xgb.Booster(params=params, cache=[matrix]))
    top = TopCheckpoints(run / "checkpoints", config.keep_checkpoints)
    records = []
    task_steps = Counter()
    train_start = time.perf_counter()
    for i in range(config.epochs):
        epoch = i + 1
        begin = time.perf_counter()
        counts = sample_counts(sampler, i)
        batches = {task: int(weight.sum()) // config.batch_size for task, weight in
                   zip(config.tasks, np.split(counts, sampler.offsets[1:]))}
        task_steps.update(batches)
        model.booster.update(matrix, i, fobj=lambda margins, _: masked_derivatives(margins, labels, counts))
        seconds = time.perf_counter() - begin
        metrics = evaluate(model, datasets["validation"], collator, None, classes, config, CPU)
        score, errors = selection_score(metrics, **selection)
        append_metrics(run, "eval_metrics", epoch, epoch, metrics, score)
        top.add(model, epoch, epoch, score, metrics)
        record = {"epoch": epoch, "step": epoch, "training_seconds": seconds, "task_steps": batches,
                  "selection_score": score, "normalized_errors": errors,
                  "epoch_wall_seconds": time.perf_counter() - begin}
        records.append(record)
        write_json(run / "progress.json", {"status": "running", "last_epoch": record, "best": top.records[0]})

    loop_seconds = time.perf_counter() - train_start
    best = top.records[0]
    state = torch.load(run / "checkpoints" / best["file"], weights_only=True, map_location="cpu")
    test_start = time.perf_counter()
    test = evaluate_checkpoint(state, datasets["test"], classes, config, run / "test_outputs")
    test_seconds = time.perf_counter() - test_start
    append_metrics(run, "test_metrics", best["epoch"], best["step"], test)
    write_json(run / "test_metrics.json", {"checkpoint": best, "tasks": test})
    total_train = sum(row["training_seconds"] for row in records)
    status = {"status": "completed", "epochs_completed": len(records), "optimizer_steps": len(records)}
    write_json(run / "experiment_summary.json", {
        **status, "best_checkpoint": best, "best_validation_metrics": state["validation_metrics"],
        "selection_policy": selection, "test_metrics": test, "task_steps": dict(task_steps),
        "trainable_parameters": None, "peak_allocated_gib": None,
        "training_seconds": total_train, "training_loop_including_eval_save_seconds": loop_seconds,
        "mean_training_seconds_per_epoch": total_train / len(records),
        "mean_training_seconds_per_step": total_train / len(records),
        "test_seconds": test_seconds, "total_experiment_seconds": time.perf_counter() - started,
        "epoch_records": records, "early_stopped": False,
        "timing_scope": "Training includes row sampling and tree updates. Steps count boosting rounds.",
    })
    write_json(run / "progress.json", {**status, "best": best})
