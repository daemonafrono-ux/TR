"""Plain PyTorch loop: no Trainer inheritance, hidden callbacks or global task ID."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
from transformers import get_linear_schedule_with_warmup

from .config import ROOT, SERIES_ONLY
from .data import Collator, TaskBatchSampler, digest, load_data
from .layer_routing import export_routing_diagnostics, reset_routing_stats
from .metrics import EarlyStop, compute_rul_references, selection_score, task_metrics
from .model import dependency_info, load_model
from .teacher import MeanTeacher


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def select_device(config):
    if config.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select the GPU explicitly or use --device cpu")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with --gpu N or CUDA_VISIBLE_DEVICES=N")
    device = torch.device("cuda:0")
    mem_frac = os.environ.get("TR_CUDA_MEMORY_FRACTION")
    if mem_frac:
        frac = float(mem_frac)
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"TR_CUDA_MEMORY_FRACTION must be in (0, 1], got {mem_frac!r}")
        torch.cuda.set_per_process_memory_fraction(frac, device)
    return device


def training_autocast(device, train_precision):
    """Scope BF16 to the forward pass and loss, keeping parameters and AdamW in FP32."""
    if train_precision == "fp32":
        return nullcontext()
    if train_precision != "bf16":
        raise ValueError(f"Unsupported train_precision {train_precision!r}")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("--train-precision bf16 requires native CUDA BF16 support on the selected GPU")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def device_info(device, train_precision="fp32"):
    info = {"device": str(device), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "precision": "float32", "tf32": False, "pid": os.getpid()}
    if train_precision == "bf16":
        info.update(precision="bf16_mixed", train_precision="bf16", eval_precision="fp32",
                    parameter_dtype="float32", optimizer_dtype="float32")
    if os.environ.get("TR_CUDA_MEMORY_FRACTION"):
        info["TR_CUDA_MEMORY_FRACTION"] = float(os.environ["TR_CUDA_MEMORY_FRACTION"])
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        info["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        info.update(name=prop.name, total_memory_gib=prop.total_memory / 1024**3)
        try:
            info["nvidia_smi"] = subprocess.check_output(
                ["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES") or str(prop.uuid),
                 "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv"],
                text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as error:
            info["nvidia_smi_error"] = str(error)
    return info


def new_run(config):
    root = Path(config.save_root)
    root.mkdir(parents=True, exist_ok=True)
    name = config.name or config.method
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    index = max((int(p.name.split("_", 1)[0]) for p in root.iterdir()
                 if p.name.split("_", 1)[0].isdigit()), default=0) + 1
    reservations = root / ".run_ids"
    reservations.mkdir(exist_ok=True)
    while True:
        path = root / f"{index:03d}_{name}_seed{config.seed}_{stamp}"
        try:
            (reservations / str(index)).mkdir()
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file

    def write(self, text):
        self.console.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.console.flush()
        self.file.flush()


def snapshot(run):
    destination = run / "code"
    destination.mkdir()
    hashes = {}
    files = list(ROOT.glob("*.py")) + list((ROOT / "trcore").glob("*.py")) + [ROOT / "requirements.txt", ROOT / "README.md"]
    for file in files:
        relative = file.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[str(relative)] = digest(file)
    write_json(run / "source_hashes.json", hashes)


def model_fingerprint(config):
    if config.method in SERIES_ONLY:
        return {}  # Trained from scratch, no pretrained files to hash.
    folder = Path(config.model_path)
    files = [folder / "config.json", folder / "spiece.model"]
    weight = folder / "model.safetensors"
    files.append(weight if weight.is_file() else folder / "pytorch_model.bin")
    return {file.name: digest(file) for file in files}


@torch.no_grad()
def evaluate(model, datasets, collator, tokenizer, classes, config, device, output_dir=None):
    model.eval()
    result = {}
    for task, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=config.eval_batch_size, shuffle=False, collate_fn=collator,
                            generator=torch.Generator().manual_seed(config.seed))
        targets, predictions, indices = [], [], []
        loss_sum = 0.0
        for batch in loader:
            labels = batch["targets"].tolist()
            indices.extend(batch["indices"])
            batch = to_device(batch, device)
            output = model(batch)
            if not torch.isfinite(output["loss"]):
                raise FloatingPointError(f"Nonfinite evaluation loss for {task}")
            loss_sum += output["loss"].item() * len(labels)
            if "predictions" in output:
                pred = output["predictions"].cpu().tolist()
                if not np.isfinite(pred).all():
                    raise FloatingPointError(f"Nonfinite predictions for {task}")
            else:
                pred = [s.strip() for s in tokenizer.batch_decode(model.generate(batch), skip_special_tokens=True)]
            targets.extend(labels)
            predictions.extend(pred)
        result[task] = task_metrics(task, targets, predictions, classes.get(task))
        result[task]["loss"] = loss_sum / len(dataset)
        if output_dir is not None:
            import csv

            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / f"{task}_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_index", "label", "prediction"])
                writer.writerows(zip(indices, targets, predictions))
    return result


def append_metrics(run, filename, epoch, step, metrics, score=None):
    record = {"epoch": epoch, "step": step, "selection_score": score, "tasks": metrics}
    with (run / f"{filename}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    lines = [f"epoch={epoch} | step={step}" + (f" | selection_score={score:.8f}" if score is not None else "")]
    for task, values in metrics.items():
        text = " | ".join(f"{key}={value:.6g}" for key, value in values.items())
        lines.append(f"  {task:<8} | {text}")
        with (run / f"{filename}_{task}.log").open("a", encoding="utf-8") as stream:
            stream.write(f"epoch={epoch} | step={step} | {text}\n")
    text = "\n".join(lines) + "\n\n"
    with (run / f"{filename}.log").open("a", encoding="utf-8") as stream:
        stream.write(text)
    print(text, flush=True)


class TopCheckpoints:
    def __init__(self, directory, keep):
        self.directory, self.keep, self.records = Path(directory), keep, []
        self.directory.mkdir()

    def add(self, model, epoch, step, score, metrics):
        if len(self.records) >= self.keep and score >= self.records[-1]["score"]:
            return
        name = f"checkpoint-{step}.pt"
        temporary = self.directory / (name + ".tmp")
        torch.save({"parameters": model.trainable_state(), "epoch": epoch, "step": step,
                    "selection_score": score, "validation_metrics": metrics}, temporary)
        temporary.replace(self.directory / name)
        self.records.append({"file": name, "epoch": epoch, "step": step, "score": score})
        self.records.sort(key=lambda row: (row["score"], row["step"]))
        for removed in self.records[self.keep:]:
            (self.directory / removed["file"]).unlink()
        self.records = self.records[:self.keep]
        write_json(self.directory / "index.json", {"best": self.records[0], "retained": self.records})


def interim_directory(run, config, best):
    """Preserve the validation winner even if later epochs evict it from the top K."""
    target = run / f"at_{config.interim_test_epoch}"
    saved = target / "checkpoints"
    saved.mkdir(parents=True)
    shutil.copy2(run / "checkpoints" / best["file"], saved / best["file"])
    write_json(saved / "index.json", {"best": best, "retained": [best]})
    # Keep the true scheduler horizon in the config, including for standalone evaluation.
    write_json(target / "config.json", config.to_dict())
    for path in ("backbone_sha256.json", "validation_manifest.json", "parameters.json", "compute_profile.json",
                 "sampling.json", "dependencies.json", "device.json", "adapter_groups.json", "eval_metrics.jsonl",
                 "initialization.json", "source_hashes.json", "command.json"):
        if (run / path).is_file():
            shutil.copy2(run / path, target / path)
    return target


@contextmanager
def preserve_training_state(model, device):
    """Temporarily evaluate older weights without replacing any optimizer parameters."""
    devices = [device.index or 0] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    was_training = model.training
    weights = model.trainable_state()
    buffers = [(buf, buf.detach().to("cpu", copy=True)) for buf in model.buffers()]
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            model.load_trainable_state(weights)
            with torch.no_grad():
                for buf, saved in buffers:
                    buf.copy_(saved)
            model.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            synchronize(device)


def profile_compute(model, datasets, collator, device, batch_size, teacher=None, train_precision="fp32"):
    """Optional supported-operator FLOPs, not a hardware FLOPs estimate."""
    profiles = {}
    was_training = model.training
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model.train()
        for task, dataset in datasets.items():
            batch = collator([dataset[i % len(dataset)] for i in range(batch_size)])
            batch = to_device(batch, device)
            model.zero_grad(set_to_none=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
                with training_autocast(device, train_precision):
                    loss = model(batch)["loss"] if teacher is None else teacher.step_loss(model, batch, 0)[0]
                loss.backward()
            profiles[task] = {"supported_forward_backward_flops": sum(e.flops for e in profile.key_averages()),
                              "batch_size": batch_size, "series_shape": list(batch["series"].shape)}
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    result = {"scope": "PyTorch-supported operator FLOPs for forward+backward only; excludes optimizer, data, evaluation and unsupported operators. Not hardware utilization.", "tasks": profiles}
    if teacher is not None:
        result["teacher"] = "Includes teacher forward, student jitter and consistency loss; excludes EMA update."
    return result


def train(config, run):
    if config.method == "small_xgboost":
        from .small_xgb import train as train_xgboost
        return train_xgboost(config, run)
    started = time.perf_counter()
    seed_everything(config.seed)
    device = select_device(config)
    train_amp = training_autocast(device, config.train_precision)
    info = device_info(device, config.train_precision)
    write_json(run / "device.json", info)
    print(json.dumps(info, indent=2), flush=True)
    datasets, manifest, classes, input_dim = load_data(config)
    write_json(run / "validation_manifest.json", manifest)
    write_json(run / "backbone_sha256.json", model_fingerprint(config))
    model, tokenizer = load_model(config, input_dim)
    epoch_offset = 0
    if config.initialization:
        from .initialization import load_initial_weights
        initialization = load_initial_weights(model, config, run)
        write_json(run / "initialization.json", initialization)
        epoch_offset = initialization["sampler_epoch_offset"]
        print(f"Loaded {initialization['source_run']} at epoch {initialization['source_checkpoint']['epoch']}, "
              f"fresh AdamW lr={config.learning_rate}, sampler offset={epoch_offset}", flush=True)
    model.to(device)
    collator = Collator(tokenizer, config)
    write_json(run / "parameters.json", model.parameter_report())
    write_json(run / "adapter_groups.json", model.adapter_report)
    write_json(run / "dependencies.json", dependency_info())
    train_sets = [datasets["train"][task] for task in config.tasks]
    sampler = TaskBatchSampler([len(d) for d in train_sets], config.batch_size, config.seed, config.sampling)
    loader = DataLoader(ConcatDataset(train_sets), batch_sampler=sampler, collate_fn=collator,
                        generator=torch.Generator().manual_seed(config.seed))
    total_steps = len(loader) * config.epochs
    warmup = math.ceil(total_steps * config.warmup_ratio)
    rul_references = compute_rul_references(datasets["train"], config.selection_rul_reference)
    selection_policy = {"mode": config.selection_mode, "rul_references": rul_references,
                        "balance_weight": config.balance_weight}
    sampling = {"policy": config.sampling, "steps_per_epoch": len(loader), "max_steps": total_steps,
                "task_probabilities": dict(zip(config.tasks, sampler.probabilities.tolist())),
                "train_sizes": {task: len(ds) for task, ds in datasets["train"].items()},
                "selection_policy": selection_policy,
                "epoch_definition": "one exhaustive pass" if config.sampling == "exhaustive" else "ceil(sum(train_sizes)/batch_size) weighted full batches; not one pass per sample"}
    if config.initialization:
        sampling["sampler_epoch_offset"] = epoch_offset
    write_json(run / "sampling.json", sampling)
    print(json.dumps({"sampling": sampling, "trainable_parameters": model.parameter_report()["trainable"],
                      "adapter_sites": model.adapter_report["site_count"]}, indent=2), flush=True)
    teacher = MeanTeacher(model, config, tokenizer.pad_token_id) if config.teacher else None
    if config.profile_flops:
        profile = profile_compute(
            model, datasets["train"], collator, device, config.batch_size,
            teacher=teacher, train_precision=config.train_precision)
        if config.dpcc:
            profile["scope"] += " DPCC reference batches and compensation are excluded."
        write_json(run / "compute_profile.json", profile)
    dpcc = None
    if config.dpcc:
        from .dpcc import DPCC
        from .dpcc_reference import DPCCReferences

        dpcc = DPCC(model, config.tasks)
        refs = DPCCReferences(config, datasets["train"])
        logged_correction = False
    # Match the historical AdamW decay exclusions for biases and normalization.
    no_decay = {id(p) for module in model.modules() if isinstance(module, nn_layer_norm_types())
                for p in module.parameters(recurse=False)}
    decay, plain = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (plain if name.endswith("bias") or id(p) in no_decay else decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config.weight_decay},
                                  {"params": plain, "weight_decay": 0.0}],
                                 lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    checkpoints = TopCheckpoints(run / "checkpoints", config.keep_checkpoints)
    stopper = EarlyStop(config.patience, config.min_epochs, config.min_delta, config.early_stopping)
    seed_everything(config.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    step, records, task_steps = 0, [], Counter()
    interim_seconds = 0.0

    def test_best(target, loop_seconds, stop):
        """Evaluate the best validation checkpoint over the epochs completed so far."""
        best = checkpoints.records[0]
        state = torch.load(target / "checkpoints" / best["file"], map_location="cpu", weights_only=True)
        model.load_trainable_state(state["parameters"])
        test_start = time.perf_counter()
        if config.layer_routing == "dynamic_core_bank":
            reset_routing_stats(model)
            model.execution.record_routing_stats = True
        try:
            test = evaluate(model, datasets["test"], collator, tokenizer, classes, config, device, target / "test_outputs")
        finally:
            if config.layer_routing == "dynamic_core_bank":
                model.execution.record_routing_stats = False
        synchronize(device)
        append_metrics(target, "test_metrics", best["epoch"], best["step"], test)
        write_json(target / "test_metrics.json", {"checkpoint": best, "tasks": test})
        if config.layer_routing != "none":
            write_json(target / "routing_weights.json", export_routing_diagnostics(model))
        total_train = sum(row["training_seconds"] for row in records)
        summary = {"status": "completed", "best_checkpoint": best, "best_validation_metrics": state["validation_metrics"],
                   "selection_policy": selection_policy,
                   "test_metrics": test, "epochs_completed": len(records), "optimizer_steps": step,
                   "task_steps": dict(task_steps), "trainable_parameters": model.parameter_report()["trainable"],
                   "training_seconds": total_train, "training_loop_including_eval_save_seconds": loop_seconds,
                   "mean_training_seconds_per_epoch": total_train / len(records), "mean_training_seconds_per_step": total_train / step,
                   "test_seconds": time.perf_counter() - test_start, "total_experiment_seconds": time.perf_counter() - started,
                   "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
                   "epoch_records": records,
                   "timing_scope": "Synchronized train-phase wall time includes loading/collation, forward/backward, optimizer and train logging; excludes validation/checkpoints/test. No stepwise empty_cache.",
                   "early_stopped": stop}
        if config.interim_test_epoch:
            summary["schedule_epochs"] = config.epochs
            summary["test_at_epoch"] = len(records)
            if target == run:
                summary["interim_evaluation_seconds"] = interim_seconds
                summary["timing_scope"] += " Training loop time excludes the interim test, total elapsed time includes it."
        if teacher is not None:
            summary["teacher"] = teacher.summary()
        if dpcc is not None:
            summary["dpcc"] = records[-1]["dpcc"]
            summary["timing_scope"] += " DPCC references and corrections are included in training time."
        write_json(target / "experiment_summary.json", summary)
        write_json(target / "progress.json", {"status": "completed", "epochs_completed": len(records),
                                           "optimizer_steps": step, "best": best})
        print(json.dumps({k: v for k, v in summary.items() if k != "epoch_records"}, indent=2), flush=True)

    loop_start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        sampler.set_epoch(epoch_offset + epoch - 1)
        model.train()
        losses = Counter()
        counts = Counter()
        if teacher is not None:
            supervised_losses, consistency_losses = Counter(), Counter()
        synchronize(device)
        epoch_start = time.perf_counter()
        train_start = epoch_start
        for batch in loader:
            task = batch["task"]
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if dpcc is not None and step % refs.refresh_interval == 0:
                refs.refresh(dpcc, model, collator, device)
                if step == 0:
                    write_json(run / "dpcc.json", refs.diagnostics(dpcc, warmup))
            with train_amp:
                if teacher is None:
                    output = model(batch)
                    loss = output["loss"]
                else:
                    loss, supervised, consistency, _ = teacher.step_loss(model, batch, step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite train loss: epoch={epoch}, step={step}, task={task}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            # 'step' counts completed updates. The first correction follows
            # the first post-warmup AdamW update, including its weight decay.
            compensate = dpcc is not None and step >= warmup
            if compensate:
                dpcc.before_step()
            optimizer.step()
            if compensate:
                dpcc.after_step(task)
                if not logged_correction and (step - warmup) % refs.refresh_interval == 0:
                    stats = refs.diagnostics(dpcc, warmup)
                    logged_correction = stats["first_correction_global_step"] is not None
                    write_json(run / "dpcc.json", stats)
            if teacher is not None:
                teacher.update(model)
                supervised_losses[task] += float(supervised.detach())
                consistency_losses[task] += float(consistency.detach())
            scheduler.step()
            losses[task] += float(loss.detach())
            counts[task] += 1
            task_steps[task] += 1
            step += 1
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{total_steps} task={task} loss={float(loss.detach()):.6g} lr={scheduler.get_last_lr()[0]:.6g}", flush=True)
        synchronize(device)
        training_seconds = time.perf_counter() - train_start
        metrics = evaluate(model, datasets["validation"], collator, tokenizer, classes, config, device)
        score, errors = selection_score(metrics, config.balance_weight,
                                        mode=config.selection_mode, rul_references=rul_references)
        append_metrics(run, "eval_metrics", epoch, step, metrics, score)
        checkpoints.add(model, epoch, step, score, metrics)
        stop = stopper.update(score, epoch, step >= warmup)
        synchronize(device)
        record = {"epoch": epoch, "step": step, "training_seconds": training_seconds,
                  "epoch_wall_seconds": time.perf_counter() - epoch_start,
                  "mean_training_seconds_per_step": training_seconds / sum(counts.values()),
                  "task_steps": dict(counts), "task_losses": {t: losses[t] / counts[t] for t in counts},
                  "selection_score": score, "normalized_errors": errors, "early_stop_counter": stopper.counter}
        if config.initialization:
            record.update(sampler_epoch=epoch_offset + epoch - 1, lr_after_epoch=scheduler.get_last_lr()[0])
        if teacher is not None:
            record["task_supervised_losses"] = {t: supervised_losses[t] / counts[t] for t in counts}
            record["task_consistency_losses"] = {t: consistency_losses[t] / counts[t] for t in counts}
        if dpcc is not None:
            record["dpcc"] = refs.diagnostics(dpcc, warmup)
            write_json(run / "dpcc.json", record["dpcc"])
        records.append(record)
        write_json(run / "progress.json", {"status": "running", "last_epoch": record, "best": checkpoints.records[0]})
        if epoch == config.interim_test_epoch:
            before_test = time.perf_counter()
            target = interim_directory(run, config, checkpoints.records[0])
            print(f"Testing validation winner through epoch {epoch} in {target}", flush=True)
            with preserve_training_state(model, device):
                test_best(target, before_test - loop_start, stop)
            interim_seconds = time.perf_counter() - before_test
        if stop:
            print(f"Early stopping after epoch {epoch}; validation patience={config.patience}", flush=True)
            break
    test_best(run, time.perf_counter() - loop_start - interim_seconds, stop)


def nn_layer_norm_types():
    from transformers.models.t5.modeling_t5 import T5LayerNorm

    return (torch.nn.LayerNorm, T5LayerNorm)
