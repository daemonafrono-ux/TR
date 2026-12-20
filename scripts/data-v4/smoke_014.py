"""Run only on CPU against the prepared 014 snapshot, without testing on held-out examples."""
import gc
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
batch = Path(sys.argv[1]).absolute()
sys.path.insert(0, str(batch / "runtime"))

import numpy as np
import torch
from torch.utils.data import Subset
from run_batch014_v4 import verify, METHODS
from run_data_v2_comparison import read, write
from trcore.config import parse_config
from trcore.data import load_data, TaskBatchSampler, Collator
from trcore.engine import model_fingerprint, seed_everything, evaluate
from trcore.model import load_model, dependency_info
from trcore.metrics import compute_rul_references, selection_score, task_metrics


def check_model(name, cmd, width, datasets, classes, plan, run):
    cfg, _ = parse_config(cmd[3:])
    assert cfg.epochs == 100 and cfg.interim_test_epoch == 0 and not cfg.early_stopping
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    model, tok = load_model(cfg, width)
    assert model.regression_head is None and not model.base.lm_head.weight.requires_grad
    assert model.numeric_token_ids.tolist() == plan["numeric_rul_token_ids"]
    n = model.parameter_report()["trainable"]
    assert n == read(run / "parameters.json")["trainable"]
    col = Collator(tok, cfg)
    losses = {}
    for task in cfg.tasks:
        ds = datasets["train"][task]
        y = ds.y[ds.indices]
        if task == "cmapss-v4":
            rows = [ds[int(np.flatnonzero(y % 5)[0])], ds[0]]
        else:
            examples = [ds[int(np.flatnonzero(y == int(c))[0])] for c in classes[task]]
            labels = col(examples)["labels"]
            decoded = tok.batch_decode(labels.masked_fill(labels == -100, tok.pad_token_id), skip_special_tokens=True)
            assert decoded == classes[task]
            perfectly_classified = task_metrics(task, list(map(int, decoded)), decoded, classes[task])
            assert perfectly_classified["f1"] == 1
            rows = [examples[0], examples[-1]]
        model.train()
        model.zero_grad(set_to_none=True)
        pred = model(col(rows))
        assert ("predictions" in pred) == (task == "cmapss-v4")
        assert torch.isfinite(pred["loss"])
        pred["loss"].backward()
        assert model.ts_projection.weight.grad.abs().sum() > 0 and model.base.lm_head.weight.grad is None
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        losses[task] = float(pred["loss"].detach())
        del pred
    # Test generation, numeric decoding and metric aggregation on tiny validation subsets only.
    sample = {key: Subset(ds, [0, 1]) for key, ds in datasets["validation"].items()}
    metrics = evaluate(model, sample, col, tok, classes, cfg, torch.device("cpu"))
    score, _ = selection_score(metrics, rul_references=compute_rul_references(datasets["train"]))
    assert np.isfinite(score)
    print(name, n, losses, "backpropagation and evaluation passed", flush=True)
    return dict(trainable=n, train_loss=losses, validation_smoke_passed=True)


def main():
    assert not torch.cuda.is_available() and __debug__
    torch.set_num_threads(3)
    plan = verify(batch)
    assert dependency_info() == plan["library_versions"]
    out = dict(device="cpu", seeds={}, methods={})
    for seed, lane in plan["seeds"].items():
        cfg, _ = parse_config(lane["commands"][METHODS[0]][3:])
        datasets, manifest, classes, width = load_data(cfg)
        assert width == 28 and classes == {"cwru-v4": list(map(str, range(10))), "tep-v4": list(map(str, range(21)))}
        sampler = TaskBatchSampler([len(datasets["train"][t]) for t in cfg.tasks], cfg.batch_size, cfg.seed, cfg.sampling)
        assert len(sampler) == lane["steps_per_epoch"]
        assert sampler.probabilities.tolist() == [lane["task_probabilities"][t] for t in cfg.tasks]
        entry = manifest["tasks"]["cmapss-v4"]
        prior = read(Path(plan["reference_batch"]) / f"seed{seed}/validation_manifest.json")["tasks"]["cmapss-full"]
        for key in ("train_engine_ids", "validation_engine_ids"):
            assert entry[key] == [pair for pair in prior[key] if pair[0] != "FD004"]
        out["seeds"][seed] = dict(steps_per_epoch=len(sampler), train_sizes=lane["train_sizes"],
                                  probabilities=lane["task_probabilities"], rul_std=compute_rul_references(datasets["train"]))
        print(seed, len(sampler), "steps, all folds verified", flush=True)
        if seed == "42":
            assert model_fingerprint(cfg) == plan["backbone_sha256"]
            for name, cmd in lane["commands"].items():
                run = Path(lane["parents"][name]["run"])
                out["methods"][name] = check_model(name, cmd, width, datasets, classes, plan, run)
                gc.collect()
    write(batch / "cpu_smoke.json", out)


if __name__ == "__main__":
    main()
