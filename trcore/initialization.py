"""Load the validated trainable weights of a finished run into a fresh optimizer run."""

import json
from pathlib import Path

import torch

from .data import digest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_initial_weights(model, config, run):
    init = read(config.initialization)
    source = Path(init["source_run"])
    source_cfg = read(source / "config.json")
    current = json.loads(json.dumps(config.to_dict()))
    if any(current[key] != init[key] for key in ("epochs", "learning_rate", "warmup_ratio")):
        raise ValueError("Initialization schedule differs from the planned continuation")
    # The new optimization horizon and output paths may change, the fitted model may not.
    for key in ("epochs", "learning_rate", "warmup_ratio", "initialization", "save_root", "split_manifest"):
        current.pop(key, None)
        source_cfg.pop(key, None)
    if current != source_cfg:
        raise ValueError("Initialization config differs in model, seed, data or training protocol")
    for name in ("validation_manifest.json", "backbone_sha256.json"):
        if digest(run / name) != digest(source / name):
            raise ValueError(f"Initialization differs in {name}")
    summary = read(source / "experiment_summary.json")
    best = init["source_checkpoint"]
    if (summary["status"] != "completed" or summary["best_checkpoint"] != best
            or summary["epochs_completed"] != init["sampler_epoch_offset"]
            or best["file"] != f"checkpoint-{best['step']}.pt"):
        raise ValueError("Invalid source run or validation checkpoint")
    path = source / "checkpoints" / best["file"]
    if digest(path) != init["sha256"]:
        raise ValueError("Source checkpoint checksum differs")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["epoch"] != best["epoch"] or state["step"] != best["step"]
            or state["selection_score"] != best["score"]
            or state["validation_metrics"] != summary["best_validation_metrics"]):
        raise ValueError("Checkpoint metadata differs from the original validation result")
    if not all(torch.isfinite(p).all() for p in state["parameters"].values()):
        raise ValueError("Nonfinite initialization weights")
    model.load_trainable_state(state["parameters"])
    return init
