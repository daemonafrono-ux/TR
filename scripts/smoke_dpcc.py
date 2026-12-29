"""Exercise 016 DPCC on CPU, with T5-base and training examples only. No checkpoints."""
import argparse
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))

import torch

from batch015_report import SP
from run_batch016_dpcc import command
from run_data_v2_comparison import read
from trcore.config import parse_config
from trcore.data import Collator, WindowDataset
from trcore.dpcc import DPCC
from trcore.dpcc_reference import DPCCReferences
from trcore.engine import model_fingerprint, seed_everything, training_autocast
from trcore.model import load_model


def check_folds(batch, plan):
    selected = None
    for seed, lane in plan["seeds"].items():
        cfg, _ = parse_config(command(batch, lane["commands"][SP])[3:])
        train = {}
        for task, entry in read(Path(cfg.split_manifest))["tasks"].items():
            train[task] = WindowDataset(Path(cfg.data_root) / task, task, "train",
                                        entry["train_indices"], entry["normalization"])
        refs = DPCCReferences(cfg, train)
        print(f"seed{seed} CWRU train cells={len(refs.cells)} smallest={min(map(len, refs.cells.values()))}")
        if seed == "42":
            selected = cfg, refs
    return selected


def main(batch):
    torch.set_num_threads(4)
    plan = read(batch / "group_config.json")
    cfg, refs = check_folds(batch, plan)
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    assert model_fingerprint(cfg) == plan["backbone_sha256"]
    model, tokenizer = load_model(cfg, 28)
    collator = Collator(tokenizer, cfg)
    cpu = torch.device("cpu")
    dpcc = DPCC(model, cfg.tasks)
    count = model.parameter_report()["trainable"]
    assert count == 452928 and model.adapter_report["site_count"] == 192
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    model.train()

    def backward(task, offset):
        data = refs.train[task]
        batch = collator([data[(offset + i * 137) % len(data)] for i in range(8)])
        optimizer.zero_grad(set_to_none=True)
        with training_autocast(cpu, cfg.train_precision):
            loss = model(batch)["loss"]
        assert loss.isfinite() and loss.dtype == torch.float32
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)

    # Initialize nonzero adapter outputs before probing the private gradients.
    for task in cfg.tasks:
        backward(task, 0)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before, rng = model.trainable_state(), torch.get_rng_state()
    refs.refresh(dpcc, model, collator, cpu)
    assert model.training and torch.equal(torch.get_rng_state(), rng)
    assert all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(model.trainable_state(), before, rtol=0, atol=0)

    changed = set()
    for step, task in enumerate(list(cfg.tasks) * 2, 1):
        backward(task, 101 * step)
        dpcc.before_step()
        optimizer.step()
        baseline = model.trainable_state()
        dpcc.after_step(task)
        for key, p in model.trainable_state().items():
            assert torch.isfinite(p).all()
            if not torch.equal(p, baseline[key]):
                assert ".delta_layers." in key, key
                changed.add(key)
    stats = dpcc.diagnostics()
    assert changed and stats["active_steps"] == 6 and sum(stats["corrections"].values()) > 0
    print(f"CPU BF16 passed, trainable={count}, changed private tensors={len(changed)}", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    main(parser.parse_args().batch.absolute())
