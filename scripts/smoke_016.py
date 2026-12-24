"""Exercise 016's BF16 forward/backward and FP32 validation on CPU without updating weights."""

import argparse
import gc
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("batch", type=Path)
parser.add_argument("--no-write", action="store_true")
args = parser.parse_args()
batch = args.batch.absolute()
sys.path.insert(0, str(batch / "runtime"))

import torch
from torch.utils.data import Subset
from batch015_report import CODED, LEGACY_METHODS, METHODS, SP, TASKS, _check_method
from run_batch016 import verify
from run_data_v2_comparison import write
from trcore.config import parse_config
from trcore.data import Collator, PROMPTS, load_data
from trcore.engine import evaluate, model_fingerprint, seed_everything, training_autocast
from trcore.metrics import compute_rul_references, selection_score
from trcore.model import dependency_info, load_model


CPU = torch.device("cpu")


def check_prompt(tokenizer, task, prompt):
    """Compare actual collated tokens against both 015 and the full token sequence."""
    full = tokenizer(PROMPTS[task], truncation=False)["input_ids"]
    old = tokenizer(PROMPTS[task], padding="max_length", max_length=128, truncation=True, return_tensors="pt")
    for key in ("input_ids", "attention_mask"):
        assert prompt[key].shape == (1, 24)
        assert torch.equal(prompt[key], old[key][:, :24])
    assert not old["attention_mask"][:, 24:].any()
    assert prompt["input_ids"][prompt["attention_mask"].bool()].tolist() == full
    return len(full)


def check_method(cfg, data, classes, width, plan):
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    model, tokenizer = load_model(cfg, width)
    n = model.parameter_report()["trainable"]
    _check_method(cfg.to_dict(), cfg.name, n)
    assert model.adapter_report["site_count"] == 192
    assert model.numeric_token_ids.tolist() == plan["numeric_rul_token_ids"]
    assert model.regression_head is None and not model.base.lm_head.weight.requires_grad
    assert all(p.dtype == torch.float32 for p in model.parameters())
    before = model.trainable_state()
    collator = Collator(tokenizer, cfg)
    lengths = {t: check_prompt(tokenizer, t, collator.prompts[t]) for t in TASKS}
    # Inspect the actual linear output in both code paths, including generate().
    dtypes = []
    handle = model.ts_projection.register_forward_hook(lambda module, inputs, output: dtypes.append(output.dtype))
    losses = {}
    model.train()
    for task in TASKS:
        ds = data["train"][task]
        inputs = collator([ds[0], ds[len(ds) - 1]])
        model.zero_grad(set_to_none=True)
        dtypes.clear()
        with training_autocast(CPU, cfg.train_precision):
            out = model(inputs)
        assert dtypes == [torch.bfloat16]
        assert out["loss"].dtype == torch.float32 and torch.isfinite(out["loss"])
        if task == "cmapss-full":
            assert out["predictions"].dtype == torch.float32 and torch.isfinite(out["predictions"]).all()
        out["loss"].backward()
        assert model.ts_projection.weight.grad.abs().sum() > 0 and model.base.lm_head.weight.grad is None
        assert all(p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.grad is not None)
        losses[task] = out["loss"].item()
        del out
    model.zero_grad(set_to_none=True)
    dtypes.clear()
    val = {task: Subset(ds, [0, 1]) for task, ds in data["validation"].items()}
    metrics = evaluate(model, val, collator, tokenizer, classes, cfg, CPU)
    handle.remove()
    assert set(dtypes) == {torch.float32}
    assert all(metrics[t]["samples"] == 2 for t in TASKS)
    score, _ = selection_score(metrics, mode=cfg.selection_mode,
                               rul_references=compute_rul_references(data["train"]))
    assert torch.isfinite(torch.tensor(score))
    assert all(p.dtype == torch.float32 for p in model.parameters())
    torch.testing.assert_close(model.trainable_state(), before, rtol=0, atol=0)
    print(f"{cfg.name} {n} parameters, BF16 training and FP32 validation passed", flush=True)
    return dict(trainable=n, train_loss=losses, prompt_tokens=lengths, validation_smoke_passed=True)


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError("CPU and enabled assertions required")
    torch.set_num_threads(3)
    plan = verify(batch)
    assert dependency_info() == plan["library_versions"]
    methods = tuple(plan["methods"])
    assert methods in (LEGACY_METHODS, METHODS) and set(plan["seeds"]) == {"7", "2025", "3407", "42"}
    assert plan["expected_runs"] == len(methods) * len(plan["seeds"])
    out = dict(device="cpu", train_precision="bf16", evaluation_precision="fp32", prompt_length=24,
               seeds={}, methods={})
    for seed, lane in plan["seeds"].items():
        assert set(lane["commands"]) == set(methods)
        configs = {name: parse_config(lane["commands"][name][3:])[0] for name in methods}
        for name, cfg in configs.items():
            assert cfg.seed == cfg.split_seed == int(seed) and cfg.name == name
            assert cfg.train_precision == "bf16" and cfg.prompt_length == 24 and tuple(cfg.tasks) == TASKS
            assert cfg.epochs == 100 and not cfg.early_stopping and not cfg.interim_test_epoch
        data, _, classes, width = load_data(configs[SP])
        assert width == 28 and {k: len(v) for k, v in data["train"].items()} == lane["train_sizes"]
        out["seeds"][seed] = dict(steps_per_epoch=lane["steps_per_epoch"],
                                  rul_std=compute_rul_references(data["train"]))
        print(f"Seed {seed} split, normalization and commands verified", flush=True)
        if seed == "42":
            assert model_fingerprint(configs[SP]) == plan["backbone_sha256"]
            for name, cfg in configs.items():
                out["methods"][name] = check_method(cfg, data, classes, width, plan)
                gc.collect()
            if CODED in methods:
                assert out["methods"][SP]["train_loss"] == out["methods"][CODED]["train_loss"]
    if not args.no_write:
        write(batch / "cpu_smoke.json", out)


if __name__ == "__main__":
    main()
