"""Exercise the frozen 015 adapters on CPU, using only training and validation batches."""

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
extended = (batch / "coded/group_config.json").is_file()
sys.path.insert(0, str(batch / ("runtime_coded" if extended else "runtime")))

import numpy as np
import torch
from torch.utils.data import Subset
from batch015_report import METHODS, SP, TRAINABLE_PARAMS, _check_method
if extended:
    from batch015_report import CODED
from run_batch015_full import verify
from run_data_v2_comparison import write
from trcore.config import parse_config
from trcore.data import Collator, load_data
from trcore.engine import evaluate, model_fingerprint, seed_everything
from trcore.metrics import compute_rul_references, selection_score
from trcore.model import dependency_info, load_model


def check(name, cmd, width, datasets, classes, plan, sp_grads):
    cfg, _ = parse_config(cmd[3:])
    assert cfg.epochs == 100 and not cfg.interim_test_epoch and not cfg.early_stopping
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    model, tok = load_model(cfg, width)
    n = model.parameter_report()["trainable"]
    _check_method(cfg.to_dict(), name, n)
    assert n == TRAINABLE_PARAMS[name] and model.adapter_report["site_count"] == 192
    assert model.regression_head is None and not model.base.lm_head.weight.requires_grad
    assert model.numeric_token_ids.tolist() == plan["numeric_rul_token_ids"]
    if extended and name == CODED:
        signs = {key: group.closure_signs.tolist() for key, group in model.base.tr_groups.items()
                 if getattr(group, "closure_signs", None) is not None}
        assert signs == {key: [[1, 1, 1, 1]] * 12 + [[1, 1, -1, -1]] * 12
                         for key in ("ffn__wi", "ffn__wo")}
    col = Collator(tok, cfg)
    losses = {}
    for task in cfg.tasks:
        ds = datasets["train"][task]
        y = ds.y[ds.indices]
        if task == "cmapss-full":
            examples = [ds[int(np.flatnonzero(y % 5)[0])], ds[0]]
        else:
            examples = [ds[int(np.flatnonzero(y == int(c))[0])] for c in classes[task]]
            labels = col(examples)["labels"]
            decoded = tok.batch_decode(labels.masked_fill(labels == -100, tok.pad_token_id), skip_special_tokens=True)
            assert decoded == classes[task]
        model.train()
        model.zero_grad(set_to_none=True)
        pred = model(col([examples[0], examples[-1]]))
        assert ("predictions" in pred) == (task == "cmapss-full")
        assert torch.isfinite(pred["loss"])
        pred["loss"].backward()
        assert model.ts_projection.weight.grad.abs().sum() > 0 and model.base.lm_head.weight.grad is None
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if extended and name in (SP, CODED):
            # Zero-initialized output cores hide the coding in the first loss.
            # Only their negative-sign channels should get different gradients.
            for key in ("ffn__wi", "ffn__wo"):
                grad = model.base.tr_groups[key].g_out.grad
                if name == SP:
                    sp_grads[task, key] = grad.detach().clone()
                else:
                    ref = sp_grads[task, key]
                    torch.testing.assert_close(grad[:2], ref[:2])
                    assert not torch.allclose(grad[2:], ref[2:])
        losses[task] = float(pred["loss"].detach())
        del pred
    val = {key: Subset(ds, [0, 1]) for key, ds in datasets["validation"].items()}
    metrics = evaluate(model, val, col, tok, classes, cfg, torch.device("cpu"))
    score, _ = selection_score(metrics, mode=cfg.selection_mode,
                               rul_references=compute_rul_references(datasets["train"]))
    assert np.isfinite(score)
    print(name, n, "forward, backward and validation passed", flush=True)
    return dict(trainable=n, train_loss=losses, validation_smoke_passed=True)


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError("CPU and assertion checks required")
    torch.set_num_threads(3)
    plan = verify(batch)
    assert dependency_info() == plan["library_versions"]
    out = dict(device="cpu", seeds={}, methods={})
    for seed, lane in plan["seeds"].items():
        cfg, _ = parse_config(lane["commands"][METHODS[0]][3:])
        datasets, manifest, classes, width = load_data(cfg)
        assert width == 28 and classes == {"cwru-v4": list(map(str, range(10))), "tep-v4": list(map(str, range(21)))}
        assert {t: len(d) for t, d in datasets["train"].items()} == lane["train_sizes"]
        out["seeds"][seed] = dict(steps_per_epoch=lane["steps_per_epoch"],
                                  rul_std=compute_rul_references(datasets["train"]))
        print(seed, "split and normalization verified", flush=True)
        if seed == "42":
            assert model_fingerprint(cfg) == plan["backbone_sha256"]
            sp_grads = {}
            for name in plan["methods"]:
                cmd = lane["commands"][name]
                out["methods"][name] = check(name, cmd, width, datasets, classes, plan, sp_grads)
                gc.collect()
            if extended:
                assert out["methods"][SP]["train_loss"] == out["methods"][CODED]["train_loss"]
    if not args.no_write:
        write(batch / ("cpu_smoke_coded.json" if extended else "cpu_smoke.json"), out)


if __name__ == "__main__":
    main()
