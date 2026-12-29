"""Check SP-TR4 stack signs on the original frozen 016 code, using only CPU training examples."""

import argparse
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("batch", type=Path)
batch = parser.parse_args().batch.absolute()
sys.path.insert(0, str(batch / "runtime"))

import torch

from batch015_report import CODED, SP, TASKS, _check_method
from run_data_v2_comparison import read
from trcore.config import parse_config
from trcore.data import Collator, WindowDataset, digest
from trcore.engine import model_fingerprint, seed_everything, training_autocast
from trcore.model import load_model


FFN = ("ffn__wi", "ffn__wo")


def configs(plan):
    assert set(plan["seeds"]) == {"7", "2025", "3407", "42"}
    assert digest(batch / "protocol_checks.json") == plan["protocol_checks_sha256"]
    original = {str(row["seed"]): row["config"] for row in read(batch / "protocol_checks.json")
                if row["name"] == SP}
    for seed, lane in plan["seeds"].items():
        argv = list(lane["commands"][SP][3:])
        plain, _ = parse_config(argv)
        assert plain.to_dict() == original[seed]
        argv[argv.index("--name") + 1] = CODED
        coded, dry = parse_config([*argv, "--ffn-closure-code", "stack_sign", "--dry-run"])
        assert dry and coded.to_dict() == dict(original[seed], name=CODED, ffn_closure_code="stack_sign")
        assert coded.seed == coded.split_seed == int(seed)
        assert coded.train_precision == "bf16" and coded.prompt_length == 24 and coded.epochs == 100
        assert digest(Path(coded.split_manifest)) == lane["split_sha256"]
        print(f"seed{seed} coded configuration and split verified")
        if seed == "42":
            selected = plain, coded
    return selected


def check(cfg):
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    model, tokenizer = load_model(cfg, 28)
    model.train()
    count = model.parameter_report()["trainable"]
    _check_method(cfg.to_dict(), cfg.name, count)
    assert count == 452928 and model.adapter_report["site_count"] == 192
    signs = {k: g.closure_signs.tolist() for k, g in model.base.tr_groups.items()
             if hasattr(g, "closure_signs")}
    expected = {k: [[1, 1, 1, 1]] * 12 + [[1, 1, -1, -1]] * 12 for k in FFN}
    assert signs == (expected if cfg.name == CODED else {})
    initial = model.trainable_state()
    manifest = read(Path(cfg.split_manifest))["tasks"]
    collate = Collator(tokenizer, cfg)
    losses, grads, dtypes = {}, {}, []
    hook = model.ts_projection.register_forward_hook(lambda _, inputs, output: dtypes.append(output.dtype))
    for task in TASKS:
        entry = manifest[task]
        train = WindowDataset(Path(cfg.data_root) / task, task, "train",
                              entry["train_indices"], entry.get("normalization"))
        model.zero_grad(set_to_none=True)
        with training_autocast(torch.device("cpu"), cfg.train_precision):
            loss = model(collate([train[0], train[len(train) - 1]]))["loss"]
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        loss.backward()
        assert model.ts_projection.weight.grad.abs().sum() > 0 and model.base.lm_head.weight.grad is None
        assert all(p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.grad is not None)
        losses[task] = loss.item()
        for key in FFN:
            grads[task, key] = model.base.tr_groups[key].g_out.grad.detach().clone()
    hook.remove()
    assert dtypes == [torch.bfloat16] * len(TASKS)
    torch.testing.assert_close(model.trainable_state(), initial, atol=0, rtol=0)
    print(f"{cfg.name} trainable={count}, CPU BF16 backward passed", losses)
    return initial, losses, grads


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError("CPU and assertion checks required")
    torch.set_num_threads(4)
    plan = read(batch / "group_config.json")
    assert digest(batch / "group_config.json") == read(batch / "group_config.sha256.json")["sha256"]
    for rel, sha in plan["runtime_sha256"].items():
        assert digest(batch / "runtime" / rel) == sha, rel
    plain, coded = configs(plan)
    assert model_fingerprint(plain) == plan["backbone_sha256"]
    initial, losses, grads = check(plain)
    signed, signed_losses, signed_grads = check(coded)
    # The zero-initialized output cores agree in value, but the coded
    # decoder changes their last two closure channels on the first backward.
    torch.testing.assert_close(initial, signed, atol=0, rtol=0)
    assert losses == signed_losses
    for key, grad in grads.items():
        torch.testing.assert_close(signed_grads[key][:2], grad[:2])
        assert not torch.allclose(signed_grads[key][2:], grad[2:]), key
    print("seed42 matched initialization and losses, FFN sign gradients verified for all three tasks")


if __name__ == "__main__":
    main()
