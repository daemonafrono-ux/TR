"""Check 017's seven prompt-free T5 methods on CPU using seed42 training windows only."""

import argparse
from contextlib import contextmanager
import gc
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

from batch015_report import SP, TASKS, _check_method
from batch016_report import CODED_METHODS, DPCC
from run_data_v2_comparison import read
from trcore.config import parse_config
from trcore.data import Collator, WindowDataset, digest
from trcore.engine import model_fingerprint, seed_everything, training_autocast
from trcore.model import load_model


CPU = torch.device("cpu")


@contextmanager
def check_encoder(model, series, dtype):
    """Trace one actual T5 encoder call, including the call inside generate()."""
    projected, encoded = [], []

    def projection_hook(module, args, output):
        torch.testing.assert_close(args[0], series, atol=0, rtol=0)
        assert output.shape[:2] == series.shape[:2]
        assert output.dtype == dtype
        projected.append(output.detach().clone())

    def encoder_hook(module, args, kwargs):
        assert not args and kwargs.get("input_ids") is None
        assert len(projected) == 1
        # 016 concatenated FP32 text embeddings, promoting BF16 series to FP32.
        # 017 may retain this promotion while dropping all text tokens.
        embeds = kwargs["inputs_embeds"]
        assert embeds.dtype in (dtype, torch.float32)
        torch.testing.assert_close(embeds.float(), projected[0].float(), atol=0, rtol=0)
        mask = kwargs["attention_mask"]
        assert mask.shape == series.shape[:2] and (mask == 1).all()
        encoded.append(mask.shape[1])

    with model.ts_projection.register_forward_hook(projection_hook), \
            model.base.encoder.register_forward_pre_hook(encoder_hook, with_kwargs=True):
        yield
    assert len(projected) == 1 and encoded == [series.shape[1]]


def check_method(cfg, rows, plan):
    cfg.device, cfg.gpu = "cpu", None
    seed_everything(cfg.seed)
    model, tokenizer = load_model(cfg, 28)
    count = model.parameter_report()["trainable"]
    _check_method(cfg.to_dict(), SP if cfg.dpcc else cfg.name, count)
    assert model.adapter_report["site_count"] == 192
    assert model.numeric_token_ids.tolist() == plan["numeric_rul_token_ids"]
    assert model.regression_head is None and not model.base.lm_head.weight.requires_grad
    assert all(p.dtype == torch.float32 and p.device == CPU for p in model.parameters())
    before = model.trainable_state()
    collate = Collator(tokenizer, cfg)
    assert not collate.prompts
    lengths = {}
    for task in TASKS:
        inputs = collate(rows[task])
        assert "input_ids" not in inputs and "attention_mask" not in inputs
        series = inputs["series"]
        lengths[task] = series.shape[1]
        model.train()
        model.zero_grad(set_to_none=True)
        with check_encoder(model, series, torch.bfloat16), training_autocast(CPU, cfg.train_precision):
            loss = model(inputs)["loss"]
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        loss.backward()
        assert model.ts_projection.weight.grad.abs().sum() > 0 and model.base.lm_head.weight.grad is None
        assert all(p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.grad is not None)
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad(), check_encoder(model, series, torch.float32):
            if task == "cmapss-full":
                pred = model(inputs)["predictions"]
                assert pred.dtype == torch.float32 and pred.shape == inputs["targets"].shape
                assert torch.isfinite(pred).all() and ((0 <= pred) & (pred <= 125)).all()
            else:
                tokens = model.generate(inputs)
                assert tokens.dtype == torch.long and tokens.shape[0] == len(rows[task])
                assert tokens.shape[1] > 1
    torch.testing.assert_close(model.trainable_state(), before, rtol=0, atol=0)
    print(f"{cfg.name} trainable={count}, BF16 backward and FP32 inference passed, "
          f"encoder steps={lengths}", flush=True)


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError("CPU and enabled assertions required")
    torch.set_num_threads(4)
    plan = read(batch / "group_config.json")
    lane = plan["seeds"]["42"]
    order = lane["order"]
    assert len(order) == 7 and set(order) == set(lane["commands"]) == set(CODED_METHODS)
    configs = []
    for name in order:
        cmd = lane["commands"][name]
        assert Path(cmd[2]) == batch / "runtime/train.py"
        cfg, dry = parse_config(cmd[3:])
        assert not dry and cfg.name == name and cfg.seed == cfg.split_seed == 42
        assert cfg.prompt_length == 0 and cfg.train_precision == "bf16" and tuple(cfg.tasks) == TASKS
        assert cfg.dpcc == (name == DPCC) and cfg.output_mode == "numeric_expectation"
        configs.append(cfg)
    ref = configs[0]
    assert all((c.split_manifest, c.data_root, c.model_path) ==
               (ref.split_manifest, ref.data_root, ref.model_path) for c in configs)
    assert model_fingerprint(ref) == plan["backbone_sha256"]
    manifest = Path(ref.split_manifest)
    assert digest(manifest) == lane["split_sha256"]
    entries = read(manifest)["tasks"]
    rows = {}
    for task in TASKS:
        entry = entries[task]
        train = WindowDataset(Path(ref.data_root) / task, task, "train",
                              entry["train_indices"], entry.get("normalization"))
        assert len(train) >= 2 and train.x.shape[-1] == 28
        rows[task] = [train[0], train[len(train) - 1]]
    for cfg in configs:
        check_method(cfg, rows, plan)
        gc.collect()


if __name__ == "__main__":
    main()
