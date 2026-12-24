"""Report 016 using the same metrics, checkpoint policy and paired tests as 015."""

import argparse
from pathlib import Path

from batch015_report import LEGACY_METHODS as METHODS, METHODS as HISTORICAL_METHODS
from batch015_report import TASKS, TEST_SIZES, _collect, _publish
from run_data_v2_comparison import read


PROTOCOL = dict(train_precision="bf16", eval_precision="fp32", prompt_length=24)
DEVICE = dict(precision="bf16_mixed", train_precision="bf16", eval_precision="fp32",
              parameter_dtype="float32", optimizer_dtype="float32", tf32=False)


def _check_run(run, cfg):
    for key in ("train_precision", "prompt_length"):
        if cfg.get(key) != PROTOCOL[key]:
            raise ValueError(f"Unexpected {key} in {run}/config.json")
    device = read(run / "device.json")
    for key, expected in DEVICE.items():
        if device.get(key) != expected:
            raise ValueError(f"Unexpected {key} in {run}/device.json")


def summarize(batch: Path) -> dict:
    batch = Path(batch).absolute()

    def collect(plan):
        # Only an archived six-method plan includes the coded comparison.
        if ((batch / "coded/group_config.json").exists()
                or plan.get("methods") not in (list(METHODS), list(HISTORICAL_METHODS))
                or any(plan.get(k) != v for k, v in PROTOCOL.items())):
            raise ValueError("Expected one 016 plan with BF16 training, FP32 evaluation and 24 tokens")
        return dict(_collect(batch, plan, check_run=_check_run), **PROTOCOL)

    notes = ("训练使用 BF16 混合精度，Prompt 长度为 24 个 token，验证和测试使用 FP32。", "")
    return _publish(batch, collect, group="016", notes=notes)


refresh = summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
