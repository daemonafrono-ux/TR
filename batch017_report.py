"""Report the seven 017 methods with no prompt and the 016 paired comparisons."""

import argparse
from pathlib import Path

from batch015_report import CODED, CODING, SP, TASKS, TRAINABLE_PARAMS, _check_method, _collect, _publish
from batch016_report import CODED_METHODS as METHODS, COMPENSATION, DEVICE, DPCC, _check_dpcc
from run_data_v2_comparison import read
from trcore.data import digest


PROTOCOL = dict(train_precision="bf16", eval_precision="fp32", prompt_length=0)
VARIANTS = (COMPENSATION, CODING)


def _approved_configs(batch, plan):
    if (plan.get("methods") != list(METHODS) or type(plan.get("prompt_length")) is not int
            or any(plan.get(k) != v for k, v in PROTOCOL.items())
            or any(set(lane["commands"]) != set(METHODS) for lane in plan["seeds"].values())):
        raise ValueError("Expected seven 017 methods with BF16 training, FP32 evaluation and zero prompt tokens")
    path = batch / "protocol_checks.json"
    if digest(path) != plan["protocol_checks_sha256"]:
        raise ValueError("017 protocol checks changed")
    checks = read(path)
    configs = {(r["seed"], r["name"]): r["config"] for r in checks}
    expected = {(int(seed), method) for seed in plan["seeds"] for method in METHODS}
    if len(checks) != 28 or set(configs) != expected:
        raise ValueError("Expected one 017 configuration per seed and method")
    for (seed, method), cfg in configs.items():
        lane = plan["seeds"][str(seed)]
        folder = Path(plan.get("batch_dir", batch)) / f"seed{seed}"
        if (cfg["name"] != method or cfg["seed"] != seed or cfg["split_seed"] != seed
                or cfg["tasks"] != list(TASKS) or cfg["output_mode"] != "numeric_expectation"
                or type(cfg["prompt_length"]) is not int or cfg["prompt_length"] != PROTOCOL["prompt_length"]
                or cfg["train_precision"] != PROTOCOL["train_precision"]
                or cfg.get("dpcc", False) is not (method == DPCC)
                or cfg["save_root"] != str(folder) or cfg["split_manifest"] != str(folder / "validation_manifest.json")
                or cfg.get("gpu") != lane.get("gpu_uuid")):
            raise ValueError(f"Incorrect 017 configuration for seed{seed}/{method}")
        adapter = SP if method == DPCC else method
        _check_method(cfg, adapter, TRAINABLE_PARAMS[adapter])
    for seed in map(int, plan["seeds"]):
        sp = configs[seed, SP]
        if (configs[seed, DPCC] != dict(sp, name=DPCC, dpcc=True)
                or configs[seed, CODED] != dict(sp, name=CODED, ffn_closure_code="stack_sign")):
            raise ValueError(f"017 variants differ from SP-TR4 for seed{seed}")
    return configs


def summarize(batch: Path) -> dict:
    batch = Path(batch).absolute()

    def collect(plan):
        approved = _approved_configs(batch, plan)

        def check_run(run, cfg):
            if type(cfg["prompt_length"]) is not int or cfg != approved[cfg["seed"], cfg["name"]]:
                raise ValueError(f"017 configuration differs from dry run in {run}")
            device = read(run / "device.json")
            if any(device.get(key) != expected for key, expected in DEVICE.items()):
                raise ValueError(f"Unexpected precision in {run}/device.json")
            if cfg["name"] == DPCC:
                _check_dpcc(run, cfg)

        # Both variants share the main queue. Read one snapshot per seed.
        summary = _collect(batch, plan, dict.fromkeys(VARIANTS, batch), check_run=check_run)
        return dict(summary, **PROTOCOL)

    notes = ("训练使用 BF16 混合精度，验证和测试使用 FP32。Prompt 长度为 0 个 token，不加入文本提示。", "",
             "DPCC 的训练耗时包含参考批次和补偿。每步 FLOPs 估计仅覆盖主任务前向与反向计算。", "")
    return _publish(batch, collect, group="017", notes=notes, variants=VARIANTS)


refresh = summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
