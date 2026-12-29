"""Report 016 using the same metrics, checkpoint policy and paired tests as 015."""

import argparse
from functools import partial
import math
from pathlib import Path

from batch015_report import LEGACY_METHODS as METHODS, METHODS as HISTORICAL_METHODS
from batch015_report import CODED, CODING, R1, R3, SHARED_R3, SP, SPVariant, TASKS, TEST_SIZES, _collect, _publish
from run_data_v2_comparison import read
from trcore.data import digest


DPCC = "A__dpcc_shared_private_grouped_uv"
DPCC_METHODS = (*METHODS, DPCC)
CODED_METHODS = (*DPCC_METHODS, CODED)
R1_METHODS = (*CODED_METHODS, R1)
TR3_METHODS = (*R1_METHODS, SHARED_R3)
COMPENSATION = SPVariant(DPCC, "DPCC-SP-TR4", "DPCC 只在训练时利用源工况与任务梯度补偿私有层核。")
RANK_ONE = SPVariant(R1, "SP-TR1", "SP-TR1 仅将张量环的秩从 4 降至 1。", R1)
PURE_TR3 = SPVariant(SHARED_R3, "纯共享 TR3", "纯共享 TR3 相对 SP-TR3 仅去掉任务私有层核和门控。",
                     SHARED_R3, ablation_of=R3)
PROTOCOL = dict(train_precision="bf16", eval_precision="fp32", prompt_length=24)
DEVICE = dict(precision="bf16_mixed", train_precision="bf16", eval_precision="fp32",
              parameter_dtype="float32", optimizer_dtype="float32", tf32=False)


def _variant_configs(batch, plan, folder, variant, key, **changes):
    """Verify each supplement against its original same-seed SP configurations."""
    path = folder / "protocol_checks.json"
    if digest(path) != plan[key]["protocol_checks_sha256"]:
        raise ValueError(f"{variant.label} protocol checks changed")
    original = read(batch / "protocol_checks.json")
    reference = variant.ablation_of or SP
    expected = {r["seed"]: dict(r["config"], name=variant.method, **changes)
                for r in original if r["name"] == reference}
    rows = read(path)
    if (len(rows) != 4 or set(expected) != {7, 42, 3407, 2025}
            or any(r["name"] != variant.method for r in rows)
            or {r["seed"]: r["config"] for r in rows} != expected):
        raise ValueError(f"Expected four {variant.label} runs matching the original 016 {reference} protocol")
    return expected


def _check_dpcc(run, cfg):
    details = read(run / "experiment_summary.json")
    steps = details["optimizer_steps"]
    warmup = math.ceil(steps * cfg["warmup_ratio"])
    refreshes = math.ceil(steps / 64)
    counts = dict.fromkeys(("cwru-v4/0HP", "cwru-v4/1HP", "cwru-v4/2HP", "cmapss-full", "tep-v4"), refreshes)
    expected = dict(steps=steps - warmup, active_steps=steps - warmup, warmup_steps=warmup,
                    refresh_interval=64, reference_batch_size=20, refreshes=refreshes,
                    reference_counts=counts, beta=0.9, penalty=1.0, norm_cap_ratio=0.10)
    stats = details.get("dpcc")
    if (not isinstance(stats, dict) or any(stats.get(k) != v for k, v in expected.items())
            or not details["epoch_records"] or stats != details["epoch_records"][-1].get("dpcc")):
        raise ValueError(f"Missing or inconsistent DPCC diagnostics in {run}")


def _check_run(run, cfg, *, approved):
    for key in ("train_precision", "prompt_length"):
        if cfg.get(key) != PROTOCOL[key]:
            raise ValueError(f"Unexpected {key} in {run}/config.json")
    device = read(run / "device.json")
    for key, expected in DEVICE.items():
        if device.get(key) != expected:
            raise ValueError(f"Unexpected {key} in {run}/device.json")
    if cfg.get("dpcc", False) is not (cfg["name"] == DPCC):
        raise ValueError(f"Incorrect DPCC flag in {run}/config.json")
    if cfg["name"] in approved and cfg != approved[cfg["name"]][cfg["seed"]]:
        raise ValueError(f"{cfg['name']} configuration differs from dry run in {run}")
    if cfg["name"] == DPCC:
        _check_dpcc(run, cfg)


def _summarize(batch, output, supplements):
    variants = tuple(supplements) or (CODING,)

    def collect(plan):
        allowed = (list(METHODS), list(HISTORICAL_METHODS))
        if supplements:
            allowed = ([*METHODS, *(v.method for v in variants)],)
        if ((batch / "coded/group_config.json").exists()
                or plan.get("methods") not in allowed
                or any(plan.get(k) != v for k, v in PROTOCOL.items())):
            raise ValueError("Expected one 016 plan with BF16 training, FP32 evaluation and 24 tokens")
        approved = {}
        if COMPENSATION in supplements:
            approved[DPCC] = _variant_configs(batch, plan, supplements[COMPENSATION],
                                             COMPENSATION, "dpcc", dpcc=True)
        if CODING in supplements:
            approved[CODED] = _variant_configs(batch, plan, supplements[CODING],
                                              CODING, "coded", ffn_closure_code="stack_sign")
        if RANK_ONE in supplements:
            approved[R1] = _variant_configs(batch, plan, supplements[RANK_ONE], RANK_ONE, "sp_tr1", tr_rank=1)
        if PURE_TR3 in supplements:
            approved[SHARED_R3] = _variant_configs(batch, plan, supplements[PURE_TR3], PURE_TR3,
                                                   "tr3", layer_routing="none")
            approved[R3] = {r["seed"]: r["config"] for r in read(batch / "protocol_checks.json")
                            if r["name"] == R3}
        check = partial(_check_run, approved=approved)
        return dict(_collect(batch, plan, supplements, check_run=check), **PROTOCOL)

    notes = ("训练使用 BF16 混合精度，Prompt 长度为 24 个 token，验证和测试使用 FP32。", "")
    if COMPENSATION in supplements:
        notes += ("DPCC 的训练耗时包含参考批次和补偿。每步 FLOPs 估计仅覆盖主任务前向与反向计算。", "")
    return _publish(output, collect, group="016", notes=notes, variants=variants)


def summarize_coded(batch: Path) -> dict:
    """Write the seven-method report only to the stack_sign supplement."""
    batch = Path(batch).absolute()
    output = batch / "stack_sign"
    return _summarize(batch, output, {COMPENSATION: batch / "dpcc", CODING: output})


def summarize_r1(batch: Path) -> dict:
    """Write the eight-method report only to the SP-TR1 supplement."""
    batch = Path(batch).absolute()
    output = batch / "sp_tr1"
    return _summarize(batch, output, {COMPENSATION: batch / "dpcc", CODING: batch / "stack_sign", RANK_ONE: output})


def summarize_tr3(batch: Path) -> dict:
    """Compare SP-TR3 with pure TR3 and keep the eight-method report intact."""
    batch = Path(batch).absolute()
    output = batch / "tr3"
    return _summarize(batch, output, {COMPENSATION: batch / "dpcc", CODING: batch / "stack_sign",
                                      RANK_ONE: batch / "sp_tr1", PURE_TR3: output})


def summarize(batch: Path, *, include_dpcc=True) -> dict:
    batch = Path(batch).absolute()
    if include_dpcc and (batch / "tr3/group_config.json").is_file():
        return summarize_tr3(batch)
    if include_dpcc and (batch / "sp_tr1/group_config.json").is_file():
        return summarize_r1(batch)
    if include_dpcc and (batch / "stack_sign/group_config.json").is_file():
        return summarize_coded(batch)
    if include_dpcc and (batch / "dpcc/group_config.json").is_file():
        return _summarize(batch, batch / "dpcc", {COMPENSATION: batch / "dpcc"})
    return _summarize(batch, batch, {})


refresh = summarize


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    summary = summarize(parser.parse_args().batch)
    print(f"Completed {summary['completed_runs']}/{summary['expected_runs']}, failed {summary['failed_runs']}")
