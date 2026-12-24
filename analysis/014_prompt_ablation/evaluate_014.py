"""Evaluate fixed 014 winners after removing ALL textual input positions. No training."""

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, strftime

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BATCH = ROOT / "save/014_DataV4_NoES100_EqualRel_A_4seeds"
RUNTIME = BATCH / "runtime"
sys.path.insert(0, str(RUNTIME))

import numpy as np
import torch
from torch.utils.data import DataLoader
from trcore.config import Config
from trcore.data import Collator, load_data, digest
from trcore.engine import model_fingerprint, seed_everything, select_device, to_device, write_json
from trcore.model import dependency_info, load_model
from trcore.metrics import compute_rul_references, selection_score, task_metrics

METHODS = {"TR4": "A__shared_private_grouped_uv", "LoRA1": "A__lora1", "LoRA16": "A__lora16"}
RUL = "cmapss-v4"
SIZES = {RUL: 248, "cwru-v4": 3611, "tep-v4": 42000}


def require(test, msg):
    if not test:
        raise ValueError(str(msg))


def log(*what):
    print(strftime("%F %T"), *what, flush=True)


def read(p):
    return json.loads(p.read_text())


def read_original(run, task, classes, recorded):
    with (run / "test_outputs" / f"{task}_predictions.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    ix = [int(x["sample_index"]) for x in records]
    labels = [float(x["label"]) for x in records]
    pred = [x["prediction"] for x in records]
    require(ix == list(range(SIZES[task])), task)
    metrics = task_metrics(task, labels, pred, classes.get(task))
    for k, v in metrics.items():
        require(math.isclose(v, recorded[k], abs_tol=1e-10), (task, k, v, recorded[k]))
    return labels, pred, metrics


def predict(model, tok, batch):
    if batch["task"] == RUL:
        out = model(batch)["predictions"].cpu().tolist()
        require(np.isfinite(out).all(), "non-finite RUL")
        return out
    # Original greedy generation. No second, teacher-forced pass for classification loss.
    inputs = {k: batch[k] for k in ("task", "series", "input_ids", "attention_mask")}
    return [s.strip() for s in tok.batch_decode(model.generate(inputs), skip_special_tokens=True)]


@torch.no_grad()
def test(model, tok, config, device, dataset, task, classes, run, original, out):
    labels, prev, ref = read_original(run, task, classes, original)
    result, control = [], []
    collate = Collator(tok, config)
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
    )
    start = monotonic()
    for i, batch in enumerate(loader):
        n = len(batch["targets"])
        a, b = len(result), len(result) + n
        require(batch["indices"] == list(range(a, b)) and batch["targets"].tolist() == labels[a:b], (task, i))
        batch = to_device(batch, device)
        # Positive control using the original prompt and 128 text positions.
        if i == 0 or task == RUL:
            control.extend(predict(model, tok, batch))
        # Preserve task identity for the original routing, generation mode and scoring.
        for key in ("input_ids", "attention_mask"):
            batch[key] = batch[key][:, :0]
        if i == 0:
            emb, mask = model.embeddings(batch)
            require(emb.shape == (n, 30, 768) and mask.shape == (n, 30) and mask.bool().all().item(), task)
        result.extend(predict(model, tok, batch))
        if (i + 1) % 40 == 0:
            log(task, len(result), "/", len(labels), "elapsed", round(monotonic() - start, 1))
    require(len(result) == len(prev) == len(dataset), task)
    if task == RUL:
        difference = float(np.max(np.abs(np.asarray(control) - np.asarray(prev[: len(control)], float))))
    else:
        difference = sum(x != y for x, y in zip(control, prev))
    new = task_metrics(task, labels, result, classes.get(task))
    path = out / f"{task}.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "label", "with_prompt", "without_prompt", "prompt_replay"])
        w.writerows(
            (i, y, old, p, control[i] if i < len(control) else "")
            for i, (y, old, p) in enumerate(zip(labels, prev, result))
        )
    path.with_suffix(".tmp").replace(path)
    info = dict(
        with_prompt=ref,
        without_prompt=new,
        seconds=monotonic() - start,
        replay_rows=len(control),
        replay_max_abs_error_or_mismatches=difference,
        sha256=digest(path),
    )
    write_json(out / f"{task}.json", info)
    log(task, "control diff", difference, "no prompt", new)
    require(difference <= (1e-4 if task == RUL else 0), ("Control disagrees with archive", task, difference))
    return info


def run_one(seed, method, args, cached):
    (run,) = (BATCH / f"seed{seed}").glob(f"*_{METHODS[method]}_seed{seed}_*")
    out = args.out / f"seed{seed}" / method
    out.mkdir(parents=True, exist_ok=True)
    log("START", seed, method, run.name)
    config = Config(**read(run / "config.json"))
    require(
        config.seed == seed
        and config.name == METHODS[method]
        and config.prompt_length == 128
        and config.output_mode == "numeric_expectation"
        and config.eval_batch_size == 128,
        run,
    )
    config.device, config.gpu = args.device, (
        os.environ.get("CUDA_VISIBLE_DEVICES") if args.device == "cuda" else None
    )
    config.validate()
    for name, sha in read(run / "source_hashes.json").items():
        if name.startswith("trcore/"):
            require(digest(RUNTIME / name) == sha, name)
    for name, info in dependency_info().items():
        require(info["version"] == read(run / "dependencies.json")[name]["version"], name)
    original = read(run / "test_metrics.json")
    index = read(run / "checkpoints/index.json")
    best = index["best"]
    require(
        best
        == original["checkpoint"]
        == index["retained"][0]
        == read(run / "experiment_summary.json")["best_checkpoint"],
        "best mismatch",
    )
    ckpt = run / "checkpoints" / best["file"]
    fingerprint = digest(ckpt)
    if (out / "result.json").exists():
        require(read(out / "result.json")["checkpoint_sha256"] == fingerprint, "results for other checkpoint")
        log("already done", seed, method)
        return
    signature = (
        config.model_path,
        config.data_root,
        tuple(config.tasks),
        digest(run / "validation_manifest.json"),
    )
    if not cached:
        cached.update(
            signature=signature,
            model=model_fingerprint(config),
            data=load_data(config, run / "validation_manifest.json"),
        )
    require(
        cached["signature"] == signature and cached["model"] == read(run / "backbone_sha256.json"),
        "data/model mismatch",
    )
    datasets, _, classes, width = cached["data"]
    device = select_device(config)
    seed_everything(seed)
    model, tok = load_model(config, width)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    require(
        (state["epoch"], state["step"], state["selection_score"])
        == (best["epoch"], best["step"], best["score"]),
        ckpt,
    )
    model.load_trainable_state(state["parameters"])
    model.to(device).eval()
    require(all(p.dtype == torch.float32 for p in model.parameters()), "unexpected model dtype")
    require(not torch.backends.cuda.matmul.allow_tf32, "TF32")
    results = {}
    for task in SIZES:
        results[task] = test(
            model,
            tok,
            config,
            device,
            datasets["test"][task],
            task,
            classes,
            run,
            original["tasks"][task],
            out,
        )
    refs = compute_rul_references(datasets["train"])
    scores = {
        k: selection_score(
            {task: v[k] for task, v in results.items()}, mode=config.selection_mode, rul_references=refs
        )[0]
        for k in ("with_prompt", "without_prompt")
    }
    meta = dict(
        seed=seed,
        method=method,
        source=str(run.relative_to(ROOT)),
        best=best,
        checkpoint_sha256=fingerprint,
        input="30 time-series embeddings, zero text positions, original task & routing",
        device=str(device),
        gpu=config.gpu,
        fp32=True,
        tf32=False,
        batch_size=config.eval_batch_size,
        reference=refs[RUL],
        relative_error=scores,
        tasks=results,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    )
    write_json(out / "result.json", meta)
    log("DONE", seed, method, scores, meta["peak_allocated_mib"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=[7, 42, 3407, 2025])
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    torch.set_num_threads(1)
    cached = {}
    for method in args.methods:
        run_one(args.seed, method, args, cached)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
