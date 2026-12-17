"""Read-only, CPU-only audit of the original 010 A and 012 A archives.

The parent process invokes one worker per batch to isolate their frozen trcore
namespaces. No forward/backward pass or model edits are needed. The archived
prediction files are independently rescored with both the frozen metrics and
direct count/error formulas. The original checkpoint files are never written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).absolute().parents[1]
PROJECT = ROOT.parents[1]
BATCHES = {"010": "010_DataV2_NoES100_EqualRel_AC_4seeds", "012": "012_TEP_NoES100_EqualRel_A_4seeds"}
SEEDS = (7, 42, 3407, 2025)
METHODS = {"LoRA1": "A__lora1", "LoRA16": "A__lora16", "TR4": "A__shared_private_grouped_uv"}
TRAINABLE = {"LoRA1": 427776, "LoRA16": 6510336, "TR4": 452928}
RUL = "cmapss-v2"
CWRU = "cwru-v2"
ALLOWED_METHOD_DIFF = {"method", "compute", "layer_routing", "lora_rank", "lora_alpha", "name"}
TOL = 1e-12


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dump(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def as_csv(path, rows):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics_for(third):
    return {"rmse": RUL + "_rmse", "mae": RUL + "_mae", "cwru_f1": CWRU + "_f1",
            "third_f1": third + "_f1"}


def independent(y, yhat, task, labels):
    """F1 from TP/FP/FN, preserving invalid predictions as their own class."""
    if task == RUL:
        errors = [float(a) - float(b) for a, b in zip(y, yhat)]
        require(all(math.isfinite(e) for e in errors), "Invalid RUL value")
        return dict(rmse=math.sqrt(mean(e*e for e in errors)), mae=mean(abs(e) for e in errors))
    truth = [str(int(i)) for i in y]
    cls_scores = []
    for name in (labels if task == CWRU else ["1"]):
        tp = sum(a == b == name for a, b in zip(truth, yhat))
        denom = truth.count(name) + yhat.count(name)
        cls_scores.append(2 * tp / denom if denom else 0.0)
    return dict(f1=mean(cls_scores))


def score_files(run, test, summary_row, datasets, classes, tasks):
    from trcore.metrics import task_metrics
    scores, checks = {}, []
    for task in tasks:
        file = run / "test_outputs" / f"{task}_predictions.csv"
        rows = csv_rows(file)
        raw = datasets["test"][task]
        n = len(raw)
        require(len(rows) == n and all(int(r["sample_index"]) == i == raw.indices[i] and
                                      float(r["label"]) == raw.y[i] for i, r in enumerate(rows)), file)
        y = [float(r["label"]) for r in rows]
        pred = [r["prediction"].strip() for r in rows]
        m = task_metrics(task, y, pred, classes.get(task))
        manual = independent(y, pred, task, classes.get(task))
        key = lambda k: f"{task}_{k}"
        errors = [abs(m[k] - test["tasks"][task][k]) for k in m]
        errors += [abs(m[k] - summary_row[key(k)]) for k in m]
        manual_err = max(abs(m[k] - v) for k, v in manual.items())
        require(max(errors + [manual_err]) <= TOL, f"Prediction mismatch {file}")
        scores.update({key(k): v for k, v in m.items()})
        invalid = [] if task == RUL else [i for i, label in enumerate(pred) if label not in classes[task]]
        checks.append(dict(task=task, n=n, invalid=len(invalid), invalid_indices=json.dumps(invalid),
                           invalid_strings=json.dumps([pred[i] for i in invalid]), max_abs_archive_diff=max(errors),
                           max_abs_direct_recount_diff=manual_err, predictions_sha256=digest(file)))
    return scores, checks


def locations():
    """Enumerate T5-base linear maps by their actual module paths."""
    for stack in ("encoder", "decoder"):
        for layer in range(12):
            root = f"{stack}.block.{layer}.layer."
            attn = [("SelfAttention", "self_attn")]
            if stack == "decoder":
                attn += [("EncDecAttention", "cross_attn")]
            for idx, (attr, kind) in enumerate(attn):
                for op in "qkvo":
                    yield (f"{root}{idx}.{attr}.{op}", f"{stack}__{kind}__{op}", 768, 768)
            for op, fin, fout in (("wi", 768, 3072), ("wo", 3072, 768)):
                yield (f"{root}{len(attn)}.DenseReluDense.{op}", f"ffn__{op}", fin, fout)


def weights(run, method, config, best, win):
    import torch
    file = run / "checkpoints" / best["file"]
    params = read(run / "parameters.json")
    report = read(run / "adapter_groups.json")
    trained = torch.load(file, map_location="cpu", weights_only=True)
    require((trained["epoch"], trained["step"], trained["selection_score"], trained["validation_metrics"]) ==
            (best["epoch"], best["step"], best["score"], win["tasks"]), f"Checkpoint header {file}")
    tensors = trained["parameters"]
    shapes = {k: list(v.shape) for k, v in tensors.items()}
    require(shapes == {k: v["shape"] for k, v in params["trainable_tensors"].items()}
            and all(tensors[k].numel() == v["count"] for k, v in params["trainable_tensors"].items()), file)
    require(sum(v.numel() for v in tensors.values()) == params["trainable"] == TRAINABLE[method], file)
    require(all(v.dtype == torch.float32 and torch.isfinite(v).all().item() for v in tensors.values()), file)
    expected = {"ts_projection.weight": [768, 28], "ts_projection.bias": [768]}
    sites = list(locations())
    require(len(sites) == report["site_count"] == 192 and config["method"] == report["method"], run)
    if method == "TR4":
        require(report["compute"] == config["compute"] == "grouped_uv" and
                report["layer_routing"] == config["layer_routing"] == "shared_private"
                and report["scaling"] == config["tr_scale"] == 1.0 and
                report["rank"] == config["tr_rank"] == 4 and config["sharing"] == "ffn_cross", file)
        groups = defaultdict(list)
        for loc, group, fin, fout in sites:
            groups[group].append(dict(index=len(groups[group]), module=loc))
        require(len(groups) == len(report["groups"]) == 14, file)
        for rec in report["groups"]:
            g, n = rec["name"], rec["layers"]
            (_, _, fin, fout) = next(s for s in sites if s[1] == g)
            require(rec["members"] == groups[g] and len(groups[g]) == n and
                    (rec["in_features"], rec["out_features"]) == (fin, fout), file)
            key = f"backbone.tr_groups.{g}."
            for suffix, width in (("g_layer", n), ("g_in", fin), ("g_out", fout)):
                expected[key + suffix] = [4, width, 4]
            for task in config["tasks"]:
                expected[f"{key}layer_router.delta_layers.{task}"] = [4, n, 4]
                expected[f"{key}layer_router.gate_logits.{task}"] = [n]
        scale = config["tr_scale"]
    else:
        rank = 1 if method == "LoRA1" else 16
        require(report["compute"] == "official_peft_lora" and report["rank"] == config["lora_rank"] == rank
                and report["alpha"] == config["lora_alpha"] == 2*rank and config["method"] == method.lower()
                and report["sites"] == [loc for loc, _, _, _ in sites], file)
        for loc, _, fin, fout in sites:
            key = f"backbone.base_model.model.{loc}"
            expected[key + ".lora_A.default.weight"] = [rank, fin]
            expected[key + ".lora_B.default.weight"] = [fout, rank]
        scale = report["alpha"] / rank
    require(shapes == expected, f"Unexpected additional or missing tensors at {file}")
    zero_names = sorted(k for k, p in tensors.items() if not torch.count_nonzero(p).item())
    return dict(checkpoint=str(file), checkpoint_sha256=digest(file), trainable=params["trainable"],
                trainable_tensors=len(tensors), zero_tensors=len(zero_names), zero_names=json.dumps(zero_names),
                sites=len(sites), rank=report["rank"], scale=scale,
                projection_sha256=hashlib.sha256(b"".join(tensors[k].numpy().tobytes()
                    for k in ("ts_projection.weight", "ts_projection.bias"))).hexdigest())


def validate_selection(run, summary_row, sampling):
    from trcore.metrics import selection_score
    summary = read(run / "experiment_summary.json")
    progress = read(run / "progress.json")
    test = read(run / "test_metrics.json")
    log = lines(run / "eval_metrics.jsonl")
    index = read(run / "checkpoints/index.json")
    records = summary["epoch_records"]
    require(len(log) == len(records) == summary_row["epochs"] == summary["epochs_completed"] == 100
            and summary["status"] == progress["status"] == "completed" and not summary["early_stopped"], run)
    require(summary["optimizer_steps"] == summary_row["steps"] == sampling["max_steps"] ==
            100*sampling["steps_per_epoch"] and summary["selection_policy"] == sampling["selection_policy"], run)
    counts = Counter()
    for epoch, (item, row) in enumerate(zip(log, records), start=1):
        score, errors = selection_score(item["tasks"], **sampling["selection_policy"])
        require(epoch == row["epoch"] == item["epoch"] and
                row["step"] == item["step"] == epoch*sampling["steps_per_epoch"]
                and score == row["selection_score"] == item["selection_score"]
                and errors == row["normalized_errors"] and sum(row["task_steps"].values()) == sampling["steps_per_epoch"],
                f"Validation selection failed {run}/{epoch}")
        counts.update(row["task_steps"])
    require(dict(counts) == summary["task_steps"], run)
    order = sorted(log, key=lambda x: (x["selection_score"], x["step"]))
    expected = [dict(epoch=x["epoch"], step=x["step"], score=x["selection_score"],
                     file=f"checkpoint-{x['step']}.pt") for x in order[:20]]
    best = expected[0]
    require(index["retained"] == expected and all((run / "checkpoints" / x["file"]).is_file() for x in expected)
            and best == index["best"] == summary["best_checkpoint"] == test["checkpoint"] == progress["best"]
            and best["epoch"] == summary_row["best_epoch"] and best["step"] == summary_row["best_step"]
            and order[0]["tasks"] == summary["best_validation_metrics"] and test["tasks"] == summary["test_metrics"], run)
    require(lines(run / "test_metrics.jsonl") == [dict(epoch=best["epoch"], step=best["step"],
                                                     selection_score=None, tasks=test["tasks"])], run)
    return best, order[0], test, object_digest([r["task_steps"] for r in records])


def boundaries(folder, manifests):
    """Exact matching of contiguous boundaries after original preprocessing, including all padded dimensions."""
    import numpy as np
    x, xt = [np.load(folder / f"x_{name}.npy", mmap_mode="r") for name in ("train", "test")]
    require(x.shape[1:] == xt.shape[1:] == (100,28) and x.dtype == xt.dtype, folder)
    hits = {(s, split): {} for s in SEEDS for split in ("test", "validation")}
    for n in (100, 80, 60, 40, 20):
        hash_edges = lambda a: [(hashlib.sha256(w[:n]).digest(), hashlib.sha256(w[-n:]).digest()) for w in a]
        edges = hash_edges(x)
        target = hash_edges(xt)
        for s in SEEDS:
            sp = manifests[s]["tasks"]["psm-old"]
            lh, rh = map(set, zip(*(edges[i] for i in sp["train_indices"])))
            for split, compare in (("test", target), ("validation",[edges[i] for i in sp["validation_indices"]])):
                hits[s,split][n] = np.array([a in rh or b in lh for a,b in compare], dtype=bool)
    rows = []
    for (seed, split), hit in hits.items():
        n = len(hit[100])
        cumulative = np.zeros(n, dtype=bool)
        for width, mask in hit.items():
            cumulative |= mask
            rows.append(dict(seed=seed, split=split, samples=n, exact_boundary_steps=width,
                             matched=int(mask.sum()), fraction=float(mask.mean()),
                             matched_this_or_longer=int(cumulative.sum()), fraction_this_or_longer=float(cumulative.mean())))
    return rows


def verify_group(folder, third):
    plan = read(folder / "group_config.json")
    summary = read(folder / "summary.json")
    sha = digest(folder / "group_config.json")
    require(sha == read(folder / "group_config.sha256.json")["sha256"], "Group configuration SHA")
    require(digest(folder / "protocol_checks.json") == plan["protocol_checks_sha256"], "Protocol checks SHA")
    require(plan["tasks"] == [CWRU, RUL, third] and set(plan["seeds"]) == set(map(str, SEEDS)), folder)
    require(summary["complete"] and summary["failed_runs"] == 0, folder)
    for k, v in plan["runtime_sha256"].items():
        require(digest(folder / "runtime" / k) == v, f"Frozen source SHA {k}")
    rows = [r for r in summary["runs"] if r["method"] in METHODS.values()]
    require(len(rows) == 12, "Selected run count")
    return plan, summary["aggregate"], {(r["seed"], r["method"]): r for r in rows}, sha


def dataset_check(cfg, run, split_sha, sampling):
    from trcore.data import load_data, TaskBatchSampler
    from trcore.metrics import compute_rul_references
    import numpy as np
    datasets, manifest, classes, width = load_data(cfg, run/"validation_manifest.json")
    require(width == 28 and digest(Path(cfg.split_manifest)) == split_sha, run)
    sizes = {t:len(datasets["train"][t]) for t in cfg.tasks}
    sampler = TaskBatchSampler(list(sizes.values()), cfg.batch_size, cfg.seed, cfg.sampling)
    require(cfg.sampling == sampling["policy"] and sizes == sampling["train_sizes"] and
            dict(zip(cfg.tasks, sampler.probabilities.tolist())) == sampling["task_probabilities"]
            and len(sampler) == sampling["steps_per_epoch"] and
            sampling["selection_policy"]["rul_references"] ==
            compute_rul_references(datasets["train"], cfg.selection_rul_reference), "Task sampling")
    splits = []
    for t, entry in manifest["tasks"].items():
        require(all(entry[s+"_size"] == len(datasets[s][t]) for s in ("train", "validation", "test")), t)
        require(set(entry["train_indices"]).isdisjoint(entry["validation_indices"]), t)
        if t == RUL:
            train_engines = set(map(tuple, entry["train_engine_ids"]))
            val_engines = set(map(tuple, entry["validation_engine_ids"]))
            require(train_engines.isdisjoint(val_engines), "Training/validation engine overlap")
            data = datasets["train"][RUL]
            require(np.unique(data.y[data.indices]).tolist() == list(range(0,126,5)), "RUL labels")
        if t == CWRU:
            require(entry["train_loads_hp"] == [0,1,2] and entry["test_loads_hp"] == [3]
                    and not entry["train_val_sample_overlap"], "CWRU loads")
        if t == "tep":
            require(set(entry["train_run_ids"]).isdisjoint(entry["validation_run_ids"]), "TEP simulation runs")
        test_labels = {}
        if t != RUL:
            labels, counts = np.unique(datasets["test"][t].y, return_counts=True)
            test_labels = {str(int(k)): int(v) for k, v in zip(labels, counts)}
        splits.append(dict(seed=cfg.seed, task=t, strategy=entry["strategy"],
            train=entry["train_size"], validation=entry["validation_size"], test=entry["test_size"],
            steps_per_epoch=len(sampler), sampling_prob=sampling["task_probabilities"][t],
            sequence_length=datasets["train"][t].x.shape[1], width=width,
            task_manifest_sha256=object_digest(entry), source_sha256=object_digest(entry["source_sha256"]),
            test_labels=json.dumps(test_labels) if t != RUL else ""))
    return datasets, manifest, classes, splits


def check_config(plan, run, meta, planned, queued):
    from trcore.config import parse_config
    seed, name = meta["seed"], meta["method"]
    config = read(run/"config.json")
    device = read(run/"device.json")
    require(queued["run_dir"] == str(run) and queued["gpu"] == meta["gpu"] and
            queued["returncode"] == 0 and queued["pid"] == device["pid"] and
            config["gpu"] == device["CUDA_VISIBLE_DEVICES"] == queued["gpu_uuid"] and
            device["precision"] == "float32" and not device["tf32"], f"Queue or device mismatch {run}")
    require(planned["gpu"] in ("0",config["gpu"]) and dict(planned, gpu=config["gpu"]) == config, run)
    command = list(plan["seeds"][str(seed)]["commands"][name][2:])
    command[command.index("--gpu") + 1] = config["gpu"]
    require(read(run/"command.json")["argv"] == command, f"Launch argument mismatch {run}")
    cfg, dry = parse_config(command[1:])
    require(not dry and json.loads(json.dumps(cfg.to_dict())) == config, f"Parsing command {run}")
    require(cfg.output_mode == "numeric_expectation" and cfg.seed == cfg.split_seed == seed
            and cfg.epochs == 100 and not cfg.early_stopping and not cfg.teacher
            and cfg.keep_checkpoints == 20 and cfg.sampling == "softmax_size"
            and cfg.selection_mode == "equal_relative" and list(cfg.tasks) == plan["tasks"]
            and cfg.batch_size == 64 and cfg.eval_batch_size == 128
            and cfg.prompt_length == 128 and cfg.target_length == 6, run)
    hashes = read(run / "source_hashes.json")
    require(all(digest(run / "code" / k) == v == plan["runtime_sha256"][k] for k,v in hashes.items())
            and set(hashes) == {k for k in plan["runtime_sha256"] if not k.startswith("scripts/data-v2/")},
            f"Source mismatch {run}")
    require(plan["library_versions"] == read(run/"dependencies.json") and
            plan["backbone_sha256"] == read(run/"backbone_sha256.json"), run)
    return cfg, config


def summarize(rows, aggregate, metric_map):
    result = []
    for m, name in METHODS.items():
        for key, metric in metric_map.items():
            values = [r[key] for r in rows if r["method"] == m]
            group = aggregate[name][metric]
            require(len(values) == 4 and abs(group["mean"] - mean(values)) <= TOL
                    and abs(group["sample_sd"] - stdev(values)) <= TOL, f"Aggregate {name} {metric}")
            result.append(dict(method=m,metric=key,source_metric=metric,n=4,mean=mean(values),sample_sd=stdev(values)))
    return result


def worker(label):
    folder = PROJECT / "save" / BATCHES[label]
    third = "psm-old" if label=="010" else "tep"
    metric_map = metrics_for(third)
    out = ROOT/"results"/label/"inventory"
    out.mkdir(parents=True,exist_ok=True)
    print("Batch",label,folder,flush=True)
    plan, aggregate, rows, sha = verify_group(folder, third)
    sys.path.insert(0,str(folder/"runtime"))
    from trcore.engine import model_fingerprint
    from trcore.model import dependency_info,numeric_rul_token_ids,NUMERIC_RUL_VALUES
    from transformers import T5Tokenizer
    import torch
    require(not torch.cuda.is_initialized() and torch.get_num_threads()==1, "CPU only")
    require(dependency_info() == plan["library_versions"], "Dependency versions")
    dry = {(r["seed"],r["name"]):r["config"] for r in read(folder/"protocol_checks.json")}
    audit = dict(path=str(folder), group_config_sha256=sha, summary_sha256=digest(folder/"summary.json"),
                 audit_scope="Original 100 epochs A only. Hashes of checkpoints and predictions are current readings.",
                 runs=[],splits=[],configs={},data_sources={},sampling={},task_sampling_sha256={})
    audit.update({k:plan[k] for k in ("tasks","library_versions","data_root","backbone_sha256","numeric_rul_values",
                                      "numeric_rul_token_ids","runtime_sha256","protocol_checks_sha256")})
    manifests, baselines, checks = {}, [], []
    for seed in SEEDS:
        seed_dir = folder/f"seed{seed}"
        queue = read(seed_dir/"queue_status.json")
        completed = {e["method"]:e for e in queue["completed"]}
        split_sha = plan["seeds"][str(seed)]["split_sha256"]
        require(digest(seed_dir/"validation_manifest.json")==split_sha, "Split SHA")
        shared_cfg = None
        for method,name in METHODS.items():
            meta = rows[seed,name]
            run = Path(meta["run_dir"])
            require(run.parent == seed_dir, "Unexpected run path")
            cfg, config = check_config(plan, run, meta, dry[seed,name], completed[name])
            require(digest(run/"validation_manifest.json") == split_sha, f"Split copy {run}")
            sampling = read(run/"sampling.json")
            constant = {k:v for k,v in config.items() if k not in ALLOWED_METHOD_DIFF}
            if not audit["runs"]:
                require(model_fingerprint(cfg) == plan["backbone_sha256"], "Backbone SHA")
                tokenizer = T5Tokenizer.from_pretrained(cfg.model_path,local_files_only=True,legacy=True)
                require(list(NUMERIC_RUL_VALUES) == plan["numeric_rul_values"] == list(range(0,126,5))
                        and list(numeric_rul_token_ids(tokenizer)) == plan["numeric_rul_token_ids"], "Output tokens")
            if shared_cfg is None:
                datasets,manifest,classes,splits = dataset_check(cfg,run,split_sha,sampling)
                manifests[seed] = manifest
                audit["splits"].extend(splits)
                audit.setdefault("limitations", manifest["limitations"])
                for task,item in manifest["tasks"].items():
                    require(audit["data_sources"].setdefault(task,item["source_sha256"]) == item["source_sha256"], task)
                audit["sampling"][seed] = sampling
                shared_cfg = constant
            require(shared_cfg == constant and audit["sampling"][seed] == sampling, f"Seed mismatch {run}")
            best, win, test, task_sha = validate_selection(run, meta, sampling)
            require(audit["task_sampling_sha256"].setdefault(seed,task_sha) == task_sha, "Task steps mismatch")
            checkpoint = weights(run,method,config,best,win)
            require(checkpoint["trainable"] == meta["trainable_parameters"], run)
            scores, preds = score_files(run,test,meta,datasets,classes,cfg.tasks)
            key = dict(seed=seed,method=method)
            baselines.append(dict(**key,**{k:scores[v] for k,v in metric_map.items()}))
            checks.extend(dict(**key,**p) for p in preds)
            audit["runs"].append(dict(**key,archive_method=name,run_dir=str(run),gpu=meta["gpu"],
                epoch=best["epoch"],step=best["step"],score=best["score"],steps=meta["steps"],
                config_sha256=digest(run/"config.json"),manifest_sha256=split_sha,
                eval_metrics_sha256=digest(run/"eval_metrics.jsonl"),test_metrics_sha256=digest(run/"test_metrics.json"),
                source_hashes_sha256=digest(run/"source_hashes.json"),**checkpoint))
            audit["configs"][f"{seed}/{method}"] = config
            print("  verified", seed, method, "best epoch",best["epoch"],"test outputs",sum(p["n"] for p in preds),
                "invalid",sum(p["invalid"] for p in preds),flush=True)
    audit["summary"] = summarize(baselines,aggregate,metric_map)
    audit.update(baselines=baselines,predictions=checks)
    as_csv(out/"checkpoints.csv",audit["runs"])
    for k in ("splits","summary","baselines","predictions"):
        as_csv(out/(k+".csv"),audit[k])
    if label=="010":
        provenance = Path(plan["data_root"])/third/"summary.json"
        psm = read(provenance)
        require(psm["source_sha256"] == psm["copy_sha256"] == audit["data_sources"][third], provenance)
        audit["psm_provenance"] = psm["reconstructed_historical_provenance"]
        audit["psm_summary_sha256"] = digest(provenance)
        audit["psm_overlap"] = boundaries(Path(plan["data_root"])/third, manifests)
        as_csv(out/"psm_overlap.csv", audit["psm_overlap"])
    require(not torch.cuda.is_initialized(), "CUDA initialized")
    dump(out/"audit.json",audit)
    print("Batch",label,"OK",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",choices=list(BATCHES))
    args = parser.parse_args()
    if os.nice(0) < 15:
        os.nice(15 - os.nice(0))
    if args.batch:
        worker(args.batch)
        return
    print("CPU only, nice",os.nice(0),"Python",sys.version,sys.executable,flush=True)
    reports = {}
    for label in BATCHES:
        subprocess.run([sys.executable,"-Bu",str(Path(__file__).absolute()),"--batch",label],check=True)
        reports[label] = read(ROOT/"results"/label/"inventory"/"audit.json")
    a,b = reports.values()
    for k in ("library_versions","backbone_sha256","numeric_rul_token_ids","numeric_rul_values"):
        require(a[k] == b[k], "Batch mismatch " + k)
    def shared_splits(r):
        return {(s["seed"],s["task"]):s["task_manifest_sha256"] for s in r["splits"] if s["task"] in (CWRU,RUL)}
    require(shared_splits(a) == shared_splits(b), "Shared data split mismatch")
    config_diffs = sorted({k for key,c in a["configs"].items() for k in c if c[k] != b["configs"][key][k]})
    runtime_diff = sorted(k for k in a["runtime_sha256"] if k.startswith("trcore/") and
                          a["runtime_sha256"][k] != b["runtime_sha256"][k])
    print("Cross-batch config differences",config_diffs,"runtime differences",runtime_diff)
    dump(ROOT/"configs"/"inventory.json",dict(batches=reports,script_sha256=digest(Path(__file__)),
        shared_task_manifests_match=True,config_diffs=config_diffs,trcore_diff=runtime_diff))
    print("PASS 24 selected runs, 2400 validation records, 72 test prediction files")


if __name__=="__main__":
    main()
