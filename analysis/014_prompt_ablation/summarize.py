"""CPU-only, independent row-level cross-check and seed-paired summaries for batch 014."""

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BATCH = ROOT / "save/014_DataV4_NoES100_EqualRel_A_4seeds"
METHODS = {"TR4": "A__shared_private_grouped_uv", "LoRA1": "A__lora1", "LoRA16": "A__lora16"}
SEEDS = (7, 2025, 3407, 42)
TASKS = {"cwru-v4": (3611, 10), "cmapss-v4": (248, 0), "tep-v4": (42000, 21)}
MODES = ("with_prompt", "without_prompt")


def require(test, note):
    if not test:
        raise ValueError(note)


def read(path):
    return json.loads(path.read_text())


def records(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def close(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1.0e-10), (a, b))


def check_class(y, p, n):
    tp = Counter(t for t, r in zip(y, p) if t == r)
    true = Counter(y)
    pred = Counter(p)
    classes = [str(i) for i in range(n)]
    require(set(true) == set(classes), "class coverage")
    invalid = [k for k in p if k not in true]
    metrics = dict(
        f1=mean(2 * tp[k] / (true[k] + pred[k]) for k in classes),
        acc=100 * sum(tp.values()) / len(y),
        invalid_rate=len(invalid) / len(y),
    )
    return metrics, dict(
        invalid=len(invalid), top_invalid=Counter(invalid).most_common(5), top_predictions=pred.most_common(5)
    )


def check_rul(y, p):
    err = [float(v) - float(t) for t, v in zip(y, p)]
    require(all(0 <= float(r) <= 125.0001 for r in p), "RUL range")
    return dict(rmse=math.sqrt(mean(v * v for v in err)), mae=mean(abs(v) for v in err)), dict(
        bias=mean(err), mean_prediction=mean(map(float, p)), sd_prediction=stdev(map(float, p))
    )


def main():
    rows, checks, diagnostics, summaries, contrasts = [], [], [], [], []
    ref = {(int(row["seed"]), row["method"]): row for row in records(BATCH / "per_seed.csv")}
    seen = {}
    for method, full in METHODS.items():
        for seed in SEEDS:
            out = HERE / "results" / f"seed{seed}" / method
            run = read(out / "result.json")
            arc = ref[seed, full]
            src = ROOT / run["source"]
            require(
                run["seed"] == seed and run["method"] == method and src.name == Path(arc["run_dir"]).name, src
            )
            require(
                run["best"]
                == read(src / "test_metrics.json")["checkpoint"]
                == read(src / "checkpoints/index.json")["best"],
                src,
            )
            require(sha(src / "checkpoints" / run["best"]["file"]) == run["checkpoint_sha256"], src)
            require(run["fp32"] and not run["tf32"] and run["batch_size"] == 128, src)
            close(arc["rul_reference"], run["reference"])
            scores = {key: 0.0 for key in MODES}
            base = dict(method=method, seed=seed, best_epoch=run["best"]["epoch"])
            for task, (n, nclass) in TASKS.items():
                pth = out / f"{task}.csv"
                saved = run["tasks"][task]
                require(sha(pth) == saved["sha256"], pth)
                original = records(src / "test_outputs" / f"{task}_predictions.csv")
                data = records(pth)
                require(len(data) == len(original) == n, pth)
                labels = [r["label"] for r in data]
                require(seen.setdefault(task, labels) == labels, pth)
                for i, (r, a) in enumerate(zip(data, original)):
                    require(
                        i == int(r["sample_index"]) == int(a["sample_index"])
                        and r["label"] == a["label"]
                        and r["with_prompt"] == a["prediction"],
                        (pth, i),
                    )
                replay = n if not nclass else 128
                require(replay == saved["replay_rows"], pth)
                diff = [
                    (
                        abs(float(r["with_prompt"]) - float(r["prompt_replay"]))
                        if not nclass
                        else int(r["with_prompt"] != r["prompt_replay"])
                    )
                    for r in data[:replay]
                ]
                require(max(diff) <= (0 if nclass else 1.0e-4), pth)
                checks.append(
                    dict(
                        **base,
                        task=task,
                        rows=n,
                        replay_rows=replay,
                        max_diff=max(diff),
                        checkpoint=run["best"]["file"],
                        checkpoint_sha256=run["checkpoint_sha256"],
                        predictions_sha256=saved["sha256"],
                    )
                )
                truth = [str(int(float(t))) for t in labels]
                metrics = {}
                aux = {}
                for mode in MODES:
                    preds = [r[mode] for r in data]
                    val, diag = check_class(truth, preds, nclass) if nclass else check_rul(truth, preds)
                    aux[mode] = diag
                    for name, value in val.items():
                        close(value, saved[mode][name])
                        if mode == MODES[0]:
                            close(value, arc[f"{task}_{name}"])
                    if nclass:
                        scores[mode] += (1 - val["f1"]) / 3
                        val["invalid_pct"] = 100 * val.pop("invalid_rate")
                    else:
                        scores[mode] += val["rmse"] / run["reference"] / 3
                    metrics[mode] = val
                if nclass:
                    aux["correct_to_wrong"] = sum(
                        r["with_prompt"] == t and r["without_prompt"] != t for t, r in zip(truth, data)
                    )
                    aux["wrong_to_correct"] = sum(
                        r["with_prompt"] != t and r["without_prompt"] == t for t, r in zip(truth, data)
                    )
                    aux["changed"] = sum(r["with_prompt"] != r["without_prompt"] for r in data)
                diagnostics.append(dict(**base, task=task, **aux))
                for metric, before in metrics[MODES[0]].items():
                    after = metrics[MODES[1]][metric]
                    rows.append(
                        dict(
                            **base, task=task, metric=metric, before=before, after=after, delta=after - before
                        )
                    )
            close(scores[MODES[0]], arc["test_relative_error"])
            for mode in MODES:
                close(scores[mode], run["relative_error"][mode])
            rows.append(
                dict(
                    **base,
                    task="joint",
                    metric="relative_error",
                    before=scores[MODES[0]],
                    after=scores[MODES[1]],
                    delta=scores[MODES[1]] - scores[MODES[0]],
                )
            )
    for task, metric in dict.fromkeys((r["task"], r["metric"]) for r in rows):
        by_method = {}
        for method in METHODS:
            subset = [r for r in rows if (r["method"], r["task"], r["metric"]) == (method, task, metric)]
            require([r["seed"] for r in subset] == list(SEEDS), subset)
            stats = {}
            for key in ["before", "after", "delta"]:
                v = [r[key] for r in subset]
                stats[key] = mean(v)
                stats[key + "_sd"] = stdev(v)
            direction = -1 if metric in ("acc", "f1") else 1
            impacts = [direction * r["delta"] for r in subset]
            by_method[method] = impacts
            summaries.append(
                dict(
                    method=method, task=task, metric=metric, **stats, worse_seeds=sum(i > 0 for i in impacts)
                )
            )
        for other in ("LoRA1", "LoRA16"):
            gap = [b - a for a, b in zip(by_method["TR4"], by_method[other])]
            contrasts.append(
                dict(
                    task=task,
                    metric=metric,
                    other=other,
                    other_drop_minus_tr4_drop=mean(gap),
                    paired_sd=stdev(gap),
                    smaller_TR4_drop_count=sum(i > 0 for i in gap),
                )
            )
    save_csv("summary.csv", summaries)
    save_csv("paired_by_seed.csv", rows)
    save_csv("verification.csv", checks)
    save_csv("drop_contrasts.csv", contrasts)
    payload = dict(
        summary=summaries,
        paired=rows,
        diagnostics=diagnostics,
        contrasts=contrasts,
        verification=dict(
            runs=len(ref),
            rows=sum(c["rows"] for c in checks),
            replays=sum(c["replay_rows"] for c in checks),
            max_diff=max(c["max_diff"] for c in checks),
        ),
    )
    (HERE / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    print(payload["verification"])
    for r in summaries:
        print(
            r["method"],
            r["task"],
            r["metric"],
            *(f"{r[k]:.6f}" for k in ["before", "after", "delta", "delta_sd"]),
            r["worse_seeds"],
        )


if __name__ == "__main__":
    main()
