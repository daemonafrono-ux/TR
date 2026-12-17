"""Fixed-label metrics and validation-only checkpoint/early-stop policy."""

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from .config import PSM_TASKS, SELECTION_MODES
from .data import RUL_SCALES


def compute_rul_references(train_datasets, fixed_reference=0.0):
    """Return per-task R0 denominators for RUL tasks using training labels only (zero val/test leakage).

    fixed_reference > 0 uses that explicit R0; fixed_reference == 0 automatically uses the
    training-split RUL standard deviation (NRMSE), falling back to RUL_SCALES for toy mocks.
    """
    if not math.isfinite(fixed_reference) or fixed_reference < 0:
        raise ValueError("selection_rul_reference must be finite and nonnegative")
    references = {}
    for task, dataset in train_datasets.items():
        if task not in RUL_SCALES:
            continue
        if fixed_reference > 0:
            references[task] = float(fixed_reference)
            continue
        if hasattr(dataset, "y") and hasattr(dataset, "indices") and len(dataset.indices) > 0:
            values = np.asarray(dataset.y[dataset.indices], dtype=np.float64)
            std = float(np.std(values))
            if math.isfinite(std) and std > 0:
                references[task] = std
                continue
        references[task] = float(RUL_SCALES[task])
    return references


def task_metrics(task, targets, predictions, classes=None):
    if not targets or len(targets) != len(predictions):
        raise ValueError("Nonempty, aligned predictions and labels required")
    if task in RUL_SCALES:
        numeric, invalid = [], 0
        for prediction in predictions:
            try:
                value = float(prediction)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite prediction")
            except (TypeError, ValueError):
                value = 0.0
                invalid += 1
            numeric.append(value)
        error = np.asarray(numeric, dtype=np.float64) - np.asarray(targets, dtype=np.float64)
        return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(np.abs(error))),
                "invalid_rate": invalid / len(targets), "samples": len(targets)}
    truth = [str(int(x)) for x in targets]
    pred = [str(x).strip() for x in predictions]
    if not classes or set(truth) - set(classes):
        raise ValueError("Ground truth contains an unknown classification label")
    # Invalid outputs stay invalid, not coerced into a valid negative class.
    # PSM and TEP both use one-vs-rest F1 for the detected condition.
    score = f1_score(truth, pred, labels=["1"] if task in (*PSM_TASKS, "tep") else classes,
                     average="macro", zero_division=0)
    return {"acc": float(100 * accuracy_score(truth, pred)), "f1": float(score),
            "mcc": float(100 * matthews_corrcoef(truth, pred)),
            "invalid_rate": sum(p not in classes for p in pred) / len(pred), "samples": len(truth)}


def selection_score(metrics, balance_weight=0.1, *, mode="equal_relative", rul_references=None):
    if mode not in SELECTION_MODES:
        raise ValueError(f"selection_mode must be one of {SELECTION_MODES}")
    errors = {}
    for task, values in metrics.items():
        if task in RUL_SCALES:
            if mode == "equal_relative" and rul_references and task in rul_references:
                scale = float(rul_references[task])
            else:
                scale = float(RUL_SCALES[task])
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid RUL reference scale for {task}: {scale}")
            error = values["rmse"] / scale
        else:
            error = 1.0 - values["f1"]
        if not math.isfinite(error) or error < 0:
            raise ValueError(f"Nonfinite or negative validation error for {task}")
        errors[task] = error
    if not errors:
        raise ValueError("Cannot select a checkpoint without validation metrics")
    mean_error = sum(errors.values()) / len(errors)
    if mode == "equal_relative":
        return mean_error, errors
    return max(errors.values()) + balance_weight * mean_error, errors


class EarlyStop:
    def __init__(self, patience, min_epochs, min_delta, enabled=True):
        self.patience, self.min_epochs, self.min_delta, self.enabled = patience, min_epochs, min_delta, enabled
        self.anchor = math.inf
        self.counter = 0

    def update(self, score, epoch, warmup_finished=True):
        if not math.isfinite(score):
            raise ValueError("Nonfinite checkpoint selection score")
        improved = self.anchor - score > self.min_delta
        eligible = epoch >= self.min_epochs and warmup_finished
        if improved:
            self.anchor = score
        self.counter = 0 if improved or not eligible else self.counter + 1
        return self.enabled and self.counter >= self.patience
