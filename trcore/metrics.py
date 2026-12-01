"""Fixed-label metrics and validation-only checkpoint/early-stop policy."""

import math

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from .data import RUL_SCALES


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
    # PSM F1 is one-vs-rest for label '1'; also report exact-match accuracy.
    score = f1_score(truth, pred, labels=["1"] if task in {"psm", "psm-old"} else classes,
                     average="macro", zero_division=0)
    return {"acc": float(100 * accuracy_score(truth, pred)), "f1": float(score),
            "mcc": float(100 * matthews_corrcoef(truth, pred)),
            "invalid_rate": sum(p not in classes for p in pred) / len(pred), "samples": len(truth)}


def selection_score(metrics, balance_weight=0.1):
    errors = {}
    for task, values in metrics.items():
        error = values["rmse"] / RUL_SCALES[task] if task in RUL_SCALES else 1.0 - values["f1"]
        if not math.isfinite(error) or error < 0:
            raise ValueError(f"Nonfinite or negative validation error for {task}")
        errors[task] = error
    if not errors:
        raise ValueError("Cannot select a checkpoint without validation metrics")
    return max(errors.values()) + balance_weight * sum(errors.values()) / len(errors), errors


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
