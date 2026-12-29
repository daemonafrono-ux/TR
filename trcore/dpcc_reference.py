"""Independent train-fold reference batches for private core compensation."""

import csv
from pathlib import Path
import random

import numpy as np
import torch


class DPCCReferences:
    refresh_interval = 64
    batch_size = 20
    loads = (0, 1, 2)

    def __init__(self, config, train):
        self.train = train
        self.precision = config.train_precision
        self.rng = np.random.default_rng([config.seed, 0x44504343])
        self.refreshes = 0
        cwru = train["cwru-v4"]
        # The CSV uses pre-split array indices. Sampler positions must index
        # the training dataset so its per-fold normalization is also applied.
        positions = {int(idx): pos for pos, idx in enumerate(cwru.indices)}
        if len(positions) != len(cwru):
            raise ValueError("Duplicate CWRU training indices")
        cells = {(hp, y): [] for hp in self.loads for y in range(10)}
        seen = set()
        with (Path(config.data_root) / "cwru-v4/windows.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] != "train":
                    continue
                idx = int(row["index"])
                if idx not in positions:
                    continue
                hp, y = int(row["load_hp"]), int(row["class_id"])
                if idx in seen or (hp, y) not in cells or cwru.y[idx] != y:
                    raise ValueError(f"Inconsistent CWRU training metadata at index {idx}")
                seen.add(idx)
                cells[hp, y].append(positions[idx])
        if len(seen) != len(cwru) or any(len(v) < self.batch_size // 10 for v in cells.values()):
            raise ValueError("DPCC requires CWRU training metadata for ten classes across 0/1/2 HP")
        self.cells = {k: np.asarray(v, dtype=np.int64) for k, v in cells.items()}
        if any(len(train[t]) < self.batch_size for t in ("cmapss-full", "tep-v4")):
            raise ValueError("DPCC requires at least 20 training samples per task")

    def batches(self):
        """Yield three load-specific class-balanced batches and two uniform batches."""
        for hp in self.loads:
            indices = (idx for y in range(10) for idx in self.rng.choice(
                self.cells[hp, y], size=self.batch_size // 10, replace=False))
            yield "cwru-v4", hp, [self.train["cwru-v4"][idx] for idx in indices]
        for task in ("cmapss-full", "tep-v4"):
            dataset = self.train[task]
            indices = self.rng.choice(len(dataset), size=self.batch_size, replace=False)
            yield task, None, [dataset[idx] for idx in indices]

    def refresh(self, dpcc, model, collator, device):
        """Run one independent graph at a time, with dropout disabled and gradients enabled."""
        from .engine import to_device, training_autocast

        was_training = model.training
        py_state, np_state = random.getstate(), np.random.get_state()
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            try:
                model.eval()
                for task, hp, rows in self.batches():
                    batch = to_device(collator(rows), device)
                    with training_autocast(device, self.precision):
                        loss = model(batch)["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite DPCC reference loss for {task}, load={hp}")
                    if hp is None:
                        dpcc.observe(task, loss)
                    else:
                        dpcc.observe(task, loss, load_hp=hp)
                    del loss, batch
                self.refreshes += 1
            finally:
                model.train(was_training)
                random.setstate(py_state)
                np.random.set_state(np_state)

    def diagnostics(self, dpcc, warmup_steps):
        values = dpcc.diagnostics()
        first = values.get("first_correction_step")
        return dict(values, refresh_interval=self.refresh_interval, refreshes=self.refreshes,
                    reference_batch_size=self.batch_size, warmup_steps=warmup_steps,
                    first_correction_global_step=warmup_steps + first if first else None)
