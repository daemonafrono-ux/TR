"""Task- and regime-conditioned layer cores; independent of adapter placement and execution."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

LAYER_ROUTING_MODES = ("none", "shared_private", "core_bank", "dynamic_core_bank")
# Per-block routing is registered once on the backbone, outside the group factory.
ROUTING_MODES = (*LAYER_ROUTING_MODES, "sparse_routing")


class SparseSlices(NamedTuple):
    indices: torch.Tensor
    gates: torch.Tensor | None
    slots: dict[int, int]  # full group index -> row of the compact grouped U


class SparseBlockRouter(nn.Module):
    """Task-specific hard top-K per stack, shared by all projections in a block."""

    top_k = 8

    def __init__(self, tasks, depth, seed, temperature, layouts, *, top_k=8):
        super().__init__()
        if type(top_k) is not int or not 1 <= top_k <= depth:
            raise ValueError(f"sparse_routing requires 1 <= top_k <= {depth} per stack")
        self.top_k = top_k
        self.depth = depth
        self.temperature = temperature
        # A layout enumerates consecutive depth-sized stacks in one TR group.
        # For example the shared FFN layout is (0, 1), encoder then decoder.
        self.layouts = layouts
        # Break initial ties without changing the TR or dropout RNG stream.
        rng = torch.Generator().manual_seed(seed + 11011)
        self.logits = nn.ParameterDict({
            task: nn.Parameter(torch.randn(2, depth, generator=rng) * 1e-4) for task in tasks})

    def _selected(self, scores):
        order = scores.detach().argsort(dim=1, descending=True, stable=True)
        return order[:, :self.top_k].sort(dim=1).values

    def forward(self, task):
        if task not in self.logits:
            raise ValueError(f"Sparse routing needs a configured task, got {task!r}")
        scores = self.logits[task]
        selected = self._selected(scores)
        # One host transfer for all Python branch decisions in this forward/generate.
        layers = selected.tolist()
        gates = None
        if self.training and torch.is_grad_enabled():
            # Straight-through estimator. Retained slices have exactly unit gain.
            # Normalization across the full stack also couples inactive scores to the loss.
            soft = self.top_k * (scores / self.temperature).softmax(dim=1)
            soft = soft.gather(1, selected)
            gates = 1 + (soft - soft.detach())
        plans = {}
        for layout in self.layouts:
            indices = torch.cat([selected[s] + i * self.depth for i, s in enumerate(layout)])
            gains = torch.cat([gates[s] for s in layout]) if gates is not None else None
            slots = {i * self.depth + layer: i * self.top_k + row
                     for i, s in enumerate(layout) for row, layer in enumerate(layers[s])}
            plans[layout] = SparseSlices(indices, gains, slots)
        return plans

    @torch.no_grad()
    def diagnostics(self):
        tasks = {}
        for task, scores in self.logits.items():
            selected = self._selected(scores)
            tasks[task] = {
                stack: {"selected_layers": (selected[i] + 1).tolist(), "logits": scores[i].tolist()}
                for i, stack in enumerate(("encoder", "decoder"))}
        return {"mode": "sparse_routing", "top_k_per_stack": self.top_k, "depth": self.depth,
                "layer_numbering": "1-based", "tasks": tasks}


class RegimeContextEncoder(nn.Module):
    """Shared lightweight summary encoder mapping raw time series [B, T, D] -> [B, context_dim]."""

    def __init__(self, input_dim, context_dim=16, *, use_fft=True, dropout=0.1, seed=0):
        super().__init__()
        if type(input_dim) is not int or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if type(context_dim) is not int or context_dim < 1:
            raise ValueError("routing_context_dim must be a positive integer")
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.use_fft = bool(use_fft)
        feat_dim = input_dim * (6 if self.use_fft else 3)
        self.norm = nn.LayerNorm(feat_dim)
        self.fc1 = nn.Linear(feat_dim, context_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(context_dim, context_dim)
        # Local RNG avoids perturbing backbone/TR/head initialization.
        rng = torch.Generator().manual_seed(int(seed) + 20000)
        nn.init.xavier_uniform_(self.fc1.weight, generator=rng)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, generator=rng)
        nn.init.zeros_(self.fc2.bias)

    def extract_features(self, series):
        x = series.float()
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        rms = torch.sqrt(x.pow(2).mean(dim=1) + 1e-6)
        parts = [mean, std, rms]
        if self.use_fft:
            n_fft = max(x.shape[1], 6)
            power = torch.fft.rfft(x, n=n_fft, dim=1).abs().pow(2)[:, 1:, :]
            for band in torch.tensor_split(power, 3, dim=1):
                parts.append(torch.log1p(band.mean(dim=1)))
        return torch.cat(parts, dim=-1).to(series.dtype)

    def forward(self, series):
        h = self.norm(self.extract_features(series))
        h = self.drop(F.gelu(self.fc1(h)))
        return self.fc2(h)


class SharedPrivateLayerRouter(nn.Module):
    def __init__(self, base_core, layers, rank, tasks):
        super().__init__()
        self.layers = layers
        self.delta_layers = nn.ParameterDict({
            task: nn.Parameter(base_core.new_zeros(rank, layers, rank)) for task in tasks})
        self.gate_logits = nn.ParameterDict({
            task: nn.Parameter(base_core.new_zeros(layers)) for task in tasks})

    def _validate_task(self, task):
        if task not in self.delta_layers:
            raise ValueError(f"Layer routing needs a configured task, got {task!r}")

    def layer_core(self, base_core, task):
        self._validate_task(task)
        return base_core + torch.sigmoid(self.gate_logits[task])[None, :, None] * self.delta_layers[task]

    def layer_slice(self, base_core, index, task):
        self._validate_task(task)
        return base_core[:, index, :] + torch.sigmoid(self.gate_logits[task][index]) * self.delta_layers[task][:, index, :]

    def diagnostics(self):
        return {"mode": "shared_private",
                "gates": {task: torch.sigmoid(logits).detach().cpu().tolist()
                          for task, logits in self.gate_logits.items()},
                "delta_l2_norms": {task: [float(delta.detach()[:, layer, :].norm())
                                         for layer in range(self.layers)]
                                   for task, delta in self.delta_layers.items()}}


class CoreBankLayerRouter(nn.Module):
    def __init__(self, base_core, layers, rank, tasks, bank_size=0, temperature=1.0):
        super().__init__()
        if type(bank_size) is not int or bank_size < 0:
            raise ValueError("routing_bank_size must be an integer and nonnegative")
        self.bank_size = layers if bank_size == 0 else min(bank_size, layers)
        if self.bank_size < 1:
            raise ValueError("Core bank must contain at least one prototype")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("routing_temperature must be finite and positive")
        self.temperature = temperature
        self.bank = nn.Parameter(base_core[:, :self.bank_size, :].detach().clone())
        logits = base_core.new_zeros(layers, self.bank_size)
        if self.bank_size > 1:
            for layer in range(layers):
                anchor = layer if self.bank_size == layers else (layer * self.bank_size) // layers
                logits[layer, anchor] = math.log(self.bank_size - 1) * temperature
        self.route_logits = nn.ParameterDict({
            task: nn.Parameter(logits.clone()) for task in tasks})

    def _validate_task(self, task):
        if task not in self.route_logits:
            raise ValueError(f"Layer routing needs a configured task, got {task!r}")

    def weights(self, task):
        self._validate_task(task)
        return F.softmax(self.route_logits[task] / self.temperature, dim=-1)

    def layer_core(self, base_core, task):
        return torch.einsum("lk,akb->alb", self.weights(task), self.bank)

    def layer_slice(self, base_core, index, task):
        self._validate_task(task)
        w = F.softmax(self.route_logits[task][index] / self.temperature, dim=-1)
        return torch.einsum("k,akb->ab", w, self.bank)

    def diagnostics(self):
        return {"mode": "core_bank", "bank_size": self.bank_size, "temperature": self.temperature,
                "routing_weights": {task: self.weights(task).detach().cpu().tolist()
                                    for task in self.route_logits}}


class DynamicCoreBankLayerRouter(nn.Module):
    """Residual shared base core + sample- and task-conditioned prototype bank routing."""

    DEFAULT_BANK_SIZE = 4

    def __init__(self, base_core, layers, rank, tasks, bank_size=0, temperature=1.0, context_dim=16):
        super().__init__()
        if type(bank_size) is not int or bank_size < 0:
            raise ValueError("routing_bank_size must be an integer and nonnegative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("routing_temperature must be finite and positive")
        if type(context_dim) is not int or context_dim < 1:
            raise ValueError("routing_context_dim must be a positive integer")
        self.layers = layers
        self.rank = rank
        self.bank_size = self.DEFAULT_BANK_SIZE if bank_size == 0 else bank_size
        self.temperature = temperature
        self.context_dim = context_dim

        # Initialize residual prototypes deterministically from base_core slices (no global RNG).
        if self.bank_size <= layers:
            if self.bank_size == 1:
                anchors = [0]
            else:
                anchors = [round(k * (layers - 1) / (self.bank_size - 1)) for k in range(self.bank_size)]
            init_bank = base_core[:, anchors, :].detach().clone()
        else:
            anchors = [k % layers for k in range(self.bank_size)]
            init_bank = base_core[:, anchors, :].detach().clone()
            scales = torch.linspace(0.8, 1.2, self.bank_size, device=base_core.device, dtype=base_core.dtype)
            init_bank = init_bank * scales[None, :, None]
        self.bank = nn.Parameter(init_bank)

        # Zero-initialized task/layer residual scale guarantees exact Shared-TR equivalence at step 0.
        self.residual_scale = nn.ParameterDict({
            task: nn.Parameter(base_core.new_zeros(layers)) for task in tasks})
        # Task- and layer-specific static prior logits.
        self.route_logits = nn.ParameterDict({
            task: nn.Parameter(base_core.new_zeros(layers, self.bank_size)) for task in tasks})
        # Group-shared regime projection + per-layer depth modulation (no global RNG consumed).
        self.context_proj = nn.Parameter(base_core.new_zeros(self.bank_size, context_dim))
        if base_core.device.type != "meta":
            rng = torch.Generator().manual_seed(int(base_core.numel() * 17 + layers * 31 + self.bank_size * 7 + context_dim))
            weight = torch.empty(self.bank_size, context_dim, dtype=base_core.dtype, device="cpu")
            nn.init.normal_(weight, mean=0.0, std=0.02, generator=rng)
            with torch.no_grad():
                self.context_proj.copy_(weight.to(device=base_core.device))
        self.layer_context_scale = nn.Parameter(base_core.new_ones(layers, 1))
        self._runtime_stats = {}

    def _validate_task(self, task):
        if task not in self.route_logits:
            raise ValueError(f"Layer routing needs a configured task, got {task!r}")

    def reset_runtime_stats(self):
        self._runtime_stats = {}

    def _record_stats(self, task, weights):
        w = weights.detach().float()
        entropy = -(w * w.clamp_min(1e-12).log()).sum(dim=-1)  # [B, L]
        entry = self._runtime_stats.get(task)
        if entry is None:
            entry = {
                "count": 0,
                "sum_w": torch.zeros(self.layers, self.bank_size, dtype=torch.float64),
                "sum_w2": torch.zeros(self.layers, self.bank_size, dtype=torch.float64),
                "sum_entropy": torch.zeros(self.layers, dtype=torch.float64),
            }
            self._runtime_stats[task] = entry
        entry["count"] += int(w.shape[0])
        entry["sum_w"] += w.sum(dim=0, dtype=torch.float64).cpu()
        entry["sum_w2"] += w.pow(2).sum(dim=0, dtype=torch.float64).cpu()
        entry["sum_entropy"] += entropy.sum(dim=0, dtype=torch.float64).cpu()

    def weights(self, task, context):
        self._validate_task(task)
        if context is None:
            raise ValueError("dynamic_core_bank requires sample regime context")
        dyn = F.linear(context, self.context_proj)  # [B, K]
        logits = self.route_logits[task].unsqueeze(0) + self.layer_context_scale.unsqueeze(0) * dyn.unsqueeze(1)
        return F.softmax(logits / self.temperature, dim=-1)

    def layer_core_and_balance(self, base_core, task, context, *, record_stats=False):
        w = self.weights(task, context)  # [B, L, K]
        if record_stats:
            self._record_stats(task, w)
        delta = torch.einsum("nlk,akb->nalb", w, self.bank)
        scale = self.residual_scale[task][None, None, :, None]
        core = base_core.unsqueeze(0) + scale * delta
        mean_w = w.mean(dim=0)  # [L, K]
        bal_loss = self.bank_size * (mean_w - 1.0 / self.bank_size).pow(2).sum(dim=-1).mean()
        return core, bal_loss

    def layer_core(self, base_core, task, context=None):
        core, _ = self.layer_core_and_balance(base_core, task, context)
        return core

    def layer_slice(self, base_core, index, task, context=None):
        return self.layer_core(base_core, task, context)[:, :, index, :]

    def diagnostics(self):
        result = {
            "mode": "dynamic_core_bank",
            "bank_size": self.bank_size,
            "temperature": self.temperature,
            "context_dim": self.context_dim,
            "residual_scales": {task: scale.detach().cpu().tolist()
                                for task, scale in self.residual_scale.items()},
            "static_routing_weights": {task: F.softmax(logits.detach() / self.temperature, dim=-1).cpu().tolist()
                                       for task, logits in self.route_logits.items()},
            "layer_context_scales": self.layer_context_scale.detach().squeeze(-1).cpu().tolist(),
            "context_proj_l2_norm": float(self.context_proj.detach().norm()),
            "bank_l2_norms": [float(self.bank.detach()[:, k, :].norm()) for k in range(self.bank_size)],
        }
        if self._runtime_stats:
            dynamic_stats = {}
            for task, entry in self._runtime_stats.items():
                n = max(entry["count"], 1)
                mean_w = entry["sum_w"] / n
                var_w = (entry["sum_w2"] / n - mean_w.pow(2)).clamp_min(0.0)
                dynamic_stats[task] = {
                    "samples": entry["count"],
                    "mean_weights": mean_w.tolist(),
                    "std_weights": var_w.sqrt().tolist(),
                    "mean_entropy": (entry["sum_entropy"] / n).tolist(),
                }
            result["test_dynamic_stats"] = dynamic_stats
        return result


def build_layer_router(mode, base_core, layers, rank, tasks, bank_size=0, temperature=1.0, context_dim=16):
    if mode == "none":
        return None, True
    if mode not in LAYER_ROUTING_MODES:
        raise ValueError(f"layer_routing must be one of {LAYER_ROUTING_MODES}")
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Layer routing requires unique configured tasks")
    if type(bank_size) is not int or bank_size < 0:
        raise ValueError("routing_bank_size must be an integer and nonnegative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("routing_temperature must be finite and positive")
    if mode == "shared_private":
        return SharedPrivateLayerRouter(base_core, layers, rank, tasks), True
    if mode == "core_bank":
        return CoreBankLayerRouter(base_core, layers, rank, tasks, bank_size, temperature), False
    return DynamicCoreBankLayerRouter(base_core, layers, rank, tasks, bank_size, temperature, context_dim), True


def reset_routing_stats(model):
    for group in getattr(model.base, "tr_groups", {}).values():
        router = group.layer_router
        if router is not None and hasattr(router, "reset_runtime_stats"):
            router.reset_runtime_stats()


def export_routing_diagnostics(model):
    if hasattr(model.base, "tr_block_router"):
        return model.base.tr_block_router.diagnostics()
    groups = getattr(model.base, "tr_groups", {})
    diagnostics = {name: group.layer_router.diagnostics() for name, group in groups.items()
                   if group.layer_router is not None}
    return diagnostics or None
