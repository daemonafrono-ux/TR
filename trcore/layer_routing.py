"""Task-conditioned layer cores; independent of adapter placement and execution."""

import math

import torch
from torch import nn
from torch.nn import functional as F

LAYER_ROUTING_MODES = ("none", "shared_private", "core_bank")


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


def build_layer_router(mode, base_core, layers, rank, tasks, bank_size=0, temperature=1.0):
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
    return CoreBankLayerRouter(base_core, layers, rank, tasks, bank_size, temperature), False


def export_routing_diagnostics(model):
    groups = getattr(model.base, "tr_groups", {})
    diagnostics = {name: group.layer_router.diagnostics() for name, group in groups.items()
                   if group.layer_router is not None}
    return diagnostics or None
