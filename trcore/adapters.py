"""Three-core TR parameters, structural grouping and explicit forward execution.

W[l,i,o] = sum(a,b,c) L[a,l,b] I[b,i,c] d[l,c] O[c,o,a].
The closure signs d are all +1 unless stack coding is enabled for the FFN.
Compute modes change contraction order, never parameters or adapter placement.
"""

from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import LORA_RANKS
from .layer_routing import SparseBlockRouter, build_layer_router


STACK_SIGNS = {"encoder": (1, 1, 1, 1), "decoder": (1, 1, -1, -1)}


def _input_core(group, index):
    signs = getattr(group, "closure_signs", None)
    return group.g_in if signs is None else group.g_in * signs[index]


class TRGroup(nn.Module):
    def __init__(self, layers, inputs, outputs, rank, tasks=(), *, layer_routing="none",
                 routing_bank_size=0, routing_temperature=1.0, routing_context_dim=16):
        super().__init__()
        self.layers, self.inputs, self.outputs, self.rank = layers, inputs, outputs, rank
        self.is_dynamic = layer_routing == "dynamic_core_bank"
        std = (2.0 / inputs) ** (1.0 / 3.0) / math.sqrt(rank)
        self.g_layer = nn.Parameter(torch.randn(rank, layers, rank) * std)
        self.g_in = nn.Parameter(torch.randn(rank, inputs, rank) * std)
        self.g_out = nn.Parameter(torch.randn(rank, outputs, rank) * std)
        nn.init.zeros_(self.g_out)
        self.task_layers = None
        self.layer_router, keep_base_core = build_layer_router(
            layer_routing, self.g_layer, layers, rank, tasks, routing_bank_size,
            routing_temperature, routing_context_dim)
        if not keep_base_core:
            self.register_parameter("g_layer", None)
        if tasks and layer_routing == "none":
            # Copies consume no RNG; initialization matches the shared-layer baseline.
            self.task_layers = nn.ParameterDict({
                task: nn.Parameter(self.g_layer.detach().clone()) for task in tasks})
            self.register_parameter("g_layer", None)

    def layer_core(self, task=None, context=None):
        if self.layer_router is not None:
            if self.is_dynamic:
                return self.layer_router.layer_core(self.g_layer, task, context)
            return self.layer_router.layer_core(self.g_layer, task)
        if self.task_layers is None:
            return self.g_layer
        if task not in self.task_layers:
            raise ValueError(f"Task-specific TR needs a configured task, got {task!r}")
        return self.task_layers[task]

    def layer_slice(self, index, task=None, context=None):
        if self.layer_router is not None:
            if self.is_dynamic:
                return self.layer_router.layer_slice(self.g_layer, index, task, context)
            return self.layer_router.layer_slice(self.g_layer, index, task)
        return self.layer_core(task)[:, index, :]

    def weight(self, index, task=None, context=None):
        core = self.layer_slice(index, task, context)
        g_in = _input_core(self, index)
        if core.ndim == 3:
            return torch.einsum("nab,bic,coa->nio", core, g_in, self.g_out)
        return torch.einsum("ab,bic,coa->io", core, g_in, self.g_out)

    def factors(self, index, task=None):
        u = torch.einsum("ab,bic->iac", self.layer_slice(index, task), _input_core(self, index))
        return u.reshape(self.inputs, self.rank**2), self.output_factor()

    def input_factor(self):
        return self.g_in.permute(1, 0, 2).reshape(self.inputs, self.rank**2)

    def output_factor(self):
        return self.g_out.permute(2, 0, 1).reshape(self.rank**2, self.outputs)


class Execution:
    """One explicit scope per outer model forward/generate; no global hooks.

    Tensors stay attached to autograd and caches are cleared even on exceptions.
    This owner is not an nn.Module and owns no trainable state.
    """

    def __init__(self, compute="uv", cross_kv_dropout="shared"):
        self.compute = compute
        self.cross_kv_dropout = cross_kv_dropout
        self.active = False
        self.task = None
        self.context = None
        self.record_routing_stats = False
        self._scope_record_stats = False
        self.aux_losses = []
        self.cache = {}
        self.builds = {}
        self.block_router = None
        self.routes = None

    @contextmanager
    def scope(self, task=None, context=None, *, record_stats=None):
        if self.active:
            raise RuntimeError("Concurrent/reentrant forwards are unsupported")
        self.active = True
        self.task = task
        self.context = context
        self._scope_record_stats = self.record_routing_stats if record_stats is None else bool(record_stats)
        self.aux_losses = []
        self.cache.clear()
        self.builds.clear()
        try:
            if self.block_router is not None:
                self.routes = self.block_router(task)
            yield
        finally:
            self.routes = None
            self.cache.clear()
            self.aux_losses = []
            self.active = False
            self.task = None
            self.context = None
            self._scope_record_stats = False

    def aux_loss(self):
        if not self.aux_losses:
            return None
        return torch.stack(self.aux_losses).mean()

    def cached(self, key, build):
        if not self.active:
            raise RuntimeError("Adapter execution requires an outer Execution.scope()")
        if key not in self.cache:
            self.cache[key] = build()
            self.builds[key[0]] = self.builds.get(key[0], 0) + 1
        return self.cache[key]

    @staticmethod
    def input_key(tag, x, p, training):
        version = None if x.is_inference() else x._version
        return (tag, id(x), version, x.dtype, x.device, p, training, torch.is_grad_enabled())

    def drop(self, x, p, training, tag=None):
        if tag is None or self.cross_kv_dropout == "independent":
            return F.dropout(x, p, training)
        key = ("drop",) + self.input_key(tag, x, p, training)
        # Retain x so a temporary tensor's id cannot be recycled inside a scope.
        return self.cached(key, lambda: (x, F.dropout(x, p, training)))[1]

    def _dynamic_slice(self, adapter, batch_size):
        group, index = adapter.group, adapter.index

        def build_dynamic():
            core, bal_loss = group.layer_router.layer_core_and_balance(
                group.g_layer, self.task, self.context, record_stats=self._scope_record_stats)
            if torch.is_grad_enabled():
                self.aux_losses.append(bal_loss)
            return core

        core = self.cached(("dynamic_core", adapter.group_name), build_dynamic)
        layer_slice = core[:, :, index, :]  # [B, R, R]
        if batch_size != layer_slice.shape[0]:
            if batch_size % layer_slice.shape[0] != 0:
                raise ValueError(f"Dynamic routing batch mismatch: input={batch_size}, context={layer_slice.shape[0]}")
            layer_slice = layer_slice.repeat_interleave(batch_size // layer_slice.shape[0], dim=0)
        return layer_slice

    def delta(self, adapter, x):
        group, index = adapter.group, adapter.index
        mode = self.compute
        if getattr(group, "is_dynamic", False):
            layer_slice = self._dynamic_slice(adapter, x.shape[0])
            if mode == "dense":
                dropped = self.drop(x, adapter.p, adapter.training, adapter.cross_tag)
                weight = torch.einsum("nab,bic,coa->nio", layer_slice, group.g_in, group.g_out)
                return torch.einsum("n...i,nio->n...o", dropped, weight)
            if mode == "icr_uv" and adapter.cross_tag is not None:
                if adapter.p > 0 and self.cross_kv_dropout != "shared":
                    raise ValueError("ICR needs shared cross-K/V dropout")
                key = ("input_contraction", adapter.group_name) + self.input_key(
                    adapter.cross_tag, x, adapter.p, adapter.training)

                def contract():
                    dropped = self.drop(x, adapter.p, adapter.training, adapter.cross_tag)
                    b = self.cached(("g_in_mat", adapter.group_name), group.input_factor)
                    return x, (dropped @ b).reshape(*x.shape[:-1], group.rank, group.rank)

                z = self.cached(key, contract)[1]
            elif mode in {"direct", "uv", "grouped_uv", "icr_uv"}:
                dropped = self.drop(x, adapter.p, adapter.training, adapter.cross_tag)
                b = self.cached(("g_in_mat", adapter.group_name), group.input_factor)
                z = (dropped @ b).reshape(*x.shape[:-1], group.rank, group.rank)
            else:
                raise ValueError(f"Unknown compute mode {mode}")
            h = torch.einsum("n...rc,nar->n...ac", z, layer_slice)
            v = self.cached(("v", adapter.group_name), group.output_factor)
            return h.reshape(*x.shape[:-1], group.rank**2) @ v

        if mode == "icr_uv" and adapter.cross_tag is not None:
            if adapter.p > 0 and self.cross_kv_dropout != "shared":
                raise ValueError("ICR needs shared cross-K/V dropout")
            key = ("input_contraction", adapter.group_name) + self.input_key(
                adapter.cross_tag, x, adapter.p, adapter.training)

            def contract():
                dropped = self.drop(x, adapter.p, adapter.training, adapter.cross_tag)
                b = group.g_in.permute(1, 0, 2).reshape(group.inputs, group.rank**2)
                return x, (dropped @ b).reshape(*x.shape[:-1], group.rank, group.rank)

            z = self.cached(key, contract)[1]
            h = torch.einsum("...bc,ab->...ac", z, group.layer_slice(index, self.task))
            v = self.cached(("v", adapter.group_name), group.output_factor)
            return h.reshape(*x.shape[:-1], group.rank**2) @ v

        x = self.drop(x, adapter.p, adapter.training, adapter.cross_tag)
        if mode == "dense":
            return x @ group.weight(index, self.task)
        if mode == "direct":
            z = torch.einsum("...i,bic->...bc", x, _input_core(group, index))
            h = torch.einsum("ab,...bc->...ac", group.layer_slice(index, self.task), z)
            return torch.einsum("...ac,coa->...o", h, group.g_out)
        if mode in {"grouped_uv", "icr_uv"}:
            route = self.routes[group.stack_layout] if self.routes is not None else None

            def factors():
                core = group.layer_core(self.task)
                if route is not None:
                    core = core.index_select(1, route.indices)
                    if route.gates is not None:
                        core = core * route.gates[None, :, None]
                u = torch.einsum("alb,bic->liac", core, group.g_in)
                signs = getattr(group, "closure_signs", None)
                if signs is not None:
                    # Sign the shared I–O bond c before flattening (a,c). V stays shared.
                    u = u * signs.to(dtype=u.dtype)[:, None, None, :]
                return u.reshape(core.shape[1], group.inputs, group.rank**2)

            row = route.slots[index] if route is not None else index
            u = self.cached(("grouped_u", adapter.group_name), factors)[row]
            v = self.cached(("v", adapter.group_name), group.output_factor)
        elif mode == "uv":
            u, v = group.factors(index, self.task)
        else:
            raise ValueError(f"Unknown compute mode {mode}")
        return (x @ u) @ v


class TRAdapter(nn.Module):
    def __init__(self, group, group_name, index, execution, p=0.1, scale=1.0, cross_tag=None):
        super().__init__()
        # Register shared parameters once, in backbone.tr_groups, not per site.
        object.__setattr__(self, "group", group)
        self.group_name, self.index = group_name, index
        self.execution, self.p, self.scale, self.cross_tag = execution, p, scale, cross_tag

    def forward(self, x):
        return self.execution.delta(self, x) * self.scale


class TRLinear(nn.Module):
    def __init__(self, base, adapter):
        super().__init__()
        self.base = base
        self.adapter = adapter
        self.in_features, self.out_features = base.in_features, base.out_features

    @property
    def weight(self):
        # T5's FFN inspects wo.weight.dtype before invoking the projection.
        return self.base.weight

    def forward(self, x):
        base = self.base(x)
        routes = self.adapter.execution.routes
        if routes is not None and self.adapter.index not in routes[self.adapter.group.stack_layout].slots:
            return base
        return base + self.adapter(x)


class TRBlock(nn.Module):
    def __init__(self, base, adapter):
        super().__init__()
        self.base = base
        self.adapter = adapter

    @property
    def layer(self):
        return self.base.layer

    @property
    def is_decoder(self):
        return self.base.is_decoder

    def forward(self, hidden_states, *args, **kwargs):
        output = self.base(hidden_states, *args, **kwargs)
        return (output[0] + self.adapter(hidden_states),) + output[1:]


class TRSublayer(nn.Module):
    """Parallel to the whole pre-norm sublayer; T5 already adds the main residual."""
    def __init__(self, base, adapter):
        super().__init__()
        self.base, self.adapter = base, adapter

    def forward(self, hidden_states, *args, **kwargs):
        output = self.base(hidden_states, *args, **kwargs)
        delta = self.adapter(hidden_states)
        if isinstance(output, tuple):  # attention returns cache and position bias as well
            return (output[0] + delta,) + output[1:]
        return output + delta  # T5LayerFF returns just the hidden states


class SharedLoRADropout(nn.Module):
    def __init__(self, execution, tag, p):
        super().__init__()
        self.execution, self.tag, self.p = execution, tag, p

    def forward(self, x):
        return self.execution.drop(x, self.p, self.training, self.tag)


def matrix_sites(backbone):
    for stack_name in ("encoder", "decoder"):
        for layer, block in enumerate(getattr(backbone, stack_name).block):
            attentions = [("self_attn", block.layer[0].SelfAttention, 0, "SelfAttention")]
            if stack_name == "decoder":
                attentions.append(("cross_attn", block.layer[1].EncDecAttention, 1, "EncDecAttention"))
            for kind, attention, offset, attr in attentions:
                for projection in ("q", "k", "v", "o"):
                    path = f"{stack_name}.block.{layer}.layer.{offset}.{attr}.{projection}"
                    yield stack_name, layer, kind, projection, attention, path
            ffn_index = 1 if stack_name == "encoder" else 2
            ffn = block.layer[ffn_index].DenseReluDense
            for projection in ("wi", "wo"):
                if not hasattr(ffn, projection):
                    raise ValueError("This framework targets T5-base's non-gated wi/wo FFN")
                path = f"{stack_name}.block.{layer}.layer.{ffn_index}.DenseReluDense.{projection}"
                yield stack_name, layer, "ffn", projection, ffn, path


def group_name(stack, kind, projection, sharing):
    if sharing not in {"separate", "ffn_cross", "self_attn_cross", "attn_cross"}:
        raise ValueError(f"Invalid sharing: {sharing}")
    if kind == "ffn" and sharing != "separate":
        return f"ffn__{projection}"
    if sharing == "self_attn_cross" and kind == "self_attn":
        return f"self_attn__{projection}"
    if sharing == "attn_cross" and kind != "ffn":
        return f"attn__{projection}"
    return f"{stack}__{kind}__{projection}"


def install_adapters(backbone, config, execution):
    """Return backbone plus exact adapter membership for experiment metadata."""
    backbone.requires_grad_(False)
    if config.method in LORA_RANKS:
        from peft import LoraConfig, get_peft_model

        backbone = get_peft_model(backbone, LoraConfig(
            r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=config.adapter_dropout,
            target_modules=["q", "k", "v", "o", "wi", "wo"], bias="none", task_type="SEQ_2_SEQ_LM"))
        sites = []
        for stack, layer, kind, projection, parent, path in matrix_sites(backbone.get_base_model()):
            if kind == "cross_attn" and projection in {"k", "v"} and config.cross_kv_dropout == "shared":
                parent_module = getattr(parent, projection)
                parent_module.lora_dropout["default"] = SharedLoRADropout(execution, f"cross.{projection}", config.adapter_dropout)
            sites.append(path)
        return backbone, {"method": config.method, "compute": "official_peft_lora",
                          "rank": config.lora_rank, "alpha": config.lora_alpha,
                          "layer_routing": config.layer_routing, "routing_bank_size": config.routing_bank_size,
                          "routing_temperature": config.routing_temperature,
                          "cross_kv_dropout": config.cross_kv_dropout, "sites": sites, "site_count": len(sites)}

    members = {}
    if config.method == "matrix_tr":
        for stack, layer, kind, projection, parent, path in matrix_sites(backbone):
            key = group_name(stack, kind, projection, config.sharing)
            # Keep the old attn_cross order: encoder-self, decoder-self, decoder-cross.
            order = (0 if stack == "encoder" else 1 if kind != "cross_attn" else 2, layer)
            cross_tag = f"cross.{projection}" if kind == "cross_attn" and projection in {"k", "v"} else None
            base = getattr(parent, projection)
            members.setdefault(key, []).append((order, parent, projection, path, base.in_features, base.out_features, cross_tag))
    elif config.method == "sublayer_tr":
        width = backbone.config.d_model
        for stack, roles in (("encoder", ("self_attn", "ffn")),
                             ("decoder", ("self_attn", "cross_attn", "ffn"))):
            for depth, block in enumerate(getattr(backbone, stack).block):
                if len(block.layer) != len(roles):
                    raise ValueError(f"Unexpected {stack} block layout at depth {depth}")
                for offset, role in enumerate(roles):
                    path = f"{stack}.block.{depth}.layer.{offset}"
                    members.setdefault(f"{stack}__{role}", []).append(
                        (depth, block.layer, offset, path, width, width, None))
    else:
        for stack_name in ("encoder", "decoder"):
            blocks = getattr(backbone, stack_name).block
            key = stack_name if config.block_sharing == "separate" else "block_cross"
            for layer, block in enumerate(blocks):
                order = (0 if stack_name == "encoder" else 1, layer)
                members.setdefault(key, []).append((order, blocks, layer, f"{stack_name}.block.{layer}", backbone.config.d_model, backbone.config.d_model, None))
    groups = nn.ModuleDict()
    sparse = config.layer_routing == "sparse_routing"
    if sparse:
        depth = len(backbone.encoder.block)
        if depth != len(backbone.decoder.block):
            raise ValueError("sparse_routing expects equal encoder and decoder depth")
    report = {"method": config.method, "compute": config.compute, "rank": config.tr_rank,
              "scaling": config.tr_scale, "cross_kv_dropout": config.cross_kv_dropout,
              "layer_core_tasks": list(config.tasks) if config.task_layer_cores else [],
              "layer_routing": config.layer_routing, "routing_bank_size": config.routing_bank_size,
              "routing_temperature": config.routing_temperature,
              "routing_context_dim": config.routing_context_dim,
              "routing_balance_weight": config.routing_balance_weight,
              "routing_use_fft": config.routing_use_fft,
              "groups": [], "site_count": sum(map(len, members.values()))}
    if config.ffn_closure_code == "stack_sign":
        report["ffn_closure_code"] = config.ffn_closure_code
        report["ffn_closure_signs"] = {stack: list(signs) for stack, signs in STACK_SIGNS.items()}
    for key, entries in members.items():
        entries.sort(key=lambda entry: entry[0])
        shapes = {(entry[4], entry[5]) for entry in entries}
        if len(shapes) != 1:
            raise ValueError(f"Cannot share differently shaped matrices: {key}: {shapes}")
        inputs, outputs = shapes.pop()
        group_routing = "none" if sparse else config.layer_routing
        group = TRGroup(len(entries), inputs, outputs, config.tr_rank,
                        config.tasks if config.task_layer_cores or group_routing != "none" else (),
                        layer_routing=group_routing, routing_bank_size=config.routing_bank_size,
                        routing_temperature=config.routing_temperature,
                        routing_context_dim=config.routing_context_dim)
        if config.ffn_closure_code == "stack_sign" and key in ("ffn__wi", "ffn__wo"):
            signs = [STACK_SIGNS[entry[3].split(".", 1)[0]] for entry in entries]
            group.register_buffer("closure_signs", group.g_in.new_tensor(signs), persistent=False)
        if sparse:
            # Entries sort by encoder self, decoder self, decoder cross and then depth.
            # Decoder self and cross must use exactly the same block decisions.
            group.stack_layout = tuple(int(entries[i][0][0] != 0) for i in range(0, len(entries), depth))
        groups[key] = group
        report["groups"].append({"name": key, "layers": len(entries), "in_features": inputs,
                                  "out_features": outputs, "parameters": sum(p.numel() for p in group.parameters()),
                                  "members": [{"index": i, "module": e[3]} for i, e in enumerate(entries)]})
        for index, (_, parent, attr, _, _, _, tag) in enumerate(entries):
            adapter = TRAdapter(group, key, index, execution, config.adapter_dropout, config.tr_scale, tag)
            if config.method == "matrix_tr":
                setattr(parent, attr, TRLinear(getattr(parent, attr), adapter))
            elif config.method == "sublayer_tr":
                parent[attr] = TRSublayer(parent[attr], adapter)
            else:
                parent[attr] = TRBlock(parent[attr], adapter)
    backbone.tr_groups = groups
    if sparse:
        layouts = sorted({group.stack_layout for group in groups.values()})
        router = SparseBlockRouter(config.tasks, depth, config.seed, config.routing_temperature, layouts,
                                   top_k=config.sparse_top_k)
        backbone.tr_block_router = execution.block_router = router
        report["block_router"] = {
            "top_k_per_stack": router.top_k, "depth": depth, "estimator": "straight_through_k_softmax",
            "parameters": sum(p.numel() for p in router.parameters()),
            "active_sites": report["site_count"] // depth * router.top_k}
    return backbone, report
