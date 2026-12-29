"""Time series models for T5 adaptation and the Batch 010 LSTM baseline."""

import importlib.metadata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer

from .adapters import Execution, install_adapters
from .config import CMAPSS_TASKS, LORA_RANKS, SMALL_METHODS
from .data import RUL_SCALES
from .layer_routing import RegimeContextEncoder


NUMERIC_RUL_VALUES = tuple(range(0, 126, 5))


def numeric_rul_token_ids(tokenizer):
    """Use bare numeric vocabulary entries, avoiding SentencePiece's leading space."""
    ids = []
    for value in NUMERIC_RUL_VALUES:
        text = str(value)
        token_id = tokenizer.convert_tokens_to_ids(text)
        if (not isinstance(token_id, int) or token_id < 0 or token_id == tokenizer.unk_token_id
                or token_id in ids or tokenizer.decode([token_id], skip_special_tokens=True) != text):
            raise ValueError(f"Expected a distinct single numeric token for C-MAPSS RUL {text}")
        ids.append(token_id)
    return tuple(ids)


def dependency_info():
    import peft
    import transformers

    libraries = {}
    for module, version in ((transformers, "4.41.2"), (peft, "0.10.0")):
        if module.__version__ != version:
            raise RuntimeError(f"Expected {module.__name__}=={version}; use TR/.venv/bin/python")
        path = Path(module.__file__).resolve()
        if "TensorRing" in path.parts:
            raise RuntimeError(f"Refusing old-project dependency injection: {path}")
        libraries[module.__name__] = {"version": version, "file": str(path)}
    for name in ("torch", "numpy", "scikit-learn", "accelerate", "tokenizers", "sentencepiece", "safetensors"):
        libraries[name] = {"version": importlib.metadata.version(name)}
    return libraries


def numeric_rul_output(logits, targets, values):
    # Only the CE target is discretized. Predictions and metric targets stay continuous.
    if logits.dtype == torch.bfloat16:
        logits = logits.float()
    predictions = (logits.softmax(dim=-1) * values).sum(dim=-1)
    nearest = (targets[:, None] - values).abs().argmin(dim=-1)
    return {"loss": F.cross_entropy(logits, nearest), "predictions": predictions}


class TrainableModel(nn.Module):
    """Report and restore the trainable part of a model, including all baseline weights."""

    def parameter_report(self):
        trainable = {name: {"shape": list(p.shape), "count": p.numel()}
                     for name, p in self.named_parameters() if p.requires_grad}
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(v["count"] for v in trainable.values()),
                "trainable_tensors": trainable}

    def trainable_state(self):
        return {name: p.detach().cpu().clone() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        parameters = {name: p for name, p in self.named_parameters() if p.requires_grad}
        if parameters.keys() != state.keys():
            raise ValueError("Checkpoint trainable parameter names differ from model configuration")
        for name, p in parameters.items():
            if p.shape != state[name].shape:
                raise ValueError(f"Checkpoint shape mismatch: {name}")
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(state[name])


class TimeSeriesModel(TrainableModel):
    def __init__(self, backbone, config, input_dim, numeric_token_ids=None):
        super().__init__()
        self.settings = config.validate()
        hidden = backbone.config.d_model
        self.ts_projection = nn.Linear(input_dim, hidden)
        self.regression_head = nn.Linear(hidden, 1) if config.output_mode == "hybrid" and any(t in RUL_SCALES for t in config.tasks) else None
        if config.output_mode == "numeric_expectation" and any(t in CMAPSS_TASKS for t in config.tasks):
            if (numeric_token_ids is None or len(numeric_token_ids) != len(NUMERIC_RUL_VALUES)
                    or any(not isinstance(i, int) or not 0 <= i < backbone.config.vocab_size for i in numeric_token_ids)
                    or len(set(numeric_token_ids)) != len(NUMERIC_RUL_VALUES)):
                raise ValueError("numeric_expectation requires 26 distinct numeric_token_ids in the T5 vocabulary")
            self.register_buffer("numeric_token_ids", torch.tensor(numeric_token_ids, dtype=torch.long), persistent=False)
            self.register_buffer("numeric_values", torch.tensor(NUMERIC_RUL_VALUES, dtype=torch.float32), persistent=False)
        # Head initialization is independent of adaptation method/parameter count.
        rng = torch.Generator().manual_seed(config.seed + 10000)
        nn.init.xavier_uniform_(self.ts_projection.weight, generator=rng)
        nn.init.zeros_(self.ts_projection.bias)
        if self.regression_head is not None:
            nn.init.normal_(self.regression_head.weight, std=1e-3, generator=rng)
            nn.init.zeros_(self.regression_head.bias)
        self.execution = Execution(config.compute, config.cross_kv_dropout)
        self.backbone, self.adapter_report = install_adapters(backbone, config, self.execution)
        self.regime_encoder = (
            RegimeContextEncoder(input_dim, config.routing_context_dim,
                                 use_fft=config.routing_use_fft,
                                 dropout=config.adapter_dropout, seed=config.seed)
            if config.layer_routing == "dynamic_core_bank" else None
        )
        self.backbone.config.use_cache = False

    @property
    def base(self):
        return self.backbone.get_base_model() if self.settings.method in LORA_RANKS else self.backbone

    def embeddings(self, batch):
        ts = self.ts_projection(batch["series"])
        if self.settings.prompt_length == 0:
            # Match the prompted torch.cat dtype (BF16 projection + FP32 embeddings)
            # without looking up any tokens or changing the projected values.
            dtype = torch.promote_types(ts.dtype, self.base.shared.weight.dtype)
            return ts.to(dtype=dtype), ts.new_ones(ts.shape[:2], dtype=torch.long)
        text = self.base.shared(batch["input_ids"])
        embeddings = torch.cat([ts, text], dim=1)
        mask = torch.cat([batch["attention_mask"].new_ones(ts.shape[:2]), batch["attention_mask"]], dim=1)
        return embeddings, mask

    def _regime_context(self, batch):
        if self.regime_encoder is None:
            return None
        return self.regime_encoder(batch["series"])

    def _numeric_rul(self, embeddings, mask, targets):
        query = torch.full((embeddings.shape[0], 1), self.base.config.decoder_start_token_id,
                           dtype=torch.long, device=embeddings.device)
        output = self.backbone(inputs_embeds=embeddings, attention_mask=mask,
                               decoder_input_ids=query, use_cache=False, return_dict=True)
        logits = output.logits[:, 0].index_select(-1, self.numeric_token_ids)
        return numeric_rul_output(logits, targets, self.numeric_values)

    def forward(self, batch):
        context = self._regime_context(batch)
        with self.execution.scope(batch["task"], context=context):
            embeddings, mask = self.embeddings(batch)
            if self.settings.output_mode == "numeric_expectation" and batch["task"] in CMAPSS_TASKS:
                result = self._numeric_rul(embeddings, mask, batch["targets"])
            elif self.regression_head is not None and batch["task"] in RUL_SCALES:
                encoder = self.base.encoder(inputs_embeds=embeddings, attention_mask=mask, return_dict=True)
                query = torch.full((embeddings.shape[0], 1), self.base.config.decoder_start_token_id,
                                   dtype=torch.long, device=embeddings.device)
                decoder = self.base.decoder(input_ids=query, attention_mask=torch.ones_like(query),
                                            encoder_hidden_states=encoder.last_hidden_state, encoder_attention_mask=mask,
                                            use_cache=False, return_dict=True)
                normalized = torch.sigmoid(self.regression_head(decoder.last_hidden_state[:, 0])).squeeze(-1)
                scale = RUL_SCALES[batch["task"]]
                loss = F.mse_loss(normalized, batch["targets"] / scale) * self.settings.regression_weight
                result = {"loss": loss, "predictions": normalized * scale}
            else:
                output = self.backbone(inputs_embeds=embeddings, attention_mask=mask,
                                       decoder_input_ids=batch["decoder_input_ids"], labels=batch["labels"],
                                       use_cache=False, return_dict=True)
                result = {"loss": output.loss, "logits": output.logits}
            aux = self.execution.aux_loss()
            if self.training and aux is not None and self.settings.routing_balance_weight > 0:
                result["loss"] = result["loss"] + aux * self.settings.routing_balance_weight
            return result

    @torch.no_grad()
    def generate(self, batch):
        context = self._regime_context(batch)
        with self.execution.scope(batch["task"], context=context, record_stats=False):
            embeddings, mask = self.embeddings(batch)
            return self.backbone.generate(inputs_embeds=embeddings, attention_mask=mask,
                                          max_length=10, num_beams=1, do_sample=False, use_cache=True)


class SharedLSTM(TrainableModel):
    """Batch 010 baseline sharing an LSTM encoder across the three datasets."""

    def __init__(self, config, input_dim):
        super().__init__()
        self.settings = config.validate()
        # At input width 28 the 454,240 trainable parameters closely match TR4 (452,928).
        self.encoder = nn.LSTM(input_dim, 188, num_layers=2, batch_first=True,
                               dropout=config.adapter_dropout)
        outputs = {"cwru-v2": 4, "cmapss-v2": len(NUMERIC_RUL_VALUES), "psm-old": 2}
        self.heads = nn.ModuleDict({task: nn.Linear(self.encoder.hidden_size, width)
                                    for task, width in outputs.items()})
        self.register_buffer("numeric_values", torch.tensor(NUMERIC_RUL_VALUES, dtype=torch.float32),
                             persistent=False)
        self.adapter_report = {
            "site_count": 0, "architecture": "shared_lstm", "pretrained": False,
            "input_size": input_dim, "hidden_size": self.encoder.hidden_size,
            "num_layers": self.encoder.num_layers, "bidirectional": self.encoder.bidirectional,
            "dropout": self.encoder.dropout, "pooling": "last_hidden", "linear_heads": outputs,
            "classification": "cross_entropy_argmax", "rul": "cross_entropy_expectation",
            "numeric_rul_values": list(NUMERIC_RUL_VALUES),
        }

    def forward(self, batch):
        task, targets = batch["task"], batch["targets"]
        _, (hidden, _) = self.encoder(batch["series"])
        logits = self.heads[task](hidden[-1])
        if task == "cmapss-v2":
            return numeric_rul_output(logits, targets, self.numeric_values)
        return {"loss": F.cross_entropy(logits, targets.long()), "predictions": logits.argmax(dim=-1)}


def load_model(config, input_dim):
    if config.method in SMALL_METHODS:
        from .small_models import SmallJointModel
        return SmallJointModel(config, input_dim), None
    if config.method == "small_xgboost":
        raise ValueError("Load the retained XGBoost booster instead of a PyTorch checkpoint")
    if config.method == "lstm":
        return SharedLSTM(config, input_dim), None
    dependency_info()
    backbone = T5ForConditionalGeneration.from_pretrained(config.model_path, local_files_only=True,
                                                         torch_dtype=torch.float32)
    tokenizer = T5Tokenizer.from_pretrained(config.model_path, local_files_only=True, legacy=True)
    ids = None
    if config.output_mode == "numeric_expectation" and any(t in CMAPSS_TASKS for t in config.tasks):
        ids = numeric_rul_token_ids(tokenizer)
    return TimeSeriesModel(backbone, config, input_dim, numeric_token_ids=ids), tokenizer
