"""Numeric time-series embeddings + T5, with text or hybrid output."""

import importlib.metadata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer

from .adapters import Execution, install_adapters
from .config import LORA_RANKS
from .data import RUL_SCALES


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


class TimeSeriesModel(nn.Module):
    def __init__(self, backbone, config, input_dim):
        super().__init__()
        self.settings = config.validate()
        hidden = backbone.config.d_model
        self.ts_projection = nn.Linear(input_dim, hidden)
        self.regression_head = nn.Linear(hidden, 1) if config.output_mode == "hybrid" and any(t in RUL_SCALES for t in config.tasks) else None
        # Head initialization is independent of adaptation method/parameter count.
        rng = torch.Generator().manual_seed(config.seed + 10000)
        nn.init.xavier_uniform_(self.ts_projection.weight, generator=rng)
        nn.init.zeros_(self.ts_projection.bias)
        if self.regression_head is not None:
            nn.init.normal_(self.regression_head.weight, std=1e-3, generator=rng)
            nn.init.zeros_(self.regression_head.bias)
        self.execution = Execution(config.compute, config.cross_kv_dropout)
        self.backbone, self.adapter_report = install_adapters(backbone, config, self.execution)
        self.backbone.config.use_cache = False

    @property
    def base(self):
        return self.backbone.get_base_model() if self.settings.method in LORA_RANKS else self.backbone

    def embeddings(self, batch):
        ts = self.ts_projection(batch["series"])
        text = self.base.shared(batch["input_ids"])
        embeddings = torch.cat([ts, text], dim=1)
        mask = torch.cat([batch["attention_mask"].new_ones(ts.shape[:2]), batch["attention_mask"]], dim=1)
        return embeddings, mask

    def forward(self, batch):
        with self.execution.scope(batch["task"]):
            embeddings, mask = self.embeddings(batch)
            if self.regression_head is not None and batch["task"] in RUL_SCALES:
                encoder = self.base.encoder(inputs_embeds=embeddings, attention_mask=mask, return_dict=True)
                query = torch.full((embeddings.shape[0], 1), self.base.config.decoder_start_token_id,
                                   dtype=torch.long, device=embeddings.device)
                decoder = self.base.decoder(input_ids=query, attention_mask=torch.ones_like(query),
                                            encoder_hidden_states=encoder.last_hidden_state, encoder_attention_mask=mask,
                                            use_cache=False, return_dict=True)
                normalized = torch.sigmoid(self.regression_head(decoder.last_hidden_state[:, 0])).squeeze(-1)
                scale = RUL_SCALES[batch["task"]]
                loss = F.mse_loss(normalized, batch["targets"] / scale) * self.settings.regression_weight
                return {"loss": loss, "predictions": normalized * scale}
            output = self.backbone(inputs_embeds=embeddings, attention_mask=mask,
                                   decoder_input_ids=batch["decoder_input_ids"], labels=batch["labels"],
                                   use_cache=False, return_dict=True)
            return {"loss": output.loss, "logits": output.logits}

    @torch.no_grad()
    def generate(self, batch):
        with self.execution.scope(batch["task"]):
            embeddings, mask = self.embeddings(batch)
            return self.backbone.generate(inputs_embeds=embeddings, attention_mask=mask,
                                          max_length=10, num_beams=1, do_sample=False, use_cache=True)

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


def load_model(config, input_dim):
    dependency_info()
    backbone = T5ForConditionalGeneration.from_pretrained(config.model_path, local_files_only=True,
                                                         torch_dtype=torch.float32)
    tokenizer = T5Tokenizer.from_pretrained(config.model_path, local_files_only=True, legacy=True)
    return TimeSeriesModel(backbone, config, input_dim), tokenizer
