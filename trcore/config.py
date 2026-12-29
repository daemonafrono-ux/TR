"""One explicit configuration, shared by every adaptation method."""

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .layer_routing import ROUTING_MODES

ROOT = Path(__file__).resolve().parents[1]
MATRIX_SHARING = ("separate", "ffn_cross", "self_attn_cross", "attn_cross")
LORA_RANKS = {"lora16": 16, "lora8": 8, "lora4": 4, "lora1": 1}
SMALL_METHODS = ("small_1dcnn", "small_cnn", "small_lstm", "small_transformer",
                 "small_ipo_vit", "small_mlp", "small_stat_mlp")
SMALL_TASKS = ("cwru-v4", "cmapss-full", "tep-v4")
SERIES_ONLY = ("lstm", *SMALL_METHODS, "small_xgboost")
METHODS = (*LORA_RANKS, "matrix_tr", "block_tr", "sublayer_tr", *SERIES_ONLY)
LSTM_TASKS = ("cwru-v2", "cmapss-v2", "psm-old")
COMPUTE_MODES = ("dense", "uv", "grouped_uv", "icr_uv", "direct")
FFN_CLOSURE_CODES = ("none", "stack_sign")
TRAIN_PRECISIONS = ("fp32", "bf16")
SELECTION_MODES = ("equal_relative", "worst_plus_mean")
OUTPUT_MODES = ("text", "hybrid", "integer_text", "numeric_expectation")
V4_TASKS = ("cwru-v4", "cmapss-v4", "tep-v4")
CMAPSS_TASKS = ("cmapss", "cmapss-full", "cmapss-v2", "cmapss-v4")
PSM_TASKS = ("psm", "psm-old", "psm-v2", "psm-grouped")
TASKS = ("cwru", "cmapss", "psm", "xjtu-sy", "cwru-12k-4", "cmapss-full", "psm-old",
         "cwru-v2", "cmapss-v2", "psm-v2", "psm-grouped", "tep", *V4_TASKS)


@dataclass
class Config:
    protocol: str = "tr-clean-v1"
    method: str = "matrix_tr"
    sharing: str = "ffn_cross"
    block_sharing: str = "separate"
    compute: str = "uv"
    tr_rank: int = 4
    tr_scale: float = 1.0
    task_layer_cores: bool = False
    layer_routing: str = "none"
    sparse_top_k: int = 8
    routing_bank_size: int = 0
    routing_temperature: float = 1.0
    routing_context_dim: int = 16
    routing_balance_weight: float = 0.001
    routing_use_fft: bool = True
    lora_rank: int | None = None
    lora_alpha: int | None = None
    adapter_dropout: float = 0.1
    cross_kv_dropout: str = "shared"
    tasks: tuple = ("cwru", "cmapss", "psm")
    output_mode: str = "hybrid"
    regression_weight: float = 1.0
    model_path: str = str(ROOT / "models/t5-base")
    data_root: str = str(ROOT / "data")
    save_root: str = str(ROOT / "save")
    split_manifest: str | None = None
    initialization: str | None = None
    validation_ratio: float = 0.2
    seed: int = 7
    split_seed: int | None = None
    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    sampling: str = "softmax_size"
    prompt_length: int = 128
    target_length: int = 6
    early_stopping: bool = True
    patience: int = 10
    min_epochs: int = 20
    min_delta: float = 0.001
    selection_mode: str = "equal_relative"
    selection_rul_reference: float = 0.0
    balance_weight: float = 0.1
    keep_checkpoints: int = 3
    profile_flops: bool = False
    teacher: bool = False
    teacher_decay: float = 0.999
    teacher_weight: float = 0.1
    teacher_rampup_steps: int = 500
    teacher_noise_std: float = 0.01
    device: str = "cuda"
    gpu: str | None = None
    name: str | None = None
    interim_test_epoch: int = 0
    ffn_closure_code: str = "none"
    train_precision: str = "fp32"
    dpcc: bool = False

    def validate(self):
        if self.protocol != "tr-clean-v1":
            raise ValueError(f"Unsupported protocol: {self.protocol}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.task_layer_cores and self.method != "matrix_tr":
            raise ValueError("--task-layer-cores currently requires matrix_tr")
        if self.layer_routing not in ROUTING_MODES:
            raise ValueError(f"layer_routing must be one of {ROUTING_MODES}")
        if self.ffn_closure_code not in FFN_CLOSURE_CODES:
            raise ValueError(f"ffn_closure_code must be one of {FFN_CLOSURE_CODES}")
        if self.ffn_closure_code == "stack_sign" and (
                self.method != "matrix_tr" or self.sharing != "ffn_cross" or self.tr_rank != 4
                or self.layer_routing != "shared_private" or self.compute != "grouped_uv"):
            raise ValueError("stack_sign requires matrix_tr with ffn_cross, shared_private, grouped_uv and rank 4")
        if type(self.dpcc) is not bool:
            raise ValueError("dpcc must be a boolean")
        if self.dpcc and (
                self.method != "matrix_tr" or self.sharing != "ffn_cross" or self.tr_rank != 4
                or self.layer_routing != "shared_private" or self.compute != "grouped_uv"
                or self.ffn_closure_code != "none" or self.teacher or self.output_mode != "numeric_expectation"
                or tuple(self.tasks) != ("cwru-v4", "cmapss-full", "tep-v4")):
            raise ValueError("--dpcc requires uncoded SP-TR4 with ffn_cross, grouped_uv, numeric_expectation "
                             "and the 016 tasks (cwru-v4, cmapss-full, tep-v4) without a teacher")
        if self.layer_routing == "sparse_routing" and self.compute != "grouped_uv":
            raise ValueError("sparse_routing requires --compute grouped_uv")
        if type(self.sparse_top_k) is not int or self.sparse_top_k < 1:
            raise ValueError("sparse_top_k must be a positive integer")
        if self.sparse_top_k != 8 and self.layer_routing != "sparse_routing":
            raise ValueError("--sparse-top-k requires --layer-routing sparse_routing")
        if self.layer_routing != "none" and (self.method != "matrix_tr" or self.task_layer_cores):
            raise ValueError("--layer-routing requires matrix_tr and is mutually exclusive with --task-layer-cores")
        if type(self.routing_bank_size) is not int or self.routing_bank_size < 0:
            raise ValueError("routing_bank_size must be an integer and nonnegative")
        if not math.isfinite(self.routing_temperature) or self.routing_temperature <= 0:
            raise ValueError("routing_temperature must be finite and positive")
        if type(self.routing_context_dim) is not int or self.routing_context_dim < 1:
            raise ValueError("routing_context_dim must be a positive integer")
        if not math.isfinite(self.routing_balance_weight) or self.routing_balance_weight < 0:
            raise ValueError("routing_balance_weight must be finite and nonnegative")
        if type(self.routing_use_fft) is not bool:
            raise ValueError("routing_use_fft must be a boolean")
        if self.sharing not in MATRIX_SHARING or self.block_sharing not in {"separate", "block_cross"}:
            raise ValueError("Invalid sharing mode")
        if self.compute not in COMPUTE_MODES:
            raise ValueError("Unknown compute mode")
        if self.method == "block_tr" and self.compute == "icr_uv":
            raise ValueError("ICR reuses identical cross-attention K/V inputs; block inputs differ. Use uv/grouped_uv/direct/dense for block_tr.")
        if self.method == "sublayer_tr" and (self.compute == "icr_uv" or self.block_sharing != "separate"):
            raise ValueError("sublayer_tr shares by stack and sublayer role; block_cross and K/V ICR do not apply")
        rank = LORA_RANKS.get(self.method, 16)
        if self.lora_rank is None:
            self.lora_rank = rank
        if self.method in LORA_RANKS and self.lora_rank != rank:
            raise ValueError(f"{self.method} has fixed rank {rank}")
        if self.lora_alpha is None:
            self.lora_alpha = 2 * rank
        if self.method == "matrix_tr" and self.compute == "icr_uv" and self.adapter_dropout > 0 and self.cross_kv_dropout != "shared":
            raise ValueError("ICR with dropout requires --cross-kv-dropout shared")
        if self.cross_kv_dropout not in {"shared", "independent"}:
            raise ValueError("Invalid cross-K/V dropout policy")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks) or set(self.tasks) - set(TASKS):
            raise ValueError(f"Tasks must be unique names from {TASKS}")
        if self.method == "lstm":
            if set(self.tasks) != set(LSTM_TASKS) or self.output_mode != "numeric_expectation":
                raise ValueError(f"lstm requires Batch 010 tasks {LSTM_TASKS} and numeric_expectation")
            if self.teacher:
                raise ValueError("lstm does not support Mean Teacher")
        if self.method in SMALL_METHODS or self.method == "small_xgboost":
            if tuple(self.tasks) != SMALL_TASKS or self.output_mode != "numeric_expectation":
                raise ValueError(f"Batch 016 small models require {SMALL_TASKS} and numeric_expectation")
            if self.prompt_length != 0 or self.teacher:
                raise ValueError("Small models require --prompt-length 0 and no teacher")
        if self.method == "small_xgboost" and (self.device != "cpu" or self.train_precision != "fp32"
                or self.gpu is not None or self.initialization or self.interim_test_epoch):
            raise ValueError("Joint XGBoost requires CPU, FP32 and a fresh run")
        if "psm-grouped" in self.tasks and len(set(self.tasks).intersection(PSM_TASKS)) > 1:
            raise ValueError("Mixing psm-grouped with another PSM version can expose held-out timestamps")
        for task in set(self.tasks).intersection(V4_TASKS):
            if any(other != task and other.split("-")[0] == task.split("-")[0] for other in self.tasks):
                raise ValueError(f"Mixing {task} with an earlier version risks split leakage")
        for name in ("teacher_decay", "teacher_weight", "teacher_noise_std"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.teacher_decay >= 1:
            raise ValueError("teacher_decay must be less than 1")
        if type(self.teacher_rampup_steps) is not int or self.teacher_rampup_steps < 0:
            raise ValueError("teacher_rampup_steps must be an integer and nonnegative")
        if self.output_mode not in OUTPUT_MODES:
            raise ValueError(f"output_mode must be one of {OUTPUT_MODES}")
        if self.output_mode == "numeric_expectation" and "xjtu-sy" in self.tasks:
            raise ValueError("numeric_expectation uses the C-MAPSS grid and does not support xjtu-sy")
        if self.sampling not in {"softmax_size", "proportional", "uniform", "exhaustive"}:
            raise ValueError("Unknown sampling policy")
        if self.device not in {"cuda", "cpu"}:
            raise ValueError("Only single-device eager CPU/CUDA is supported")
        if self.train_precision not in TRAIN_PRECISIONS:
            raise ValueError(f"train_precision must be one of {TRAIN_PRECISIONS}")
        if self.gpu is not None and ("," in self.gpu or not self.gpu):
            raise ValueError("Specify one GPU index or UUID, not a device list")
        if type(self.prompt_length) is not int or self.prompt_length < 0:
            raise ValueError("prompt_length must be a nonnegative integer")
        for name in ("tr_rank", "batch_size", "eval_batch_size", "epochs", "patience", "keep_checkpoints", "target_length"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if type(self.interim_test_epoch) is not int or not 0 <= self.interim_test_epoch < self.epochs:
            raise ValueError("interim_test_epoch must be 0 (disabled) or an epoch before the final epoch")
        for name in ("tr_scale", "learning_rate", "regression_weight", "max_grad_norm", "lora_alpha"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.selection_mode not in SELECTION_MODES:
            raise ValueError(f"selection_mode must be one of {SELECTION_MODES}")
        for name in ("weight_decay", "min_delta", "balance_weight", "selection_rul_reference"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.validation_ratio < 1 or not 0 <= self.adapter_dropout < 1 or not 0 <= self.warmup_ratio < 1:
            raise ValueError("Invalid ratio or dropout")
        if self.seed < 0 or (self.split_seed is not None and self.split_seed < 0) or self.min_epochs < 0:
            raise ValueError("Seeds and min_epochs must be nonnegative")
        if self.name is not None and (not self.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in self.name)):
            raise ValueError("name accepts only ASCII letters, digits, '_' and '-'")
        for name in ("model_path", "data_root", "save_root", "split_manifest", "initialization"):
            if getattr(self, name) is not None:
                setattr(self, name, str(Path(getattr(self, name)).expanduser().absolute()))
        return self

    def to_dict(self):
        result = asdict(self)
        if self.layer_routing != "sparse_routing":
            result.pop("sparse_top_k")
        if self.initialization is None:
            result.pop("initialization")
        if self.interim_test_epoch == 0:
            result.pop("interim_test_epoch")
        if self.ffn_closure_code == "none":
            result.pop("ffn_closure_code")
        if self.train_precision == "fp32":
            result.pop("train_precision")
        if not self.dpcc:
            result.pop("dpcc")
        return result


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description="Clean TR experiments; --dry-run never loads a model or trains.")
    defaults = Config()
    choices = {"method": METHODS, "sharing": MATRIX_SHARING, "layer_routing": ROUTING_MODES,
               "block_sharing": ("separate", "block_cross"), "compute": COMPUTE_MODES,
               "selection_mode": SELECTION_MODES, "ffn_closure_code": FFN_CLOSURE_CODES,
               "train_precision": TRAIN_PRECISIONS,
               "output_mode": OUTPUT_MODES, "cross_kv_dropout": ("shared", "independent"),
               "sampling": ("softmax_size", "proportional", "uniform", "exhaustive"), "device": ("cuda", "cpu")}
    for name, value in asdict(defaults).items():
        if name in {"protocol", "lora_rank"}:
            continue
        kwargs = {"default": value}
        if isinstance(value, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        elif name == "tasks":
            kwargs.update(nargs="+", choices=TASKS)
        else:
            kwargs["type"] = int if name in {"split_seed", "lora_alpha"} else type(value) if value is not None else str
        if name in choices:
            kwargs["choices"] = choices[name]
        if name == "prompt_length":
            kwargs["help"] = "Encoder prompt length in tokens. Set to 0 to encode only the time series."
        parser.add_argument("--" + name.replace("_", "-"), **kwargs)
    parser.add_argument("--dry-run", action="store_true")
    args = vars(parser.parse_args(argv))
    dry_run = args.pop("dry_run")
    config = Config(**args).validate()
    return config, dry_run
