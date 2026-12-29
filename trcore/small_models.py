"""Batch 016 baselines trained from scratch on 30 x 28 time series."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import SMALL_TASKS
from .model import NUMERIC_RUL_VALUES, TrainableModel, numeric_rul_output


HEADS = {"cwru-v4": 10, "cmapss-full": len(NUMERIC_RUL_VALUES), "tep-v4": 21}
STATISTICS = ("mean", "population_std", "min", "max", "rms", "mean_absolute_first_difference")


def stat_features(x):
    """Six statistics per channel, calculated independently within each window."""
    x = x.float()
    # vector_norm gives zero gradient at zero, including constant zero-padded channels.
    rms = torch.linalg.vector_norm(x, dim=1) / (x.shape[1] ** 0.5)
    return torch.cat((x.mean(1), x.std(1, correction=0), x.amin(1), x.amax(1),
                      rms, x.diff(dim=1).abs().mean(1)), dim=1)


class _LSTM(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.rnn = nn.LSTM(28, 64, num_layers=3, dropout=dropout, batch_first=True)

    def forward(self, x):
        _, (hidden, _) = self.rnn(x)
        return hidden[-1]


class _TimeTransformer(nn.Module):
    """Use either 30 time steps and mean pooling, or ten convolutional patches and CLS."""

    def __init__(self, patches, dropout):
        super().__init__()
        self.patches = patches
        if patches:
            self.embed = nn.Sequential(
                nn.Conv1d(28, 64, 3, padding=1, bias=False), nn.BatchNorm1d(64), nn.GELU(),
                nn.Conv1d(64, 128, kernel_size=3, stride=3))
            self.cls = nn.Parameter(torch.empty(1, 1, 128))
            nn.init.normal_(self.cls, std=0.02)
            self.readout = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU())
        else:
            self.embed = nn.Linear(28, 128)
        self.position = nn.Parameter(torch.empty(1, 11 if patches else 30, 128))
        nn.init.normal_(self.position, std=0.02)
        # Initialize each layer independently.
        self.layers = nn.Sequential(*(
            nn.TransformerEncoderLayer(d_model=128, nhead=8, dim_feedforward=256,
                                       dropout=dropout, activation="gelu", batch_first=True)
            for _ in range(4 if patches else 3)))

    def forward(self, x):
        if self.patches:
            x = self.embed(x.transpose(1, 2)).transpose(1, 2)
            x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), dim=1)
        else:
            x = self.embed(x)
        x = self.layers(x + self.position)
        return self.readout(x[:, 0]) if self.patches else x.mean(1)


def _backbone(method, dropout):
    """Return the shared encoder, output width and architecture metadata."""
    if method == "small_1dcnn":
        layers = []
        for channels, kernel in ((28, 5), (64, 3), (64, 3)):
            layers.extend((nn.Conv1d(channels, 64, kernel, padding=kernel // 2, bias=False),
                           nn.BatchNorm1d(64), nn.GELU()))
        layers.extend((nn.AdaptiveAvgPool1d(1), nn.Flatten()))
        return nn.Sequential(*layers), 64, dict(channels=[64] * 3, kernels=[5, 3, 3],
                                               pooling="global_mean", activation="gelu", batch_norm=True)
    if method == "small_cnn":
        # Two unpadded convolutions reduce the temporal dimension from 30 to 26.
        model = nn.Sequential(nn.Conv1d(28, 32, 3), nn.ReLU(), nn.Conv1d(32, 64, 3), nn.ReLU(),
                              nn.Flatten(), nn.Linear(26 * 64, 128), nn.ReLU())
        return model, 128, dict(channels=[32, 64], kernels=[3, 3], padding=0,
                                activation="relu", readout="flatten_linear")
    if method == "small_lstm":
        return _LSTM(dropout), 64, dict(hidden_size=64, num_layers=3, bidirectional=False,
                                        pooling="last_hidden", dropout=dropout)
    if method in ("small_transformer", "small_ipo_vit"):
        patches = method == "small_ipo_vit"
        details = dict(hidden_size=128, nhead=8, dim_feedforward=256, num_layers=4 if patches else 3,
                       position="learned", activation="gelu", dropout=dropout,
                       pooling="cls_layernorm_linear_gelu" if patches else "mean")
        if patches:
            details.update(patches=10, patch_length=3, conv_channels=[64, 128], conv_kernels=[3, 3])
        return _TimeTransformer(patches, dropout), 256 if patches else 128, details
    if method == "small_mlp":
        model = nn.Sequential(nn.Flatten(), nn.Linear(840, 128), nn.ReLU(),
                              nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        return model, 32, dict(widths=[840, 128, 64, 32], activation="relu")
    if method == "small_stat_mlp":
        model = nn.Sequential(nn.Linear(168, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout),
                              nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(dropout))
        return model, 64, dict(widths=[168, 128, 64], statistics=STATISTICS, activation="gelu",
                               batch_norm=True, dropout=dropout)
    raise ValueError(f"Unsupported small architecture: {method}")


class SmallJointModel(TrainableModel):
    """Condition a shared encoder and 26-way head on one channel bias per task."""

    def __init__(self, config, input_dim):
        super().__init__()
        self.settings = config.validate()
        if input_dim != 28 or set(config.tasks) != set(HEADS):
            raise ValueError("SmallJointModel requires the three Batch 016 tasks with 28 input channels")
        self.encoder, width, details = _backbone(config.method, config.adapter_dropout)
        self.task_bias = nn.Parameter(torch.empty(len(SMALL_TASKS), input_dim))
        nn.init.normal_(self.task_bias, std=0.02)
        self.head = nn.Linear(width, max(HEADS.values()))
        self.register_buffer("numeric_values", torch.tensor(NUMERIC_RUL_VALUES, dtype=torch.float32),
                             persistent=False)
        self.adapter_report = {
            "site_count": 0, "architecture": config.method, "pretrained": False,
            "input_size": input_dim, "time_steps": 30, "text_prompt": False,
            "encoder": details, "feature_size": width, "task_order": list(SMALL_TASKS),
            "task_bias_shape": list(self.task_bias.shape), "task_bias_std": 0.02,
            "task_bias_application": "add_to_every_time_step_before_feature_extraction",
            "shared_head_width": self.head.out_features, "task_widths": HEADS,
            "logit_selection": "prefix_before_loss_and_prediction",
            "encoder_parameters": sum(p.numel() for p in self.encoder.parameters()),
            "task_bias_parameters": self.task_bias.numel(),
            "head_parameters": sum(p.numel() for p in self.head.parameters()),
            "classification": "cross_entropy_argmax", "rul": "cross_entropy_expectation",
            "numeric_rul_values": list(NUMERIC_RUL_VALUES),
        }

    def trainable_state(self):
        # All weights are trainable. Keep BN running moments and counters for exact evaluation.
        return {key: value.cpu().clone() for key, value in self.state_dict().items()}

    def load_trainable_state(self, state):
        self.load_state_dict(state, strict=True)

    def forward(self, batch):
        x, task, targets = batch["series"], batch["task"], batch["targets"]
        if x.ndim != 3 or x.shape[1:] != (30, 28):
            raise ValueError(f"Expected a batch of 30 x 28 windows, got {tuple(x.shape)}")
        x = x + self.task_bias[SMALL_TASKS.index(task)]
        if self.settings.method in ("small_1dcnn", "small_cnn"):
            x = x.transpose(1, 2)
        elif self.settings.method == "small_stat_mlp":
            x = stat_features(x)
        logits = self.head(self.encoder(x))[:, :HEADS[task]]
        if task == "cmapss-full":
            return numeric_rul_output(logits, targets, self.numeric_values)
        return {"loss": F.cross_entropy(logits, targets.long()), "predictions": logits.argmax(dim=-1)}
