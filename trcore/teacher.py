"""Optional EMA targets; validation and checkpoints always belong to the student."""

import copy

import torch
from torch.nn import functional as F

from .data import RUL_SCALES


class MeanTeacher:
    def __init__(self, student_model, config, pad_token_id):
        self.settings = copy.copy(config)
        self.names = tuple(name for name, p in student_model.named_parameters() if p.requires_grad)
        if not self.names:
            raise ValueError("Mean Teacher requires trainable student parameters")
        # Copy the module graph and its Execution/TRAdapter references together.
        # Only frozen Parameters retain their identity and backing storage.
        memo = {id(p): p for p in student_model.parameters() if not p.requires_grad}
        self.model = copy.deepcopy(student_model, memo).eval()
        self.model.requires_grad_(False)
        parameters = dict(self.model.named_parameters())
        self.parameters = {name: parameters[name] for name in self.names}
        self.pad_token_id = pad_token_id
        self.num_updates = 0
        self.last_decay = 0.0

    def student_batch(self, batch):
        result = dict(batch)
        series = batch["series"]
        if self.settings.teacher_noise_std:
            scale = series.float().std(dim=-2, keepdim=True, unbiased=False).to(series.dtype)
            result["series"] = series + torch.randn_like(series) * scale * self.settings.teacher_noise_std
        return result

    def consistency_loss(self, student_out, teacher_out, batch):
        if "predictions" in student_out:
            scale = RUL_SCALES[batch["task"]]
            return F.mse_loss(student_out["predictions"].float() / scale,
                              teacher_out["predictions"].detach().float() / scale)
        logits = student_out["logits"].float()
        targets = teacher_out["logits"].detach().float()
        losses = F.kl_div(logits.log_softmax(-1), targets.softmax(-1), reduction="none").sum(-1)
        mask = batch["labels"].ne(-100) & batch["labels"].ne(self.pad_token_id)
        return (losses * mask).sum() / mask.sum().clamp_min(1)

    def weight(self, step):
        ramp = self.settings.teacher_rampup_steps
        return self.settings.teacher_weight * (min(1.0, (step + 1) / ramp) if ramp else 1.0)

    @torch.no_grad()
    def predict(self, batch):
        self.model.eval()
        return self.model(batch)

    def step_loss(self, student_model, batch, step):
        # Finish the teacher forward before allocating the student's autograd graph.
        teacher_out = self.predict(batch)
        student_out = student_model(self.student_batch(batch))
        supervised = student_out["loss"]
        consistency = self.consistency_loss(student_out, teacher_out, batch)
        weight = self.weight(step)
        return supervised + weight * consistency, supervised, consistency, weight

    @torch.no_grad()
    def update(self, student_model):
        decay = min(self.settings.teacher_decay, self.num_updates / (self.num_updates + 1))
        current = dict(student_model.named_parameters())
        for name, average in self.parameters.items():
            average.mul_(decay).add_(current[name].detach(), alpha=1 - decay)
        buffers = dict(student_model.named_buffers())
        for name, buffer in self.model.named_buffers():
            buffer.copy_(buffers[name])
        self.num_updates += 1
        self.last_decay = decay

    def summary(self):
        fields = ("teacher", "teacher_decay", "teacher_weight", "teacher_rampup_steps", "teacher_noise_std")
        return {**{name: getattr(self.settings, name) for name in fields},
                "evaluation_model": "student", "checkpoint_model": "student",
                "ema_parameter_count": sum(p.numel() for p in self.parameters.values()),
                "ema_updates": self.num_updates, "last_decay": self.last_decay,
                "ema_decay_rule": "min(teacher_decay, updates / (updates + 1))",
                "shared_frozen_backbone": True,
                "classification_consistency": "KL(teacher || student); -100 and pad tokens excluded",
                "regression_consistency": "MSE of predictions / RUL_SCALES[task]",
                "augmentation": "student-only Gaussian jitter scaled by per-window/channel std"}
