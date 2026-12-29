"""Training-only private-core compensation for the three tasks in batch 016."""

import torch

from .layer_routing import SharedPrivateLayerRouter


_CWRU = "cwru-v4"
_TASKS = (_CWRU, "cmapss-full", "tep-v4")
_REFERENCES = tuple(f"{_CWRU}/{hp}HP" for hp in range(3)) + _TASKS[1:]


class _LoadSolver:
    """Solve min_c .5 ||c||² + penalty ||relu(b + Hc)||² for three loads.

    The dual is min_{z >= 0} .5 z'Az - b'z, A = HH' + I / (2 penalty).
    Each of the eight active sets supplies a candidate. Factorization is
    needed only when the references change. The primal answer is -H'z.
    """

    def __init__(self, h, penalty):
        self.h = h
        eye = torch.eye(3, device=h.device, dtype=h.dtype)
        self.a = h @ h.T + eye / (2 * penalty)
        mask = ((torch.arange(8, device=h.device)[:, None]
                 >> torch.arange(3, device=h.device)) & 1).to(h.dtype)
        keep = mask[:, :, None] * mask[:, None, :]
        # Identity on excluded coordinates makes every system SPD.
        systems = self.a * keep + eye * (1 - keep)
        self.maps = (torch.linalg.inv_ex(systems).inverse * keep).contiguous()

    def __call__(self, b):
        z = (self.maps.view(-1, 3) @ b).view(8, 3).clamp_min_(0)
        # Pick the candidate satisfying the projected KKT condition. Keep
        # the selected index on device, including for nearly tied sets.
        residual = z - (z - z @ self.a + b).relu()
        best = residual.abs().amax(dim=1).argmin().view(1)
        return -(z.index_select(0, best)[0] @ self.h)


class DPCC:
    """Keep detached training gradients and correct only existing delta_layers.

    Call observe on independent reference graphs. Bracket the actual AdamW
    update with before_step and after_step; the reference gradients never go
    into .grad, optimizer moments, model parameters or inference checkpoints.
    """

    beta = 0.9
    penalty = 1.0
    norm_cap_ratio = 0.10
    eps = 1e-8

    def __init__(self, model, tasks):
        routers = [m for m in model.modules() if isinstance(m, SharedPrivateLayerRouter)]
        if (tuple(tasks) != _TASKS or not routers
                or any(set(m.delta_layers) != set(_TASKS) for m in routers)):
            raise ValueError("DPCC requires the 016 tasks and shared-private layer cores")
        cores = {t: [m.delta_layers[t] for m in routers] for t in _TASKS}
        private = {t: cores[t] + [m.gate_logits[t] for m in routers] for t in _TASKS}
        private_ids = {id(p) for parts in private.values() for p in parts}
        shared = [p for p in model.parameters() if p.requires_grad and id(p) not in private_ids]
        if not shared:
            raise ValueError("DPCC requires trainable shared parameters")
        self._params = {t: shared + private[t] for t in _TASKS}
        self._device = shared[0].device
        if any(p.device != self._device or p.dtype != torch.float32 or not p.requires_grad
               for parts in self._params.values() for p in parts):
            raise ValueError("DPCC requires FP32 parameters on one device")

        self._n = sum(p.numel() for p in shared)
        self._k = sum(p.numel() for p in cores[_CWRU])
        # Only a CWRU step needs its own private and gate increments. Other
        # tasks are protected from shared changes on non-self steps only.
        self._tracked = [p.detach().view(-1) for p in self._params[_CWRU]]
        self._before = shared[0].new_empty(sum(p.numel() for p in self._tracked))
        self._delta = torch.empty_like(self._before)
        self._bank = self._before.new_zeros((5, self._before.numel()))
        self._counts = [0] * 5
        self._pending = self._dirty = False
        self._steps = self._active_steps = 0
        self._stats = torch.zeros((3, 3), device=self._device, dtype=torch.long)
        self._first = self._stats.new_zeros(())

        self._cores = [p for t in _TASKS for p in cores[t]]
        self._correction = shared[0].new_empty((3, self._k))
        chunks = self._correction.view(-1).split([p.numel() for p in self._cores])
        self._views = [chunk.view_as(p) for chunk, p in zip(chunks, self._cores)]

    @torch.no_grad()
    def observe(self, task, loss, load_hp=None):
        if self._pending:
            raise RuntimeError("Collect DPCC references before before_step")
        if task == _CWRU:
            if type(load_hp) is not int or load_hp not in (0, 1, 2):
                raise ValueError("A CWRU reference requires a training load in 0/1/2 HP")
            row = load_hp
        elif task in _TASKS[1:] and load_hp is None:
            row = _REFERENCES.index(task)
        else:
            raise ValueError("Unexpected DPCC task or load")
        grads = torch.autograd.grad(loss, self._params[task])
        g = torch.cat([p.reshape(-1) for p in grads])
        length = torch.linalg.vector_norm(g)
        if not torch.isfinite(length):
            raise FloatingPointError(f"Nonfinite DPCC reference for {_REFERENCES[row]}")
        g.div_(length.clamp_min(self.eps))
        self._bank[row].lerp_(g, 1 - self.beta if self._counts[row] else 1.0)
        self._counts[row] += 1
        self._dirty = True

    def _refresh(self):
        h = self._bank[:, self._n:self._n + self._k]
        self._scale = (h.norm(dim=1) + self.eps).reciprocal()
        h = h * self._scale[:, None]
        self._loads = _LoadSolver(h[:3], self.penalty)
        # The other two tasks each have a single scalar dual variable.
        self._single = -h[3:] / (h[3:].square().sum(dim=1, keepdim=True) + 0.5 / self.penalty)
        self._dirty = False

    @torch.no_grad()
    def before_step(self):
        if self._pending:
            raise RuntimeError("Missing DPCC after_step")
        self._pending = True
        if all(self._counts):
            torch.cat(self._tracked, out=self._before)

    @torch.no_grad()
    def after_step(self, task):
        if not self._pending or task not in _TASKS:
            raise RuntimeError("Expected a paired DPCC step on a configured task")
        self._pending = False
        self._steps += 1
        if not all(self._counts):
            return
        self._active_steps += 1
        with torch.autocast(self._device.type, enabled=False):
            if self._dirty:
                self._refresh()
            torch.cat(self._tracked, out=self._delta)
            self._delta.sub_(self._before)
            shared = self._delta[:self._n]
            drift = self._bank[:, :self._n] @ shared
            if task == _CWRU:
                drift[:3].addmv_(self._bank[:3, self._n:], self._delta[self._n:])
            else:
                drift[_REFERENCES.index(task)] = 0
            drift.mul_(self._scale)
            self._correction[0].copy_(self._loads(drift[:3]))
            torch.mul(self._single, drift[3:, None].relu(), out=self._correction[1:])
            lengths = self._correction.norm(dim=1)
            cap = self.norm_cap_ratio * shared.norm()
            self._correction.mul_((cap / lengths.clamp_min(1e-30)).clamp_max_(1)[:, None])
            torch._foreach_add_(self._cores, self._views)

            harmful = torch.cat((drift[:3].amax().view(1), drift[3:])) > 0
            applied = (lengths > 0) & (cap > 0)
            self._stats.add_(torch.stack((harmful, applied, lengths > cap)))
            self._first.copy_(torch.where((self._first == 0) & applied.any(), self._steps, self._first))

    def diagnostics(self):
        harmful, applied, clipped = self._stats.tolist()
        return dict(steps=self._steps, active_steps=self._active_steps,
                    first_correction_step=self._first.item() or None,
                    reference_counts=dict(zip(_REFERENCES, self._counts)),
                    harmful=dict(zip(_TASKS, harmful)), corrections=dict(zip(_TASKS, applied)),
                    clipped=dict(zip(_TASKS, clipped)), beta=self.beta, penalty=self.penalty,
                    norm_cap_ratio=self.norm_cap_ratio, epsilon=self.eps)
