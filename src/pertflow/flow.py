"""Conditional flow matching: the training loss, ODE integration, and EMA weights."""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch import nn


def autocast(device: torch.device, amp: str | None):
    if amp in (None, "none", "fp32") or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def cfm_loss(model: nn.Module, x0: torch.Tensor, x1: torch.Tensor, pert: torch.Tensor,
             target: torch.Tensor | None, sigma: float) -> torch.Tensor:
    """Regress the straight-line velocity x1 - x0 at a random point on the path from x0 to x1."""
    t = torch.rand(len(x0), device=x0.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1 + sigma * torch.randn_like(x0)
    v = model(xt, t, pert, target)
    return F.mse_loss(v.float(), x1 - x0)


@torch.no_grad()
def integrate(model: nn.Module, x0: torch.Tensor, pert: torch.Tensor, target: torch.Tensor | None,
              steps: int = 20, method: str = "midpoint", batch_size: int = 1024, amp: str | None = "bf16") -> torch.Tensor:
    """Carry control cells x0 along the learned flow from t=0 to t=1. Expression is clipped at zero."""
    out = []
    dt = 1.0 / steps
    for s in range(0, len(x0), batch_size):
        x = x0[s : s + batch_size].float().clone()
        p = pert[s : s + batch_size]
        tg = None if target is None else target[s : s + batch_size]
        with autocast(x.device, amp):
            for i in range(steps):
                t = torch.full((len(x),), i * dt, device=x.device)
                v = model(x, t, p, tg).float()
                if method == "midpoint":
                    v = model(x + 0.5 * dt * v, t + 0.5 * dt, p, tg).float()
                x = x + dt * v
        out.append(x.clamp_min(0))
    return torch.cat(out)


class EMA:
    """Exponential moving average of a model's floating-point parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        self._pairs = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """One fused update over all tensors, instead of a kernel launch per tensor."""
        if self._pairs is None:
            live = model.state_dict(keep_vars=True)
            keys = list(self.shadow)
            if all(live[k].dtype == torch.float32 for k in keys):
                self._pairs = ([self.shadow[k] for k in keys], [live[k].detach() for k in keys])
        if self._pairs is None:
            for k, v in model.state_dict().items():
                if k in self.shadow:
                    self.shadow[k].lerp_(v.float(), 1 - self.decay)
            return
        torch._foreach_lerp_(self._pairs[0], self._pairs[1], 1 - self.decay)

    @contextlib.contextmanager
    def applied_to(self, model: nn.Module):
        """Temporarily load the averaged weights into `model`."""
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**backup, **{k: v.to(backup[k].dtype) for k, v in self.shadow.items()}})
        try:
            yield model
        finally:
            model.load_state_dict(backup)

    def state_dict(self) -> dict:
        return self.shadow

    def load_state_dict(self, state: dict) -> None:
        self.shadow = {k: v.float().clone() for k, v in state.items()}
        self._pairs = None
