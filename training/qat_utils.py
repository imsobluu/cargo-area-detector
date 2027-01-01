"""Quantization-aware training (QAT) and EMA utilities for YOLOv8n detectors."""

from __future__ import annotations

import copy
import math
import torch
from torch import nn
import torch.nn.functional as F

class QATConv2d(nn.Module):
    """Drop-in fused Conv2d wrapper matching ORT QDQ QInt8 (per-channel symmetric W, per-tensor signed A)."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv
        self.register_buffer('act_min', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('act_max', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('initialized', torch.tensor(0, dtype=torch.int64))
        self.ema_momentum = 0.05

    def _fake_quant_act(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            cur_min = x.detach().min()
            cur_max = x.detach().max()
            if int(self.initialized.item()) == 0:
                self.act_min.copy_(cur_min)
                self.act_max.copy_(cur_max)
                self.initialized.fill_(1)
            else:
                self.act_min.mul_(1.0 - self.ema_momentum).add_(cur_min * self.ema_momentum)
                self.act_max.mul_(1.0 - self.ema_momentum).add_(cur_max * self.ema_momentum)

        # Signed 8-bit affine quantization [-128, 127] matching ORT QInt8 activation
        mn = torch.minimum(self.act_min, torch.zeros_like(self.act_min))
        mx = torch.maximum(self.act_max, torch.zeros_like(self.act_max))
        scale = ((mx - mn) / 255.0).clamp_min(1e-8)
        zp = torch.clamp(torch.round(-128.0 - mn / scale), -128.0, 127.0)
        q = torch.clamp(torch.round(x / scale + zp), -128.0, 127.0)
        x_q = (q - zp) * scale
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self._fake_quant_act(x)
        wq = fake_quant_weight_per_channel_sym(self.conv.weight)
        return F.conv2d(
            xq, wq, self.conv.bias,
            self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups
        )


def wrap_convs_for_qat(module: nn.Module, prefix: str = ''):
    """Wrap all nn.Conv2d except dfl.conv with QATConv2d."""
    wrapped = 0
    for name, child in list(module.named_children()):
        full = f'{prefix}.{name}' if prefix else name
        if 'dfl' in full:
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
            wrapped += 1
        else:
            wrapped += wrap_convs_for_qat(child, full)
    return wrapped


def unwrap_qat_convs(module: nn.Module):
    """Replace every QATConv2d back with its underlying QAT-adapted nn.Conv2d."""
    unwrapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, QATConv2d):
            setattr(module, name, child.conv)
            unwrapped += 1
        else:
            unwrapped += unwrap_qat_convs(child)
    return unwrapped


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])
