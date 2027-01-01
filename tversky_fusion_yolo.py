"""True TverskyFusion-YOLO11 for Ultralytics v8.4.x.

Fixes two silent bugs found in the public Ben-Abbou et al. (2026) OSF code:
  1. Targets YOLO11's actual C3k2 residual Bottleneck paths instead of non-existent C2f blocks.
  2. Injects inside DetectionTrainer.get_model() so model.train() does not overwrite custom layers
     when overriding nc=80 -> nc=43.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import Bottleneck


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(max(val, 1e-6)))


def _autocast_disabled(x: torch.Tensor):
    """Safely disable AMP autocast across CUDA/CPU/MPS/ONNX tracing backends."""
    if x.device.type == "cuda" and torch.is_autocast_enabled():
        return torch.amp.autocast(device_type="cuda", enabled=False)
    if x.device.type == "cpu" and torch.is_autocast_cpu_enabled():
        return torch.amp.autocast(device_type="cpu", enabled=False)
    return contextlib.nullcontext()


class TverskyFusionBottleneck(nn.Module):
    """Modulates a residual Bottleneck (`x + y`) using local asymmetric Tversky similarity (`x + S*y`)."""

    def __init__(self, bottleneck: Bottleneck, params_dict: nn.ParameterDict, eps: float = 1e-4):
        super().__init__()
        self.cv1 = bottleneck.cv1
        self.cv2 = bottleneck.cv2
        self._params_ref = (params_dict,)  # tuple avoids duplicate nn.Parameter registration
        self.eps = eps

    @property
    def alpha_raw(self) -> nn.Parameter:
        return self._params_ref[0]["fusion_alpha"]

    @property
    def beta_raw(self) -> nn.Parameter:
        return self._params_ref[0]["fusion_beta"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        with _autocast_disabled(x):
            x_f, y_f = x.float(), y.float()
            x_pos = F.relu(x_f)
            y_pos = F.relu(y_f)
            inter = x_pos * y_pos
            only_x = F.relu(x_pos - y_pos)
            only_y = F.relu(y_pos - x_pos)
            alpha = F.softplus(self.alpha_raw.float())
            beta = F.softplus(self.beta_raw.float())
            sim = inter / (inter + alpha * only_x + beta * only_y + self.eps)
            out = x_f + sim * y_f
        return out.to(x.dtype)


def _replace_bottlenecks(module: nn.Module, params_dict: nn.ParameterDict) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, Bottleneck) and getattr(child, "add", False):
            setattr(module, name, TverskyFusionBottleneck(child, params_dict))
            replaced += 1
        else:
            replaced += _replace_bottlenecks(child, params_dict)
    return replaced


def inject_tversky_fusion(
    model: nn.Module,
    init_alpha: float = 0.3,
    init_beta: float = 0.7,
    max_backbone_layers: int = 9,
    strict: bool = True,
) -> int:
    """Inject TverskyFusion into residual Bottleneck blocks in the first `max_backbone_layers`."""
    layers = model.model
    model.tversky_params = nn.ParameterDict(
        {
            "fusion_alpha": nn.Parameter(torch.tensor(_inv_softplus(init_alpha))),
            "fusion_beta": nn.Parameter(torch.tensor(_inv_softplus(init_beta))),
        }
    )
    n_fusion = 0
    for idx in range(min(max_backbone_layers, len(layers))):
        n_fusion += _replace_bottlenecks(layers[idx], model.tversky_params)
    if strict and n_fusion == 0:
        raise RuntimeError(
            f"Injected 0 TverskyFusion backbone paths across layers 0..{max_backbone_layers - 1}. "
            "Verify the model architecture contains residual Bottleneck blocks (add=True)."
        )
    print(
        f"[TverskyFusion-YOLO11] Injected {n_fusion} TverskyFusion backbone paths "
        f"(alpha={init_alpha}, beta={init_beta})."
    )
    return n_fusion


def extract_tversky_params(model: nn.Module) -> dict[str, Any]:
    """Return softplus-decoded learnable Tversky parameters from an injected model."""
    params_dict = getattr(model, "tversky_params", None)
    if params_dict is None:
        return {}
    out: dict[str, Any] = {}
    for key in ("fusion_alpha", "fusion_beta"):
        if key in params_dict:
            out[key] = float(F.softplus(params_dict[key].detach().float()).cpu().item())
    for key in ("head_alpha", "head_beta"):
        if key in params_dict:
            vals = F.softplus(params_dict[key].detach().float()).cpu().tolist()
            out[key] = [round(float(v), 6) for v in vals]
    return out


def make_tversky_fusion_trainer(
    init_alpha: float = 0.3,
    init_beta: float = 0.7,
    max_backbone_layers: int = 9,
) -> type[DetectionTrainer]:
    """Build a DetectionTrainer subclass configured with custom TverskyFusion init values."""

    class _ConfiguredTverskyFusionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            inject_tversky_fusion(
                model,
                init_alpha=init_alpha,
                init_beta=init_beta,
                max_backbone_layers=max_backbone_layers,
            )
            return model

    return _ConfiguredTverskyFusionTrainer


class TverskyFusionTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        inject_tversky_fusion(model, init_alpha=0.3, init_beta=0.7)
        return model
