"""Tversky-YOLO (Ben-Abbou et al., 2026) adapted for Ultralytics YOLO11 (v8.4.x)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.detect import DetectionTrainer

from tversky_fusion_yolo import (
    TverskyFusionBottleneck,
    _autocast_disabled,
    _inv_softplus,
    _replace_bottlenecks,
)

__all__ = [
    "TverskyFusionBottleneck",
    "TverskyDetectionClsHead",
    "inject_tversky",
    "TverskyDetectionTrainer",
    "make_tversky_detection_trainer",
    "_inv_softplus",
    "_replace_bottlenecks",
]


class TverskyDetectionClsHead(nn.Module):
    """Prototype-based asymmetric Tversky similarity classifier replacing Detect.cv3[-1]."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        params_dict: nn.ParameterDict,
        feat_dim: int = 256,
        eps: float = 1e-2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.eps = eps
        self._params_ref = (params_dict,)  # shared across P3/P4/P5 without duplicates

        self.omega = nn.Parameter(torch.empty(feat_dim, in_channels))
        self.omega_bias = nn.Parameter(torch.zeros(feat_dim))
        self.prototypes = nn.Parameter(torch.empty(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.omega)
        # Diverse, sparse-like non-negative prototypes (via softplus beta=5) with full gradients
        nn.init.uniform_(self.prototypes, -0.8, 0.6)

        self.theta_raw = nn.Parameter(torch.tensor(_inv_softplus(0.1)))
        self.logit_scale_raw = nn.Parameter(torch.tensor(_inv_softplus(2.0)))
        self.bias = nn.Parameter(torch.full((num_classes,), -4.0))

    @property
    def alpha_raw(self) -> nn.Parameter:
        return self._params_ref[0]["head_alpha"]

    @property
    def beta_raw(self) -> nn.Parameter:
        return self._params_ref[0]["head_beta"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c)

        with _autocast_disabled(x):
            a_x = F.relu(F.linear(x_flat.float(), self.omega.float(), self.omega_bias.float()))  # (N, F)
            p_pos = F.softplus(self.prototypes.float(), beta=5.0)  # (K, F) > 0
            alpha = F.softplus(self.alpha_raw.float()).unsqueeze(0)  # (1, K)
            beta = F.softplus(self.beta_raw.float()).unsqueeze(0)  # (1, K)
            theta = F.softplus(self.theta_raw.float()) + 1e-3
            scale = F.softplus(self.logit_scale_raw.float())

            # Exact Tversky contrast via L1 distance:
            #   sum(max(a - p, 0)) = 0.5 * (||a - p||_1 + sum(a) - sum(p))
            #   sum(max(p - a, 0)) = 0.5 * (||a - p||_1 - sum(a) + sum(p))
            inter = torch.matmul(a_x, p_pos.t())  # (N, K)
            l1_dist = torch.cdist(a_x, p_pos, p=1)  # (N, K)
            diff_sum = a_x.sum(dim=-1, keepdim=True) - p_pos.sum(dim=-1).unsqueeze(0)
            d_x = 0.5 * (l1_dist + diff_sum).clamp(min=0.0)  # extraneous activations
            d_p = 0.5 * (l1_dist - diff_sum).clamp(min=0.0)  # missing expected features

            # Exact log-odds identity: log(S / (1 - S)) = log(I) - log(alpha*D_x + beta*D_p + theta)
            contrast = alpha * d_x + beta * d_p + theta
            log_odds = torch.log(inter + self.eps) - torch.log(contrast + self.eps)
            logits = scale * log_odds + self.bias.float().unsqueeze(0)
            logits = logits.reshape(b, h, w, self.num_classes).permute(0, 3, 1, 2).contiguous()

        return logits.to(x.dtype)


def inject_tversky(
    model: nn.Module,
    feat_dim: int = 256,
    init_alpha: float = 0.3,
    init_beta: float = 0.7,
    max_backbone_layers: int = 9,
    strict: bool = True,
) -> tuple[int, int]:
    """Inject TverskyFusion into backbone residual paths and TverskyProjection into Detect.cv3."""
    layers = model.model
    detect = layers[-1]
    nc = detect.nc

    model.tversky_params = nn.ParameterDict(
        {
            "fusion_alpha": nn.Parameter(torch.tensor(_inv_softplus(init_alpha))),
            "fusion_beta": nn.Parameter(torch.tensor(_inv_softplus(init_beta))),
            "head_alpha": nn.Parameter(torch.full((nc,), _inv_softplus(init_alpha))),
            "head_beta": nn.Parameter(torch.full((nc,), _inv_softplus(init_beta))),
        }
    )

    # 1. Backbone residual paths (layers 0..8, before SPPF)
    n_fusion = 0
    for idx in range(min(max_backbone_layers, len(layers))):
        n_fusion += _replace_bottlenecks(layers[idx], model.tversky_params)

    # 2. Classification head (final 1x1 conv in Detect.cv3 at each scale P3/P4/P5)
    n_heads = 0
    for seq in detect.cv3:
        old_conv = seq[-1]
        if not isinstance(old_conv, nn.Conv2d):
            raise RuntimeError(f"Expected final cv3 layer to be Conv2d, got {type(old_conv)}")
        seq[-1] = TverskyDetectionClsHead(
            in_channels=old_conv.in_channels,
            num_classes=nc,
            params_dict=model.tversky_params,
            feat_dim=feat_dim,
        )
        n_heads += 1

    if strict and (n_fusion == 0 or n_heads == 0):
        raise RuntimeError(
            f"Incomplete Tversky injection: n_fusion={n_fusion}, n_heads={n_heads}."
        )

    print(
        f"[Tversky-YOLO] Injected {n_fusion} TverskyFusion backbone paths & "
        f"{n_heads} TverskyProjection heads (F={feat_dim}, K={nc})."
    )
    return n_fusion, n_heads


def make_tversky_detection_trainer(
    feat_dim: int = 256,
    init_alpha: float = 0.3,
    init_beta: float = 0.7,
    max_backbone_layers: int = 9,
) -> type[DetectionTrainer]:
    """Build a DetectionTrainer subclass configured with custom Tversky-YOLO parameters."""

    class _ConfiguredTverskyDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            inject_tversky(
                model,
                feat_dim=feat_dim,
                init_alpha=init_alpha,
                init_beta=init_beta,
                max_backbone_layers=max_backbone_layers,
            )
            return model

    return _ConfiguredTverskyDetectionTrainer


class TverskyDetectionTrainer(DetectionTrainer):
    """Ultralytics DetectionTrainer with TverskyFusion + TverskyProjection injected."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        inject_tversky(model, feat_dim=256, init_alpha=0.3, init_beta=0.7)
        return model
