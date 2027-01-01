"""Tests for Tversky modules (deduplication, gradients, guards) and train_and_eval CLI."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pytest

import train_and_eval


def test_build_train_kwargs_enforces_sign_safe_aug():
    args = train_and_eval.parse_args(
        ["--variant", "tversky_fusion", "--data", "gtsdb43.yaml", "--imgsz", "1280", "--seed", "7"]
    )
    kwargs = train_and_eval.build_train_kwargs(args)
    assert kwargs["fliplr"] == 0.0
    assert kwargs["flipud"] == 0.0
    assert kwargs["optimizer"] == "AdamW"
    assert kwargs["deterministic"] is True
    assert kwargs["seed"] == 7
    assert kwargs["name"] == "tversky_fusion_1280_s7"


def test_build_train_kwargs_rejects_invalid_values():
    bad_args = train_and_eval.parse_args(["--data", "gtsdb43.yaml", "--imgsz", "0"])
    with pytest.raises(ValueError, match="imgsz"):
        train_and_eval.build_train_kwargs(bad_args)


def test_tversky_fusion_bottleneck_shapes_grads_and_reexport():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    ultralytics_block = pytest.importorskip("ultralytics.nn.modules.block")
    import tversky_fusion_yolo
    import tversky_yolo

    assert tversky_yolo.TverskyFusionBottleneck is tversky_fusion_yolo.TverskyFusionBottleneck
    assert tversky_yolo._inv_softplus is tversky_fusion_yolo._inv_softplus
    assert tversky_yolo._replace_bottlenecks is tversky_fusion_yolo._replace_bottlenecks

    params_dict = nn.ParameterDict(
        {
            "fusion_alpha": nn.Parameter(torch.tensor(tversky_fusion_yolo._inv_softplus(0.3))),
            "fusion_beta": nn.Parameter(torch.tensor(tversky_fusion_yolo._inv_softplus(0.7))),
        }
    )
    bn = ultralytics_block.Bottleneck(16, 16, shortcut=True)
    tf_bn = tversky_fusion_yolo.TverskyFusionBottleneck(bn, params_dict)

    # Confirm no duplicate parameter registration via _params_ref tuple
    assert len(list(tf_bn.parameters())) == len(list(bn.parameters()))

    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    out = tf_bn(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert params_dict["fusion_alpha"].grad is not None
    assert params_dict["fusion_beta"].grad is not None

    # Verify pickle round-trip preserves class identity
    roundtripped = pickle.loads(pickle.dumps(tf_bn))
    assert type(roundtripped) is tversky_fusion_yolo.TverskyFusionBottleneck


def test_tversky_cls_head_shapes_and_finite_grads():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    import tversky_fusion_yolo
    import tversky_yolo

    nc = 43
    params_dict = nn.ParameterDict(
        {
            "head_alpha": nn.Parameter(torch.full((nc,), tversky_fusion_yolo._inv_softplus(0.3))),
            "head_beta": nn.Parameter(torch.full((nc,), tversky_fusion_yolo._inv_softplus(0.7))),
        }
    )
    head = tversky_yolo.TverskyDetectionClsHead(
        in_channels=32, num_classes=nc, params_dict=params_dict, feat_dim=64
    )
    x = torch.randn(1, 32, 6, 10, requires_grad=True)
    logits = head(x)
    assert logits.shape == (1, nc, 6, 10)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert params_dict["head_alpha"].grad is not None
    assert params_dict["head_beta"].grad is not None


def test_inject_tversky_fusion_strict_raises_when_zero():
    torch = pytest.importorskip("torch")
    nn = torch.nn
    import tversky_fusion_yolo

    class _EmptyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.ModuleList([nn.Conv2d(3, 8, 1)])

    with pytest.raises(RuntimeError, match="Injected 0 TverskyFusion"):
        tversky_fusion_yolo.inject_tversky_fusion(_EmptyModel(), strict=True)

    assert tversky_fusion_yolo.inject_tversky_fusion(_EmptyModel(), strict=False) == 0


def test_real_tverskyfusion_checkpoint_unpickles_when_available():
    ultralytics = pytest.importorskip("ultralytics")
    import tversky_fusion_yolo

    assets_dir = Path(os.environ.get("SDV_ASSETS_DIR", "."))
    ckpt = assets_dir / "best_tverskyfusion_y11s_1280.pt"
    if not ckpt.is_file():
        pytest.skip("v1.0.0 checkpoint asset not present locally")

    model = ultralytics.YOLO(str(ckpt))
    params = tversky_fusion_yolo.extract_tversky_params(model.model)
    assert "fusion_alpha" in params and "fusion_beta" in params
    assert 0.0 < params["fusion_alpha"] < params["fusion_beta"]
