"""Unit & Sanity Tests for AIML-FIS ML Core."""

from __future__ import annotations

import numpy as np
import torch

from ml.forensics.features import ForensicSignalStem, extract_forensic_bundle
from ml.inference.postprocess import build_trimap_and_mask, compute_confidence_map
from ml.losses.losses import CombinedSegmentationLoss, LossWeights, MultiTaskForensicLoss
from ml.metrics.metrics import compute_single_image_metrics
from ml.models.hybrid_model import create_model


def test_forensic_bundle_outputs():
    rng = np.random.RandomState(0)
    rgb = rng.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    bundle = extract_forensic_bundle(rgb, max_dim=128)
    assert bundle.ela_q90.shape == (128, 128)
    assert bundle.srm_residual.shape == (128, 128)
    assert bundle.fft_spectrum.shape == (128, 128)
    assert 0.0 <= bundle.double_jpeg_score <= 1.0
    assert 0.0 <= bundle.fft_anomaly_score <= 1.0
    stats = bundle.summary_stats()
    assert "ela_mean" in stats and "noise_inconsistency_p95" in stats


def test_forensic_signal_stem_shapes():
    stem = ForensicSignalStem(out_channels=(16, 32, 64))
    x = torch.randn(2, 3, 128, 128)
    f1, f2, f3 = stem(x)
    assert f1.shape == (2, 16, 32, 32)
    assert f2.shape == (2, 32, 16, 16)
    assert f3.shape == (2, 64, 8, 8)


def test_all_architectures_forward():
    x = torch.randn(2, 3, 224, 224)
    for arch, bb in [
        ("unet", "resnet18"),
        ("unetpp", "resnet18"),
        ("attention_unet", "resnet18"),
        ("deeplabv3plus", "resnet18"),
        ("fpn", "resnet18"),
        ("transformer_seg", "swin_tiny"),
        ("aimlfis_hybrid", "resnet18"),
    ]:
        model = create_model(arch, backbone_name=bb, pretrained=False, img_size=224)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out["mask_logits"].shape == (2, 1, 224, 224), f"Failed shape on {arch}"
        if arch == "aimlfis_hybrid":
            assert out["auth_logits"].shape == (2, 2)
            assert out["type_logits"].shape == (2, 9)
            assert out["boundary_logits"].shape == (2, 1, 224, 224)


def test_losses_and_backward():
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = (torch.rand(2, 1, 64, 64) > 0.7).float()
    seg_loss = CombinedSegmentationLoss(LossWeights(bce=1.0, dice=1.0, focal=0.5, boundary=0.5, tversky=0.2))
    loss, parts = seg_loss(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert all(k in parts for k in ["bce", "dice", "focal", "boundary", "tversky"])

    mt = MultiTaskForensicLoss()
    outputs = {
        "mask_logits": torch.randn(2, 1, 64, 64, requires_grad=True),
        "boundary_logits": torch.randn(2, 1, 64, 64, requires_grad=True),
        "auth_logits": torch.randn(2, 2, requires_grad=True),
        "type_logits": torch.randn(2, 9, requires_grad=True),
    }
    l2, p2 = mt(outputs, targets, torch.tensor([0, 1]), torch.tensor([0, 2]))
    assert torch.isfinite(l2) and "auth_ce" in p2 and "type_ce" in p2


def test_metrics_and_postprocess():
    gt = np.zeros((100, 100), dtype=np.float32)
    gt[20:50, 30:60] = 1.0
    prob = np.zeros((100, 100), dtype=np.float32)
    prob[22:48, 32:58] = 0.9
    m = compute_single_image_metrics(prob, gt, threshold=0.5)
    assert 0.7 < m["dice"] < 1.0
    assert 0.5 < m["iou"] < 1.0
    assert m["boundary_f1"] > 0.5
    assert 0.85 < m["pixel_auroc"] < 0.90  # exact tie-aware AUROC: 0.5 + 0.5 * (26*26)/(30*30) = 0.8756

    mask, trimap, regions = build_trimap_and_mask(prob, threshold=0.5)
    assert mask.sum() > 0
    assert len(regions) == 1
    assert set(np.unique(trimap)).issubset({0, 1, 2})
    conf = compute_confidence_map(prob)
    assert conf.min() >= 0.0 and conf.max() <= 1.0
