import math

import torch

from meibosam.metrics import overlap_metrics, surface_metrics
from meibosam.pseudo import score_pseudo_label


def test_perfect_segmentation_metrics():
    target = torch.zeros(16, 16); target[3:10, 4:12] = 1
    metrics = {**overlap_metrics(target, target), **surface_metrics(target, target)}
    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["hd95"] == 0.0
    assert metrics["asd"] == 0.0


def test_empty_prediction_uses_finite_image_diagonal_penalty():
    target = torch.zeros(8, 8); target[2:4, 2:4] = 1
    assert surface_metrics(torch.zeros_like(target), target)["hd95"] == math.hypot(7, 7)


def test_both_empty_masks_have_zero_surface_error():
    target = torch.zeros(8, 8)
    assert surface_metrics(target, target) == {"hd95": 0.0, "asd": 0.0}


def test_pseudo_label_filter_accepts_confident_plausible_mask():
    probability = torch.full((20, 20), 0.01); probability[4:16, 6:14] = 0.99
    result = score_pseudo_label(probability, confidence_threshold=0.95)
    assert result.accepted
    assert result.reason == "accepted"


def test_pseudo_label_filter_rejects_empty_mask():
    result = score_pseudo_label(torch.full((20, 20), 0.01), confidence_threshold=0.95)
    assert not result.accepted
    assert result.reason == "too_little_foreground"
