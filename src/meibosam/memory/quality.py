from __future__ import annotations

import torch


def dice_score(prediction: torch.Tensor, target: torch.Tensor,
               threshold: float = 0.5, eps: float = 1e-8) -> float:
    pred = prediction >= threshold
    truth = target >= 0.5
    intersection = torch.logical_and(pred, truth).sum().item()
    denominator = pred.sum().item() + truth.sum().item()
    return float((2 * intersection + eps) / (denominator + eps))


def quality_score(scores: list[float]) -> float:
    if not scores:
        raise ValueError("Cannot calculate quality for an empty calibration set")
    return float(sum(scores) / len(scores))
