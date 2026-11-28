from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def overlap_metrics(probability: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.5) -> dict[str, float]:
    pred = probability >= threshold
    truth = target.bool()
    tp = torch.logical_and(pred, truth).sum().item()
    fp = torch.logical_and(pred, ~truth).sum().item()
    fn = torch.logical_and(~pred, truth).sum().item()
    tn = torch.logical_and(~pred, ~truth).sum().item()
    eps = 1e-8
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
        "specificity": (tn + eps) / (tn + fp + eps),
        "f1": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "accuracy": (tp + tn + eps) / (tp + tn + fp + fn + eps),
    }


def _surface(mask: torch.Tensor) -> torch.Tensor:
    x = mask.float()[None, None]
    eroded = -F.max_pool2d(-x, 3, stride=1, padding=1)
    return (x > 0.5) & (eroded < 0.5)


def surface_metrics(probability: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.5, spacing: tuple[float, float] = (1.0, 1.0)) -> dict[str, float]:
    pred_surface = _surface(probability >= threshold)[0, 0].nonzero().float()
    true_surface = _surface(target.bool())[0, 0].nonzero().float()
    if len(pred_surface) == 0 and len(true_surface) == 0:
        return {"hd95": 0.0, "asd": 0.0}
    if len(pred_surface) == 0 or len(true_surface) == 0:
        # Without physical spacing, use the image diagonal as a finite worst-case
        # penalty so cohort summaries never silently contain inf/NaN.
        height, width = target.shape[-2:]
        diagonal = math.hypot((height - 1) * spacing[0], (width - 1) * spacing[1])
        return {"hd95": diagonal, "asd": diagonal}
    scale = torch.tensor(spacing, device=pred_surface.device)
    pred_surface, true_surface = pred_surface * scale, true_surface * scale
    # Chunking avoids allocating an unbounded N_pred x N_true matrix on large masks.
    def directed_min(source, destination, chunk_size=2048):
        chunks = []
        for i in range(0, len(source), chunk_size):
            source_chunk = source[i:i + chunk_size]
            minimum = torch.full((len(source_chunk),), float("inf"), device=source.device)
            for j in range(0, len(destination), chunk_size):
                distances = torch.cdist(source_chunk, destination[j:j + chunk_size])
                minimum = torch.minimum(minimum, distances.min(1).values)
            chunks.append(minimum)
        return torch.cat(chunks)
    directed = torch.cat([directed_min(pred_surface, true_surface),
                          directed_min(true_surface, pred_surface)])
    return {"hd95": torch.quantile(directed, 0.95).item(), "asd": directed.mean().item()}


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not rows:
        raise ValueError("Cannot aggregate an empty metric list")
    result = {}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Metric {key} contains non-finite values")
        result[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    return result
