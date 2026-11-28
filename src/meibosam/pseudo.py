from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PseudoDecision:
    accepted: bool
    confidence: float
    foreground_ratio: float
    components: int
    reason: str


def count_components(mask: torch.Tensor) -> int:
    array = mask.bool().cpu().numpy()
    if array.ndim != 2:
        raise ValueError("mask must be 2D")
    visited = torch.zeros(array.shape, dtype=torch.bool).numpy()
    count = 0
    h, w = array.shape
    for y in range(h):
        for x in range(w):
            if not array[y, x] or visited[y, x]:
                continue
            count += 1
            queue = deque([(y, x)])
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and array[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
    return count


def score_pseudo_label(probability: torch.Tensor, threshold: float = 0.5,
                       confidence_threshold: float = 0.9,
                       min_foreground_ratio: float = 0.001,
                       max_foreground_ratio: float = 0.7,
                       max_components: int = 50) -> PseudoDecision:
    if probability.ndim != 2:
        raise ValueError("probability must be 2D")
    if not torch.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError("probability must contain finite values in [0, 1]")
    mask = probability >= threshold
    ratio = mask.float().mean().item()
    confidence = torch.where(mask, probability, 1 - probability).mean().item()
    components = count_components(mask)
    if confidence < confidence_threshold:
        return PseudoDecision(False, confidence, ratio, components, "low_confidence")
    if ratio < min_foreground_ratio:
        return PseudoDecision(False, confidence, ratio, components, "too_little_foreground")
    if ratio > max_foreground_ratio:
        return PseudoDecision(False, confidence, ratio, components, "too_much_foreground")
    if components > max_components:
        return PseudoDecision(False, confidence, ratio, components, "too_fragmented")
    return PseudoDecision(True, confidence, ratio, components, "accepted")

