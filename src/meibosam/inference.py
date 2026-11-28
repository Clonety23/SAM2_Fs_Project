from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import extract_logits
from .transforms import reflect_pad_to


def _positions(length: int, window: int, stride: int) -> list[int]:
    if length <= window:
        return [0]
    values = list(range(0, length - window + 1, stride))
    if values[-1] != length - window:
        values.append(length - window)
    return values


def sliding_window_coordinates(height: int, width: int, window_size: tuple[int, int],
                               overlap: float) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """Return complete tile coverage and the temporary padded spatial size."""
    wh, ww = window_size
    ph, pw = max(height, wh), max(width, ww)
    sy, sx = max(1, int(wh * (1 - overlap))), max(1, int(ww * (1 - overlap)))
    coords = [(y, x) for y in _positions(ph, wh, sy) for x in _positions(pw, ww, sx)]
    return coords, (ph, pw)


def _apply_tta(image: torch.Tensor, transform: str) -> torch.Tensor:
    dims = {"none": (), "horizontal": (-1,), "vertical": (-2,), "both": (-2, -1)}[transform]
    return torch.flip(image, dims) if dims else image


def _undo_tta(prediction: torch.Tensor, transform: str) -> torch.Tensor:
    return _apply_tta(prediction, transform)


@torch.inference_mode()
def predict_resize(model, image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return torch.sigmoid(predict_resize_logits(model, image, size))


@torch.inference_mode()
def predict_resize_logits(model, image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    original = image.shape[-2:]
    resized = F.interpolate(image[None], size, mode="bilinear", align_corners=False)
    logits = extract_logits(model(resized))
    return F.interpolate(logits, original, mode="bilinear", align_corners=False)[0, 0]


@torch.inference_mode()
def predict_sliding_window(model, image: torch.Tensor, window_size: tuple[int, int],
                           overlap: float = 0.25, batch_size: int = 4,
                           tta_enabled: bool = False,
                           tta_transforms: tuple[str, ...] = ("none", "horizontal", "vertical", "both"),
                           return_coverage: bool = False):
    result = predict_sliding_window_logits(
        model, image, window_size, overlap, batch_size, tta_enabled,
        tta_transforms, return_coverage)
    if return_coverage:
        logits, coverage = result
        return torch.sigmoid(logits), coverage
    return torch.sigmoid(result)


@torch.inference_mode()
def predict_sliding_window_logits(model, image: torch.Tensor, window_size: tuple[int, int],
                                  overlap: float = 0.25, batch_size: int = 4,
                                  tta_enabled: bool = False,
                                  tta_transforms: tuple[str, ...] = (
                                      "none", "horizontal", "vertical", "both"),
                                  return_coverage: bool = False):
    """Fuse inverse-transformed TTA logits, then average overlapping tile logits."""
    if image.ndim != 3:
        raise ValueError("image must have shape [C,H,W]")
    wh, ww = window_size
    h, w = image.shape[-2:]
    transforms = tta_transforms if tta_enabled else ("none",)
    invalid = set(transforms) - {"none", "horizontal", "vertical", "both"}
    if invalid:
        raise ValueError(f"Unsupported TTA transforms: {sorted(invalid)}")
    pad_h, pad_w = max(0, wh - h), max(0, ww - w)
    padded = reflect_pad_to(image, h + pad_h, w + pad_w)
    ph, pw = padded.shape[-2:]
    coords, _ = sliding_window_coordinates(h, w, window_size, overlap)
    total = torch.zeros((ph, pw), device=image.device)
    weights = torch.zeros_like(total)
    for start in range(0, len(coords), batch_size):
        chunk = coords[start:start + batch_size]
        patches = torch.stack([padded[:, y:y + wh, x:x + ww] for y, x in chunk])
        logits = torch.stack([
            _undo_tta(extract_logits(model(_apply_tta(patches, transform)))[:, 0], transform)
            for transform in transforms
        ]).mean(0)
        for logit, (y, x) in zip(logits, chunk):
            total[y:y + wh, x:x + ww] += logit
            weights[y:y + wh, x:x + ww] += 1
    if torch.any(weights == 0):
        raise RuntimeError("Sliding-window coverage failure")
    fused_logits = (total / weights)[:h, :w]
    if not torch.isfinite(fused_logits).all():
        raise RuntimeError("Sliding-window logits contain non-finite values")
    if return_coverage:
        return fused_logits, weights[:h, :w]
    return fused_logits
