from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .quality import dice_score, quality_score


@dataclass
class ReverseValidationResult:
    sample_id: str
    reverse_dice: float
    calibration_scores: list[float]
    accepted: bool


def image_feature(image: torch.Tensor) -> torch.Tensor:
    """Device-independent fallback feature; replaceable by SAM2 embeddings later."""
    if image.ndim != 3:
        raise ValueError("image must have shape [C,H,W]")
    return torch.cat([
        image.float().mean(dim=(-2, -1)),
        image.float().std(dim=(-2, -1)),
    ]).cpu()


def mask_feature(mask: torch.Tensor, size: tuple[int, int] = (32, 32)) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask[None, None]
    elif mask.ndim == 3:
        mask = mask[None]
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("mask must have shape [H,W], [1,H,W], or [B,1,H,W]")
    return F.interpolate(mask.float(), size=size, mode="nearest")[0, 0].cpu()


def memory_guided_prediction(base_prediction: torch.Tensor, query_image: torch.Tensor,
                             support: list[tuple[torch.Tensor, torch.Tensor, float]],
                             alpha: float = 0.25, temperature: float = 0.1) -> torch.Tensor:
    if not support:
        return base_prediction
    query = image_feature(query_image)
    features = torch.stack([feature for feature, _, _ in support])
    similarities = torch.nn.functional.cosine_similarity(
        features, query[None], dim=1)
    weights = torch.softmax(similarities / max(temperature, 1e-6), dim=0)
    masks = torch.stack([
        F.interpolate(mask[None, None].float(), base_prediction.shape[-2:],
                      mode="bilinear", align_corners=False)[0, 0]
        for _, mask, _ in support
    ]).to(base_prediction.device)
    guidance = (masks * weights[:, None, None].to(base_prediction.device)).sum(0)
    quality = torch.tensor([score for _, _, score in support], device=base_prediction.device)
    quality_weight = (quality / quality.sum().clamp_min(1e-8)).view(-1, 1, 1)
    guidance = (masks * quality_weight).sum(0) * 0.5 + guidance * 0.5
    return ((1 - alpha) * base_prediction + alpha * guidance).clamp(0, 1)


def retrieve_memory_target(query_image: torch.Tensor, base_target: torch.Tensor,
                           support: list[tuple[torch.Tensor, torch.Tensor, float]],
                           alpha: float = 0.5, temperature: float = 0.1) -> torch.Tensor:
    """Refine a pseudo target with retrieved image-mask support pairs."""
    return memory_guided_prediction(base_target, query_image, support, alpha, temperature)


def reverse_validate_pseudo(sample_id: str, pseudo_image: torch.Tensor,
                            pseudo_mask: torch.Tensor,
                            calibration: list[tuple[torch.Tensor, torch.Tensor]],
                            predict_fn, threshold: float = 0.5,
                            quality_threshold: float = 0.85) -> ReverseValidationResult:
    if not calibration:
        raise ValueError("Reverse validation requires at least one calibration sample")
    support_feature = image_feature(pseudo_image)
    support_mask = mask_feature(pseudo_mask)
    scores = []
    for calibration_image, calibration_target in calibration:
        base_prediction = predict_fn(calibration_image)
        similarity = float(torch.nn.functional.cosine_similarity(
            support_feature, image_feature(calibration_image), dim=0).item())
        guided = memory_guided_prediction(
            base_prediction, calibration_image,
            [(support_feature, support_mask, similarity)])
        scores.append(dice_score(guided, calibration_target, threshold))
    score = quality_score(scores)
    return ReverseValidationResult(sample_id, score, scores, score >= quality_threshold)
