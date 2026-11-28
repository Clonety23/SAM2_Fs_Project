import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dims)
    denominator = probs.sum(dims) + target.sum(dims)
    return (1 - (2 * intersection + eps) / (denominator + eps)).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


def deep_supervision_loss(output: object, target: torch.Tensor,
                          enabled: bool = False,
                          weights: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)) -> torch.Tensor:
    if enabled and isinstance(output, dict) and "deep_supervision" in output:
        logits_list = output["deep_supervision"]
        if len(logits_list) != len(weights):
            raise ValueError("Deep-supervision outputs and weights must have equal length")
        return sum(weight * segmentation_loss(logits, target)
                   for weight, logits in zip(weights, logits_list))
    logits = output["logits"] if isinstance(output, dict) else output
    return segmentation_loss(logits, target)
