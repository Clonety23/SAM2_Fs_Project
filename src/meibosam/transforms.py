from __future__ import annotations

import torch
import torch.nn.functional as F


def reflect_pad_to(image: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Reflect-pad spatial dimensions, including when required padding exceeds size-1."""
    result = image
    while result.shape[-2] < target_h or result.shape[-1] < target_w:
        height, width = result.shape[-2:]
        add_h = min(target_h - height, max(0, height - 1))
        add_w = min(target_w - width, max(0, width - 1))
        if add_h == 0 and target_h > height or add_w == 0 and target_w > width:
            # Reflection is undefined for a singleton dimension.
            return F.pad(result, (0, target_w - width, 0, target_h - height), mode="replicate")
        result = F.pad(result, (0, add_w, 0, add_h), mode="reflect")
    return result
