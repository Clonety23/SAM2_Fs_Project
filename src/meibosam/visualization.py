from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from .models import extract_logits
from .inference import sliding_window_coordinates
from .transforms import reflect_pad_to


def save_training_history(history: list[dict[str, float]], directory: str | Path) -> None:
    """Persist machine-readable metrics and a dependency-free training curve."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    (target / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    if not history:
        return
    with (target / "history.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    _draw_history(history, target / "loss_dice_curves.png")


def _draw_history(history: list[dict[str, float]], path: Path) -> None:
    width, height, margin = 1100, 460, 58
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    panel_width = (width - margin * 3) // 2
    series = [
        ("Loss", "train_loss", "val_loss"),
        ("Dice", "train_dice", "val_dice"),
    ]
    colors = ("#2563eb", "#dc2626")
    for panel, (title, train_key, val_key) in enumerate(series):
        left = margin + panel * (panel_width + margin)
        top, bottom, right = margin, height - margin, left + panel_width
        draw.rectangle((left, top, right, bottom), outline="#222222", width=2)
        draw.text((left, 18), title, fill="#111111")
        values = [float(row[key]) for row in history for key in (train_key, val_key)]
        low, high = (0.0, 1.0) if title == "Dice" else (min(values), max(values))
        if high <= low:
            high = low + 1.0
        for key, color, label in zip((train_key, val_key), colors, ("train", "validation")):
            points = []
            for index, row in enumerate(history):
                x = left + (right - left) * index / max(1, len(history) - 1)
                y = bottom - (bottom - top) * (float(row[key]) - low) / (high - low)
                points.append((x, y))
            if len(points) > 1:
                draw.line(points, fill=color, width=3)
            else:
                x, y = points[0]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
            legend_x = left + 80 * (0 if label == "train" else 1)
            draw.line((legend_x, height - 28, legend_x + 20, height - 28), fill=color, width=3)
            draw.text((legend_x + 24, height - 35), label, fill="#222222")
        draw.text((left - 42, top - 5), f"{high:.3f}", fill="#444444")
        draw.text((left - 42, bottom - 8), f"{low:.3f}", fill="#444444")
        draw.text((left, bottom + 8), "epoch 1", fill="#444444")
        draw.text((right - 70, bottom + 8), f"epoch {len(history)}", fill="#444444")
    canvas.save(path)


def find_gradcam_layer(model: nn.Module) -> tuple[str, nn.Conv2d]:
    candidates = [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d) and any(p.requires_grad for p in module.parameters())
    ]
    if not candidates:
        raise ValueError("Grad-CAM requires at least one trainable Conv2d layer")
    fusion_candidates = [(name, layer) for name, layer in candidates
                         if "final_refinement" in name or "fusion" in name]
    name, layer = (fusion_candidates or candidates)[-1]
    return name or model.__class__.__name__, layer


def segmentation_gradcam(model: nn.Module, image: torch.Tensor, threshold: float = 0.5,
                         normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Compute Grad-CAM from the foreground segmentation score for one image."""
    layer_name, layer = find_gradcam_layer(model)
    captured: dict[str, torch.Tensor] = {}

    def capture_activation(_module, _inputs, output):
        activation = output if isinstance(output, torch.Tensor) else output[0]
        captured["activation"] = activation
        if activation.requires_grad:
            activation.register_hook(lambda gradient: captured.__setitem__("gradient", gradient))

    handle = layer.register_forward_hook(capture_activation)
    was_training = model.training
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        logits = extract_logits(model(image[None]))
        probability = torch.sigmoid(logits)
        foreground = (probability.detach() >= threshold).float()
        objective = (logits * foreground).sum() / foreground.sum().clamp_min(1.0)
        if not foreground.any():
            objective = logits.mean()
        objective.backward()
        activation = captured.get("activation")
        gradient = captured.get("gradient")
        if activation is None or gradient is None:
            raise RuntimeError(f"No gradient reached Grad-CAM layer {layer_name}")
        weights = gradient.mean(dim=(-2, -1), keepdim=True)
        heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        if normalize:
            heatmap -= heatmap.min()
            heatmap /= heatmap.max().clamp_min(1e-8)
        return probability.detach()[0, 0], heatmap.detach(), layer_name
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def postprocess_gradcam(cam: torch.Tensor, percentile_low: float = 1.0,
                       percentile_high: float = 99.0, smooth_sigma: float = 1.0) -> torch.Tensor:
    """Robustly normalize a full-resolution CAM without changing its geometry."""
    values = cam.detach().float().cpu().numpy()
    values = np.maximum(values, 0)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("Grad-CAM contains no finite values")
    low, high = np.percentile(finite, [percentile_low, percentile_high])
    values = np.clip(values, low, high)
    values = (values - low) / max(float(high - low), 1e-8)
    if smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter
        values = gaussian_filter(values, sigma=smooth_sigma, mode="nearest")
        values -= values.min()
        values /= max(float(values.max()), 1e-8)
    result = torch.from_numpy(values.astype(np.float32))
    if not torch.isfinite(result).all():
        raise RuntimeError("Post-processed Grad-CAM contains non-finite values")
    return result


def sliding_window_gradcam(model: nn.Module, image: torch.Tensor,
                           window_size: tuple[int, int], overlap: float = 0.25,
                           percentile_low: float = 1.0, percentile_high: float = 99.0,
                           smooth_sigma: float = 1.0,
                           threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Fuse tile Grad-CAMs into the original full-resolution coordinate system."""
    if image.ndim != 3:
        raise ValueError("image must have shape [C,H,W]")
    wh, ww = window_size
    h, w = image.shape[-2:]
    padded = reflect_pad_to(image, max(h, wh), max(w, ww))
    coords, (ph, pw) = sliding_window_coordinates(h, w, window_size, overlap)
    total = torch.zeros((ph, pw), dtype=torch.float32)
    weights = torch.zeros_like(total)
    probability_total = torch.zeros_like(total)
    layer_name = ""
    for y, x in coords:
        probability, cam, current_layer = segmentation_gradcam(
            model, padded[:, y:y + wh, x:x + ww], threshold, normalize=False)
        total[y:y + wh, x:x + ww] += cam.detach().cpu()
        probability_total[y:y + wh, x:x + ww] += probability.detach().cpu()
        weights[y:y + wh, x:x + ww] += 1
        if layer_name and layer_name != current_layer:
            raise RuntimeError("Grad-CAM target layer changed between tiles")
        layer_name = current_layer
    if torch.any(weights == 0):
        raise RuntimeError("Sliding-window Grad-CAM coverage failure")
    raw = (total / weights)[:h, :w]
    probability = (probability_total / weights)[:h, :w]
    processed = postprocess_gradcam(raw, percentile_low, percentile_high, smooth_sigma)
    if processed.shape != (h, w):
        raise RuntimeError("Full-resolution Grad-CAM shape mismatch")
    return probability, processed, layer_name


def save_gradcam_assets(image: torch.Tensor, cam: torch.Tensor, directory: str | Path,
                        sample_id: str) -> dict[str, str]:
    """Save normalized grayscale CAM, colored heatmap, and anatomical overlay."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    cam_np = cam.detach().cpu().clamp(0, 1).numpy()
    raw_path = target / f"{sample_id}_cam.png"
    Image.fromarray((cam_np * 65535).astype(np.uint16), mode="I;16").save(raw_path)
    # Fixed blue-cyan-yellow-red palette used consistently across the report.
    red = np.clip(1.5 * cam_np, 0, 1)
    green = np.clip(1.5 - np.abs(3 * cam_np - 1.5), 0, 1)
    blue = np.clip(1.5 * (1 - cam_np), 0, 1)
    color = (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)
    heatmap_path = target / f"{sample_id}_heatmap.png"
    Image.fromarray(color).save(heatmap_path)
    rgb = (image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    overlay = (0.60 * rgb + 0.40 * color).astype(np.uint8)
    overlay_path = target / f"{sample_id}_overlay.png"
    Image.fromarray(overlay).save(overlay_path)
    return {"cam_path": str(raw_path.resolve()), "heatmap_path": str(heatmap_path.resolve()),
            "overlay_path": str(overlay_path.resolve())}


def save_gradcam_panel(image: torch.Tensor, target: torch.Tensor | None,
                       probability: torch.Tensor, heatmap: torch.Tensor,
                       path: str | Path, threshold: float = 0.5) -> None:
    rgb = (image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    probability_np = probability.detach().cpu().clamp(0, 1).numpy()
    heat = heatmap.detach().cpu().clamp(0, 1).numpy()
    red = np.stack([heat * 255, np.zeros_like(heat), (1 - heat) * 180], axis=-1).astype(np.uint8)
    overlay = (0.55 * rgb + 0.45 * red).astype(np.uint8)
    prediction = ((probability_np >= threshold) * 255).astype(np.uint8)
    panels = [rgb]
    if target is not None:
        truth = (target.detach().cpu().squeeze().numpy() > 0.5).astype(np.uint8) * 255
        panels.append(np.repeat(truth[..., None], 3, axis=-1))
    panels.extend([np.repeat(prediction[..., None], 3, axis=-1), overlay])
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(output)
