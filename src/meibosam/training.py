from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .losses import deep_supervision_loss
from .models import extract_logits
from .visualization import save_training_history
from .metrics import surface_metrics


@dataclass
class FitResult:
    best_epoch: int
    best_val_loss: float
    best_val_dice: float
    history: list[dict[str, float]]


def _run_epoch(model, loader, device, optimizer=None, *, amp: bool = False,
               amp_dtype: str = "bfloat16", accumulation_steps: int = 1,
               max_grad_norm: float | None = None, scaler=None, threshold: float = 0.5,
               progress=None, phase: str = "train", deep_supervision: bool = False,
               deep_supervision_weights: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4),
               prediction_fn=None) -> tuple[float, float, float, float | None]:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    true_positive = false_positive = false_negative = 0
    hd95_values = []
    context = torch.enable_grad() if training else torch.inference_mode()
    if training:
        optimizer.zero_grad(set_to_none=True)
    dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
    with context:
        for step, batch in enumerate(loader):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            weights = batch.get("weight")
            with torch.autocast(device_type=device.type, dtype=dtype,
                                enabled=amp and device.type == "cuda"):
                if prediction_fn is None:
                    output = model(images)
                    logits = extract_logits(output)
                else:
                    logits = torch.stack([prediction_fn(model, image) for image in images])[:, None]
                    output = logits
                if weights is None:
                    loss = deep_supervision_loss(
                        output, masks, deep_supervision, deep_supervision_weights)
                else:
                    def slice_output(index):
                        if not isinstance(output, dict):
                            return output[index:index + 1]
                        return {"logits": output["logits"][index:index + 1],
                                "deep_supervision": [value[index:index + 1]
                                                     for value in output.get("deep_supervision", [])]}
                    losses = torch.stack([deep_supervision_loss(
                        slice_output(i), masks[i:i + 1], deep_supervision,
                        deep_supervision_weights) for i in range(len(images))])
                    weights = weights.to(device).float()
                    loss = (losses * weights).sum() / weights.sum().clamp_min(1e-8)
            if training:
                scaled_loss = loss / accumulation_steps
                scaler.scale(scaled_loss).backward()
                should_step = (step + 1) % accumulation_steps == 0 or step + 1 == len(loader)
                if should_step:
                    if max_grad_norm is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            total += loss.item() * len(images)
            count += len(images)
            predictions = torch.sigmoid(logits.detach()) >= threshold
            truth = masks >= 0.5
            true_positive += torch.logical_and(predictions, truth).sum().item()
            false_positive += torch.logical_and(predictions, ~truth).sum().item()
            false_negative += torch.logical_and(~predictions, truth).sum().item()
            if not training:
                probabilities = torch.sigmoid(logits.detach()).cpu()
                targets = masks.detach().cpu()
                hd95_values.extend(surface_metrics(probabilities[i, 0], targets[i, 0], threshold)["hd95"]
                                   for i in range(len(images)))
            if progress is not None:
                dice = (2 * true_positive + 1e-8) / (
                    2 * true_positive + false_positive + false_negative + 1e-8)
                progress.set_postfix(phase=phase, loss=f"{total / count:.4f}", dice=f"{dice:.4f}")
                progress.update(1)
    if count == 0:
        raise ValueError("Data loader is empty")
    dice = (2 * true_positive + 1e-8) / (
        2 * true_positive + false_positive + false_negative + 1e-8)
    iou = (true_positive + 1e-8) / (
        true_positive + false_positive + false_negative + 1e-8)
    hd95 = sum(hd95_values) / len(hd95_values) if hd95_values else None
    return total / count, dice, iou, hd95


def fit(model, train_loader, val_loader, device, epochs: int, learning_rate: float,
        weight_decay: float, patience: int, checkpoint_path: str | Path,
        amp: bool = False, amp_dtype: str = "bfloat16", accumulation_steps: int = 1,
        max_grad_norm: float | None = None, threshold: float = 0.5,
        artifact_dir: str | Path | None = None, stage_name: str = "training",
        show_progress: bool = True, deep_supervision: bool = False,
        deep_supervision_weights: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4),
        validation_prediction_fn=None) -> FitResult:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("Model has no trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    scaler_enabled = amp and device.type == "cuda" and amp_dtype == "float16"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):  # Compatibility with older supported PyTorch.
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    best_loss, best_dice, best_epoch, stale = float("inf"), -1.0, -1, 0
    best_state = None
    history = []
    progress = tqdm(total=epochs * (len(train_loader) + len(val_loader)),
                    desc=stage_name, unit="batch", disable=not show_progress, dynamic_ncols=True)
    for epoch in range(epochs):
        train_loss, train_dice, train_iou, _ = _run_epoch(model, train_loader, device, optimizer, amp=amp,
                                amp_dtype=amp_dtype, accumulation_steps=accumulation_steps,
                                max_grad_norm=max_grad_norm, scaler=scaler, threshold=threshold,
                                progress=progress, phase=f"train {epoch + 1}/{epochs}",
                                deep_supervision=deep_supervision,
                                deep_supervision_weights=deep_supervision_weights)
        val_loss, val_dice, val_iou, val_hd95 = _run_epoch(model, val_loader, device, amp=amp,
                                        amp_dtype=amp_dtype, threshold=threshold,
                                        progress=progress, phase=f"val {epoch + 1}/{epochs}",
                                        prediction_fn=validation_prediction_fn)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                        "train_dice": train_dice, "val_dice": val_dice,
                        "train_iou": train_iou, "val_iou": val_iou,
                        "val_hd95": val_hd95,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if artifact_dir is not None:
            save_training_history(history, artifact_dir)
        improved = val_dice > best_dice + 1e-8 or (
            abs(val_dice - best_dice) <= 1e-8 and val_loss < best_loss)
        if improved:
            best_loss, best_dice, best_epoch, stale = val_loss, val_dice, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    progress.close()
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "best_epoch": best_epoch, "best_val_loss": best_loss,
                "best_val_dice": best_dice, "history": history}, checkpoint)
    return FitResult(best_epoch, best_loss, best_dice, history)
