from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats
from scipy.ndimage import binary_erosion


METRIC_LABELS = {
    "dice": "Dice", "iou": "IoU", "hd95": "HD95 (pixels)", "precision": "Precision",
    "recall": "Recall", "specificity": "Specificity", "f1": "F1", "accuracy": "Accuracy",
    "asd": "ASD (pixels)",
}


def save_prediction(probability: torch.Tensor, threshold: float, probability_path: Path,
                    prediction_path: Path) -> None:
    probability = probability.detach().cpu().float()
    if not torch.isfinite(probability).all():
        raise ValueError("Probability map contains non-finite values")
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((probability.clamp(0, 1).numpy() * 65535).astype(np.uint16), mode="I;16").save(probability_path)
    Image.fromarray(((probability >= threshold).numpy() * 255).astype(np.uint8)).save(prediction_path)


def _rgb(image: torch.Tensor) -> np.ndarray:
    return (image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def _error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    output = np.full((*target.shape, 3), 245, dtype=np.uint8)
    output[target & prediction] = (46, 160, 67)       # TP: green
    output[~target & prediction] = (213, 62, 79)      # FP: red
    output[target & ~prediction] = (30, 144, 255)     # FN: blue
    return output


def _prediction_overlay(rgb: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    color = np.zeros_like(rgb); color[..., 1] = 220
    alpha = prediction[..., None].astype(np.float32) * 0.42
    return (rgb * (1 - alpha) + color * alpha).astype(np.uint8)


def _contour_overlay(rgb: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    gt_boundary = target & ~binary_erosion(target)
    pred_boundary = prediction & ~binary_erosion(prediction)
    output = rgb.copy()
    output[gt_boundary] = (0, 220, 255)       # GT: cyan
    output[pred_boundary] = (255, 40, 170)    # Prediction: magenta
    output[gt_boundary & pred_boundary] = (255, 235, 40)
    return output


def _save_figure(fig, path: Path, vector: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=320, bbox_inches="tight", facecolor="white")
    if vector:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")


def save_case_figures(image: torch.Tensor, target: torch.Tensor, probability: torch.Tensor,
                      metrics: dict[str, float], comparison_path: Path, overlay_path: Path,
                      cam: torch.Tensor | None = None, gradcam_path: Path | None = None,
                      vector: bool = False, threshold: float = 0.5) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    rgb = _rgb(image)
    truth = target.detach().cpu().numpy() >= 0.5
    prediction = probability.detach().cpu().numpy() >= threshold
    error = _error_map(truth, prediction)
    pred_overlay = _prediction_overlay(rgb, prediction)
    contour = _contour_overlay(rgb, truth, prediction)
    metric_line = (f"Dice = {metrics['dice']:.3f}   IoU = {metrics['iou']:.3f}   "
                   f"HD95 = {metrics['hd95']:.2f} px")

    figure, axes = plt.subplots(1, 5, figsize=(15, 3.35), constrained_layout=True)
    panels = [(rgb, "A  Original"), (truth, "B  Ground Truth"),
              (prediction, "C  Prediction"), (error, "D  Error Map"),
              (pred_overlay, "E  Prediction Overlay")]
    for axis, (panel, title) in zip(axes, panels):
        axis.imshow(panel, cmap="gray" if panel.ndim == 2 else None, vmin=0, vmax=1 if panel.ndim == 2 else None)
        axis.set_title(title, fontsize=9); axis.axis("off")
    axes[3].legend(handles=[Patch(color="#2ea043", label="TP"),
                            Patch(color="#d53e4f", label="FP"),
                            Patch(color="#1e90ff", label="FN")],
                   loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3,
                   frameon=False, fontsize=6, handlelength=0.8)
    figure.text(0.5, 0.01, metric_line, ha="center", fontsize=8)
    _save_figure(figure, comparison_path, vector)
    plt.close(figure)

    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(contour).save(overlay_path)
    if vector:
        contour_figure, contour_axis = plt.subplots(figsize=(5.5, 4.2), constrained_layout=True)
        contour_axis.imshow(contour); contour_axis.axis("off")
        contour_axis.legend(handles=[Line2D([0], [0], color="#00dcff", label="GT boundary"),
                                             Line2D([0], [0], color="#ff28aa", label="Prediction boundary")],
                            loc="lower center", ncol=2, frameon=False, fontsize=8)
        _save_figure(contour_figure, overlay_path.with_suffix(""), vector=True)
        plt.close(contour_figure)

    if cam is not None and gradcam_path is not None:
        cam_np = cam.detach().cpu().numpy()
        red = np.clip(1.5 * cam_np, 0, 1)
        green = np.clip(1.5 - np.abs(3 * cam_np - 1.5), 0, 1)
        blue = np.clip(1.5 * (1 - cam_np), 0, 1)
        heatmap = np.stack([red, green, blue], axis=-1)
        grad_overlay = 0.60 * (rgb / 255.0) + 0.40 * heatmap
        figure, axes = plt.subplots(1, 5, figsize=(15, 3.35), constrained_layout=True)
        panels = [(rgb, "A  Original"), (truth, "B  Ground Truth"),
                  (prediction, "C  Prediction"), (heatmap, "D  Grad-CAM"),
                  (grad_overlay, "E  Grad-CAM Overlay")]
        for axis, (panel, title) in zip(axes, panels):
            axis.imshow(panel, cmap="gray" if panel.ndim == 2 else None, vmin=0,
                        vmax=1 if panel.ndim == 2 else None)
            axis.set_title(title, fontsize=9); axis.axis("off")
        figure.text(0.5, 0.01, metric_line, ha="center", fontsize=8)
        _save_figure(figure, gradcam_path, vector)
        plt.close(figure)


def summarize_metrics(rows: list[dict[str, object]], bootstrap: bool = True,
                      iterations: int = 10000, seed: int = 42) -> list[dict[str, object]]:
    if not rows:
        raise ValueError("Cannot summarize an empty test cohort")
    rng = np.random.default_rng(seed)
    summaries = []
    for key, label in METRIC_LABELS.items():
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Metric {key} contains non-finite values")
        n = len(values); mean = float(values.mean())
        sd = float(values.std(ddof=1)) if n > 1 else 0.0
        if bootstrap and n > 1:
            sample_means = rng.choice(values, size=(iterations, n), replace=True).mean(axis=1)
            lower, upper = np.percentile(sample_means, [2.5, 97.5])
            ci_method = f"percentile bootstrap ({iterations} iterations, seed={seed})"
        elif n > 1:
            margin = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
            lower, upper = mean - margin, mean + margin
            ci_method = "Student t interval"
        else:
            lower = upper = mean; ci_method = "single observation"
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        summaries.append({
            "metric": label, "n": n, "mean": mean, "sd": sd,
            "mean_sd": f"{mean:.4f} ± {sd:.4f}", "ci95_lower": float(lower),
            "ci95_upper": float(upper), "median": float(median), "iqr": float(q3 - q1),
            "ci_method": ci_method,
        })
    return summaries


def write_metric_tables(rows: list[dict[str, object]], summaries: list[dict[str, object]],
                        test_dir: Path) -> None:
    test_dir.mkdir(parents=True, exist_ok=True)
    with (test_dir / "per_case_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (test_dir / "summary_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    headers = list(summaries[0])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in summaries:
        lines.append("| " + " | ".join(str(row[key]) for key in headers) + " |")
    (test_dir / "summary_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def representative_ids(rows: list[dict[str, object]], requested: tuple[str, ...] = ()) -> list[str]:
    ordered = sorted(rows, key=lambda row: float(row["dice"]))
    selected = [str(ordered[-1]["sample_id"]), str(ordered[(len(ordered) - 1) // 2]["sample_id"]),
                str(ordered[0]["sample_id"])]
    available = {str(row["sample_id"]) for row in rows}
    selected.extend(sample_id for sample_id in requested if sample_id in available)
    return list(dict.fromkeys(selected))


def copy_representative_figures(sample_ids: list[str], comparison_dir: Path,
                                gradcam_dir: Path, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    for sample_id in sample_ids:
        for source_dir, kind in ((comparison_dir, "comparison"), (gradcam_dir, "gradcam")):
            for suffix in (".png", ".pdf", ".svg"):
                source = source_dir / f"{sample_id}{suffix}"
                if source.is_file():
                    shutil.copy2(source, report_dir / f"{sample_id}_{kind}{suffix}")


def save_training_curves(history: list[dict[str, float]], directory: Path) -> list[str]:
    if not history:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    specifications = [
        ("training_curves", [("train_loss", "Training Loss"), ("val_loss", "Validation Loss")], "Loss"),
        ("validation_overlap", [("val_dice", "Validation Dice"), ("val_iou", "Validation IoU")], "Score"),
        ("validation_hd95", [("val_hd95", "Validation HD95")], "HD95 (pixels)"),
        ("learning_rate", [("learning_rate", "Learning Rate")], "Learning rate"),
    ]
    generated = []
    for stem, series, ylabel in specifications:
        available = [(key, label) for key, label in series if all(key in row for row in history)]
        if not available:
            continue
        fig, axis = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
        for key, label in available:
            axis.plot(epochs, [row[key] for row in history], linewidth=1.6, label=label)
        axis.set_xlabel("Epoch"); axis.set_ylabel(ylabel); axis.grid(alpha=0.18, linewidth=0.6)
        if len(available) > 1: axis.legend(frameon=False, fontsize=8)
        _save_figure(fig, directory / stem, vector=True); plt.close(fig)
        generated.append(stem)
    return generated


def write_metadata(path: Path, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
