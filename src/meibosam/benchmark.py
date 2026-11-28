from __future__ import annotations

import csv
import gc
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from .config import ProjectConfig
from .data import load_image, load_mask, select_samples
from .metrics import aggregate_metrics, overlap_metrics, surface_metrics
from .pipeline import Pipeline


@dataclass(frozen=True)
class BenchmarkModel:
    model_id: str
    label: str
    config: Path
    checkpoint: Path


@dataclass(frozen=True)
class BenchmarkSpec:
    output_dir: Path
    reference: str
    qualities: tuple[str, ...]
    split: str
    save_predictions: bool
    save_panels: bool
    missing_checkpoint: str
    models: tuple[BenchmarkModel, ...]

    @classmethod
    def from_yaml(cls, filename: str | Path) -> "BenchmarkSpec":
        path = Path(filename).resolve()
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        base = path.parent

        def resolve(value: str) -> Path:
            candidate = Path(value)
            return (candidate if candidate.is_absolute() else base / candidate).resolve()

        models = []
        seen = set()
        for item in raw.get("models", []):
            if item.get("enabled", True) is False:
                continue
            model_id = str(item["id"])
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
                raise ValueError(f"Invalid benchmark model id: {model_id}")
            if model_id in seen:
                raise ValueError(f"Duplicate benchmark model id: {model_id}")
            seen.add(model_id)
            models.append(BenchmarkModel(
                model_id, str(item.get("label", model_id)),
                resolve(item["config"]), resolve(item["checkpoint"]),
            ))
        if len(models) < 2:
            raise ValueError("Benchmark requires at least two enabled models")
        reference = str(raw.get("reference", models[0].model_id))
        if reference not in seen:
            raise ValueError(f"Benchmark reference is not enabled: {reference}")
        qualities = tuple(str(value).upper() for value in raw.get("qualities", ["HQ", "LQ"]))
        if not qualities or any(value not in {"HQ", "LQ"} for value in qualities):
            raise ValueError("Benchmark qualities must contain HQ and/or LQ")
        missing = str(raw.get("missing_checkpoint", "error"))
        if missing not in {"error", "skip"}:
            raise ValueError("missing_checkpoint must be error or skip")
        return cls(
            resolve(raw.get("output_dir", "benchmark_outputs")),
            reference, qualities, str(raw.get("split", "test")).lower(),
            bool(raw.get("save_predictions", True)),
            bool(raw.get("save_panels", True)),
            missing, tuple(models),
        )


def _save_mask(probability: torch.Tensor, path: Path, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = ((probability >= threshold).numpy() * 255).astype(np.uint8)
    Image.fromarray(array, mode="L").save(path)


def _panel_image(image: torch.Tensor) -> Image.Image:
    array = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _save_panel(image: torch.Tensor, target: torch.Tensor, predictions: list[tuple[str, Path]],
                output: Path, columns: int = 4, max_width: int = 512) -> None:
    items = [("Original", _panel_image(image)),
             ("Ground truth", Image.fromarray((target.numpy() * 255).astype(np.uint8), mode="L").convert("RGB"))]
    items.extend((label, Image.open(path).convert("RGB")) for label, path in predictions)
    cards = []
    for label, panel in items:
        if panel.width > max_width:
            height = round(panel.height * max_width / panel.width)
            panel = panel.resize((max_width, height), Image.Resampling.NEAREST)
        card = Image.new("RGB", (panel.width, panel.height + 34), "white")
        card.paste(panel, (0, 34))
        ImageDraw.Draw(card).text((10, 9), label, fill="black")
        cards.append(card)
    rows = (len(cards) + columns - 1) // columns
    cell_w = max(card.width for card in cards)
    cell_h = max(card.height for card in cards)
    canvas = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    for index, card in enumerate(cards):
        canvas.paste(card, ((index % columns) * cell_w, (index // columns) * cell_h))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def run_benchmark(spec_path: str | Path) -> dict[str, object]:
    spec = BenchmarkSpec.from_yaml(spec_path)
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {"reference": spec.reference, "models": {}, "skipped": []}
    expected_ids: dict[str, list[str]] = {}
    sample_sources: dict[str, list[object]] = {}
    labels = {model.model_id: model.label for model in spec.models}

    for entry in spec.models:
        if not entry.checkpoint.is_file():
            message = f"{entry.model_id}: checkpoint not found: {entry.checkpoint}"
            if spec.missing_checkpoint == "skip" and entry.model_id != spec.reference:
                results["skipped"].append(message)
                print(f"[skip] {message}")
                continue
            raise FileNotFoundError(message)
        config = ProjectConfig.from_yaml(entry.config)
        pipeline = Pipeline(config)
        model = pipeline._model(entry.checkpoint)
        model.eval()
        model_results = {}
        for quality in spec.qualities:
            samples = select_samples(pipeline.samples, quality, spec.split)
            ids = [sample.sample_id for sample in samples]
            if quality not in expected_ids:
                if not ids:
                    raise ValueError(f"No {quality}/{spec.split} samples in {entry.config}")
                expected_ids[quality] = ids
                sample_sources[quality] = samples
            elif ids != expected_ids[quality]:
                raise ValueError(
                    f"Test-set mismatch for {entry.model_id}/{quality}; all benchmark models "
                    "must use the same ordered sample IDs"
                )
            rows = []
            for sample in samples:
                probability = pipeline._predict(model, load_image(sample.image_path)).cpu()
                target = load_mask(sample.mask_path)[0]
                metrics = {
                    **overlap_metrics(probability, target, config.train.threshold),
                    **surface_metrics(probability, target, config.train.threshold),
                }
                rows.append({"sample_id": sample.sample_id, **metrics})
                if spec.save_predictions or spec.save_panels:
                    _save_mask(
                        probability,
                        spec.output_dir / "prediction_mask" / entry.model_id /
                        quality.lower() / f"{sample.sample_id}.png",
                        config.train.threshold,
                    )
            summary = aggregate_metrics([
                {key: value for key, value in row.items() if key != "sample_id"} for row in rows
            ])
            model_results[quality] = {"per_case": rows, "summary": summary}
        results["models"][entry.model_id] = {
            "label": entry.label,
            "config": str(entry.config),
            "checkpoint": str(entry.checkpoint),
            "results": model_results,
        }
        del model, pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if spec.reference not in results["models"]:
        raise RuntimeError("Reference model was not evaluated")
    summary_rows = []
    per_case_rows = []
    reference_results = results["models"][spec.reference]["results"]
    for model_id, payload in results["models"].items():
        for quality in spec.qualities:
            summary = payload["results"][quality]["summary"]
            reference_summary = reference_results[quality]["summary"]
            row = {"quality": quality, "model_id": model_id, "label": payload["label"],
                   "n": len(payload["results"][quality]["per_case"])}
            for metric in ("dice", "iou", "precision", "recall", "hd95", "asd"):
                row[f"{metric}_mean"] = summary[metric]["mean"]
                row[f"{metric}_std"] = summary[metric]["std"]
                row[f"delta_{metric}"] = summary[metric]["mean"] - reference_summary[metric]["mean"]
            summary_rows.append(row)
            reference_cases = {
                item["sample_id"]: item for item in reference_results[quality]["per_case"]
            }
            for item in payload["results"][quality]["per_case"]:
                case = {"quality": quality, "model_id": model_id, "label": payload["label"],
                        "sample_id": item["sample_id"]}
                for metric in ("dice", "iou", "precision", "recall", "hd95", "asd"):
                    case[metric] = item[metric]
                    case[f"delta_{metric}"] = item[metric] - reference_cases[item["sample_id"]][metric]
                per_case_rows.append(case)

    with (spec.output_dir / "benchmark_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (spec.output_dir / "benchmark_per_case.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_case_rows[0]))
        writer.writeheader()
        writer.writerows(per_case_rows)
    (spec.output_dir / "benchmark_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8"
    )

    if spec.save_panels:
        evaluated = [entry for entry in spec.models if entry.model_id in results["models"]]
        for quality, samples in sample_sources.items():
            for sample in samples:
                predictions = [
                    (labels[entry.model_id],
                     spec.output_dir / "prediction_mask" / entry.model_id /
                     quality.lower() / f"{sample.sample_id}.png")
                    for entry in evaluated
                ]
                _save_panel(
                    load_image(sample.image_path), load_mask(sample.mask_path)[0], predictions,
                    spec.output_dir / "comparison_panels" / quality.lower() /
                    f"{sample.sample_id}.png",
                )
    print(f"Benchmark complete: {spec.output_dir}")
    return results

