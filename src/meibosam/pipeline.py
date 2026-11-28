from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .config import ProjectConfig
from .data import SegmentationDataset, load_image, load_manifest, load_mask, select_samples
from .inference import (predict_resize, predict_resize_logits, predict_sliding_window,
                        predict_sliding_window_logits)
from .metrics import aggregate_metrics, overlap_metrics, surface_metrics
from .models import build_model
from .pseudo import score_pseudo_label
from .training import fit
from .visualization import (save_gradcam_assets, save_gradcam_panel,
                            sliding_window_gradcam)
from .reporting import (copy_representative_figures, representative_ids,
                        save_case_figures, save_prediction, save_training_curves,
                        summarize_metrics, write_metadata, write_metric_tables)
from .memory.bank import MemoryBank, MemoryItem
from .memory.reverse_validation import (image_feature, mask_feature,
                                         memory_guided_prediction,
                                         retrieve_memory_target,
                                         reverse_validate_pseudo)


class WeightedDataset(Dataset):
    def __init__(self, datasets: list[tuple[Dataset, float]]):
        self.items = [(dataset, i, weight) for dataset, weight in datasets for i in range(len(dataset))]

    def __len__(self): return len(self.items)

    def __getitem__(self, index):
        dataset, item_index, weight = self.items[index]
        item = dataset[item_index]
        item["weight"] = torch.tensor(weight)
        return item


class MemoryTargetDataset(Dataset):
    """Use retrieved reliable masks as an additional pseudo-label prior."""
    def __init__(self, dataset: Dataset, memory_bank: MemoryBank,
                 top_k: int, similarity: str, alpha: float, temperature: float):
        self.dataset = dataset
        self.memory_bank = memory_bank
        self.top_k = top_k
        self.similarity = similarity
        self.alpha = alpha
        self.temperature = temperature

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        query = image_feature(item["image"])
        retrieved = self.memory_bank.retrieve(query, self.top_k, self.similarity)
        support = [(memory.image_feature, memory.mask_feature, memory.quality_score)
                   for memory, _ in retrieved]
        if support:
            item = dict(item)
            item["mask"] = retrieve_memory_target(
                item["image"], item["mask"], support, self.alpha, self.temperature)
        return item


class Pipeline:
    def __init__(self, config: ProjectConfig):
        self.cfg = config
        self.output = Path(config.output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.samples = load_manifest(config.data.manifest)
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested by config, but this PyTorch environment has no CUDA support")
        self.device = torch.device("cuda" if config.device == "auto" and torch.cuda.is_available() else
                                   "cpu" if config.device == "auto" else config.device)
        random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
        self.memory_bank = None
        if config.memory.enabled:
            metadata = Path(config.memory.bank_dir) / "bank_metadata.json"
            if metadata.is_file():
                self.memory_bank = MemoryBank.load(config.memory.bank_dir)

    def _dataset(self, samples, training=False):
        augmentation = None
        if training and self.cfg.data.augment:
            augmentation = {
                "horizontal_flip_probability": self.cfg.data.horizontal_flip_probability,
                "vertical_flip_probability": self.cfg.data.vertical_flip_probability,
                "rotate90_probability": self.cfg.data.rotate90_probability,
                "contrast_probability": self.cfg.data.contrast_probability,
                "contrast_range": self.cfg.data.contrast_range,
                "gamma_probability": self.cfg.data.gamma_probability,
                "gamma_range": self.cfg.data.gamma_range,
                "shift_scale_rotate_probability": self.cfg.data.shift_scale_rotate_probability,
                "shift_limit": self.cfg.data.shift_limit,
                "scale_limit": self.cfg.data.scale_limit,
                "rotate_limit": self.cfg.data.rotate_limit,
                "gaussian_noise_probability": self.cfg.data.gaussian_noise_probability,
                "gaussian_noise_variance": self.cfg.data.gaussian_noise_variance,
                "color_augmentation": self.cfg.data.color_augmentation,
                "color_jitter_probability": self.cfg.data.color_jitter_probability,
            }
        if self.cfg.inference.mode == "sliding_window":
            if training:
                return SegmentationDataset(
                    samples, self.cfg.inference.window_size, "random_crop", augmentation)
            return SegmentationDataset(samples, None, "none")
        return SegmentationDataset(samples, self.cfg.data.image_size, "resize", augmentation)

    def _loader(self, samples, shuffle=False):
        ds = self._dataset(samples, training=shuffle)
        return DataLoader(ds, batch_size=self.cfg.train.batch_size, shuffle=shuffle,
                          num_workers=self.cfg.data.num_workers)

    def _validation_loader(self, samples):
        if self.cfg.inference.mode == "sliding_window":
            dataset = SegmentationDataset(samples, None, "none")
            return DataLoader(dataset, batch_size=1, shuffle=False,
                              num_workers=self.cfg.data.num_workers)
        return self._loader(samples)

    def _model(self, checkpoint: Path | None = None):
        return build_model(self.cfg.model, self.device, state_checkpoint=checkpoint)

    def _predict_base(self, model, image):
        image = image.to(self.device)
        if self.cfg.inference.mode == "resize":
            return predict_resize(model, image, self.cfg.data.image_size)
        return predict_sliding_window(model, image, self.cfg.inference.window_size,
                                      self.cfg.inference.overlap, self.cfg.inference.batch_size,
                                      self.cfg.inference.tta_enabled,
                                      self.cfg.inference.tta_transforms)

    def _apply_memory(self, image, base):
        memory = self.cfg.memory
        if (not memory.enabled or not memory.fusion.enabled or
                self.memory_bank is None or len(self.memory_bank) == 0):
            return base
        query = image_feature(image)
        retrieved = self.memory_bank.retrieve(
            query, memory.retrieval.top_k, memory.retrieval.similarity)
        support = [(item.image_feature, item.mask_feature, item.quality_score)
                   for item, _ in retrieved]
        return memory_guided_prediction(
            base, image, support, memory.fusion.alpha, memory.fusion.temperature)

    def _predict(self, model, image):
        return self._apply_memory(image, self._predict_base(model, image))

    def _predict_logits(self, model, image):
        image = image.to(self.device)
        if self.cfg.inference.mode == "resize":
            return predict_resize_logits(model, image, self.cfg.data.image_size)
        return predict_sliding_window_logits(
            model, image, self.cfg.inference.window_size, self.cfg.inference.overlap,
            self.cfg.inference.batch_size, self.cfg.inference.tta_enabled,
            self.cfg.inference.tta_transforms)

    def _fit_options(self, stage: str):
        artifact_dir = self.output / "visualizations" / stage / "training"
        return {
            "threshold": self.cfg.train.threshold,
            "artifact_dir": artifact_dir if self.cfg.visualization.enabled else None,
            "stage_name": stage,
            "show_progress": self.cfg.train.show_progress,
            "deep_supervision": self.cfg.train.deep_supervision,
            "deep_supervision_weights": self.cfg.train.deep_supervision_weights,
            "validation_prediction_fn": self._predict_logits,
        }

    def _save_explanations(self, model, samples, stage: str):
        cfg = self.cfg.visualization
        if not cfg.enabled or not cfg.gradcam_enabled or cfg.gradcam_samples == 0:
            return
        selected = list(samples)[:cfg.gradcam_samples]
        if not selected:
            return
        directory = self.output / "visualizations" / stage / "gradcam"
        records = []
        for sample in tqdm(selected, desc=f"{stage} Grad-CAM", unit="image",
                         disable=not self.cfg.train.show_progress, dynamic_ncols=True):
            image = load_image(sample.image_path).to(self.device)
            mask = load_mask(sample.mask_path)[0] if sample.mask_path else None
            _, heatmap, layer_name = sliding_window_gradcam(
                model, image, self.cfg.inference.window_size, self.cfg.inference.overlap,
                cfg.gradcam_percentile_low, cfg.gradcam_percentile_high,
                cfg.gradcam_smooth_sigma, self.cfg.train.threshold)
            probability = self._predict(model, image)
            save_gradcam_panel(image, mask, probability, heatmap,
                               directory / f"{sample.sample_id}.png", self.cfg.train.threshold)
            panels = ["image"]
            if mask is not None:
                panels.append("ground_truth")
            panels.extend(["prediction", "gradcam"])
            records.append({"sample_id": sample.sample_id, "target_layer": layer_name,
                            "original_h": image.shape[-2], "original_w": image.shape[-1],
                            "tile_size": list(self.cfg.inference.window_size),
                            "overlap": self.cfg.inference.overlap, "panels": panels})
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    def train_hq(self):
        model = self._model()
        result = fit(model, self._loader(select_samples(self.samples, "HQ", "train"), True),
                     self._validation_loader(select_samples(self.samples, "HQ", "val")), self.device,
                     self.cfg.train.epochs, self.cfg.train.learning_rate, self.cfg.train.weight_decay,
                     self.cfg.train.early_stopping_patience, self.output / "hq_best.pt",
                     self.cfg.train.amp, self.cfg.train.amp_dtype,
                     self.cfg.train.gradient_accumulation_steps, self.cfg.train.max_grad_norm,
                     **self._fit_options("hq"))
        self._write_json("hq_history.json", result.__dict__)
        self._save_explanations(model, select_samples(self.samples, "HQ", "val"), "hq")

    def train_few_shot(self):
        model = self._model(self.output / "hq_best.pt")
        train = select_samples(self.samples, "LQ", "fewshot")
        val = select_samples(self.samples, "HQ", "val")
        result = fit(model, self._loader(train, True), self._validation_loader(val), self.device,
                     self.cfg.train.epochs, self.cfg.train.learning_rate, self.cfg.train.weight_decay,
                     self.cfg.train.early_stopping_patience, self.output / "fewshot_best.pt",
                     self.cfg.train.amp, self.cfg.train.amp_dtype,
                     self.cfg.train.gradient_accumulation_steps, self.cfg.train.max_grad_norm,
                     **self._fit_options("fewshot"))
        self._write_json("fewshot_history.json", result.__dict__)
        self._save_explanations(model, val, "fewshot")

    def generate_pseudo_labels(self):
        teacher = Path(self.cfg.pseudo.teacher_checkpoint) if self.cfg.pseudo.teacher_checkpoint else self.output / "fewshot_best.pt"
        if not teacher.is_file():
            raise FileNotFoundError(f"Pseudo-label teacher checkpoint not found: {teacher}")
        model = self._model(teacher)
        model.eval(); mask_dir = self.output / "pseudo_masks"; mask_dir.mkdir(exist_ok=True)
        rows = []
        unlabeled = select_samples(self.samples, "LQ", "unlabeled")
        for sample in tqdm(unlabeled, desc="pseudo labels", unit="image",
                           disable=not self.cfg.train.show_progress, dynamic_ncols=True):
            # Build the initial pseudo-label pool without a pre-existing memory bank.
            probability = self._predict_base(model, load_image(sample.image_path)).cpu()
            d = score_pseudo_label(probability, self.cfg.train.threshold,
                                   self.cfg.pseudo.confidence_threshold,
                                   self.cfg.pseudo.min_foreground_ratio,
                                   self.cfg.pseudo.max_foreground_ratio, self.cfg.pseudo.max_components)
            mask_path = ""
            if d.accepted:
                target = mask_dir / f"{sample.sample_id}.png"
                Image.fromarray(((probability >= self.cfg.train.threshold).numpy() * 255).astype(np.uint8)).save(target)
                mask_path = str(target.resolve())
            rows.append({"sample_id": sample.sample_id, "patient_id": sample.patient_id,
                         "image_path": str(sample.image_path), "mask_path": mask_path,
                         "quality": "LQ", "split": "pseudo", **d.__dict__})
        with (self.output / "pseudo_manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys() if rows else ["sample_id"])
            writer.writeheader(); writer.writerows(rows)
        self._save_explanations(model, unlabeled, "pseudo_label")

    def memory_build(self):
        """Reverse-validate accepted pseudo labels and build a quality-aware bank."""
        if not self.cfg.memory.enabled:
            self._write_json("memory_build.json", {
                "enabled": False, "status": "skipped", "reason": "memory.enabled=false"})
            return
        calibration = select_samples(
            self.samples, "LQ", self.cfg.memory.reverse_validation.calibration_split)
        if self.cfg.memory.reverse_validation.enabled and not calibration:
            raise ValueError(
                "Memory calibration set is empty. Assign annotated LQ cases to split "
                f"'{self.cfg.memory.reverse_validation.calibration_split}' in the manifest."
            )
        calibration = calibration[:self.cfg.memory.reverse_validation.calibration_samples]
        pseudo_file = self.output / "pseudo_manifest.csv"
        if not pseudo_file.is_file():
            raise FileNotFoundError(f"Pseudo manifest not found: {pseudo_file}")
        teacher = (Path(self.cfg.memory.teacher_checkpoint)
                   if self.cfg.memory.teacher_checkpoint else
                   Path(self.cfg.pseudo.teacher_checkpoint)
                   if self.cfg.pseudo.teacher_checkpoint else
                   self.output / "fewshot_best.pt")
        model = self._model(teacher)
        model.eval()
        calibration_pairs = [(load_image(sample.image_path), load_mask(sample.mask_path)[0])
                             for sample in calibration]
        bank = MemoryBank()
        quality_rows = []
        with pseudo_file.open(encoding="utf-8-sig", newline="") as handle:
            accepted_rows = [row for row in csv.DictReader(handle)
                             if row.get("accepted", "").lower() == "true" and row.get("mask_path")]
        for row in accepted_rows:
            pseudo_image = load_image(Path(row["image_path"]))
            pseudo_mask = load_mask(Path(row["mask_path"]))[0]
            result = reverse_validate_pseudo(
                row["sample_id"], pseudo_image, pseudo_mask, calibration_pairs,
                lambda image: self._predict_base(model, image).cpu(),
                self.cfg.train.threshold,
                self.cfg.memory.reverse_validation.quality_threshold,
            )
            quality_rows.append({
                "sample_id": result.sample_id,
                "reverse_dice": result.reverse_dice,
                "accepted": result.accepted,
                "calibration_scores": json.dumps(result.calibration_scores),
            })
            if result.accepted:
                bank.add(MemoryItem(
                    sample_id=result.sample_id,
                    image_feature=image_feature(pseudo_image),
                    mask_feature=mask_feature(pseudo_mask),
                    quality_score=result.reverse_dice,
                    image_path=row.get("image_path"), mask_path=row.get("mask_path"),
                ))
        bank.save(self.cfg.memory.bank_dir, {
            "quality_threshold": self.cfg.memory.reverse_validation.quality_threshold,
            "calibration_split": self.cfg.memory.reverse_validation.calibration_split,
            "calibration_sample_ids": [sample.sample_id for sample in calibration],
        })
        quality_dir = self.output / "memory_quality"
        quality_dir.mkdir(parents=True, exist_ok=True)
        with (quality_dir / "quality_scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "reverse_dice", "accepted", "calibration_scores"])
            writer.writeheader(); writer.writerows(quality_rows)
        self._write_json("memory_build.json", {
            "enabled": True, "num_candidates": len(accepted_rows),
            "num_accepted": len(bank), "bank_dir": self.cfg.memory.bank_dir,
        })
        self.memory_bank = bank

    def self_train(self):
        pseudo_file = self.output / "pseudo_manifest.csv"
        with pseudo_file.open(encoding="utf-8-sig", newline="") as f:
            accepted = [r for r in csv.DictReader(f) if r.get("accepted", "").lower() == "true"]
        from .data import Sample
        pseudo = [Sample(r["sample_id"], r["patient_id"], Path(r["image_path"]), Path(r["mask_path"]), "LQ", "unlabeled") for r in accepted]
        datasets = [(self._dataset(select_samples(self.samples, "HQ", "train"), training=True), 1.0),
                    (self._dataset(select_samples(self.samples, "LQ", "fewshot"), training=True), 1.0)]
        if pseudo:
            pseudo_dataset = self._dataset(pseudo, training=True)
            memory_cfg = self.cfg.memory.self_training
            memory_ready = (self.cfg.memory.enabled and memory_cfg.enabled and
                            self.memory_bank is not None and len(self.memory_bank) > 0)
            if memory_ready:
                pseudo_dataset = MemoryTargetDataset(
                    pseudo_dataset, self.memory_bank, self.cfg.memory.retrieval.top_k,
                    self.cfg.memory.retrieval.similarity, memory_cfg.mask_alpha,
                    self.cfg.memory.fusion.temperature)
            pseudo_weight = self.cfg.train.pseudo_weight * (
                memory_cfg.loss_weight if memory_ready else 1.0)
            datasets.append((pseudo_dataset, pseudo_weight))
        loader = DataLoader(WeightedDataset(datasets), batch_size=self.cfg.train.batch_size, shuffle=True)
        model = self._model(self.output / "fewshot_best.pt")
        result = fit(model, loader, self._validation_loader(select_samples(self.samples, "HQ", "val")), self.device,
                     self.cfg.train.epochs, self.cfg.train.learning_rate, self.cfg.train.weight_decay,
                     self.cfg.train.early_stopping_patience, self.output / "final_best.pt",
                     self.cfg.train.amp, self.cfg.train.amp_dtype,
                     self.cfg.train.gradient_accumulation_steps, self.cfg.train.max_grad_norm,
                     **self._fit_options("self_train"))
        self._write_json("self_train_history.json", result.__dict__)
        self._save_explanations(model, select_samples(self.samples, "HQ", "val"), "self_train")

    def evaluate(self, stage: str = "final"):
        checkpoint = {"hq": "hq_best.pt", "fewshot": "fewshot_best.pt", "final": "final_best.pt"}[stage]
        self.evaluate_checkpoint(self.output / checkpoint, f"metrics_{stage}.json")

    def evaluate_checkpoint(self, checkpoint: str | Path, output_name: str):
        model = self._model(Path(checkpoint)); model.eval()
        all_results = {}
        explanation_samples = []
        for quality in ("HQ", "LQ"):
            rows = []
            test_samples = select_samples(self.samples, quality, "test")
            explanation_samples.extend(test_samples)
            for sample in tqdm(test_samples, desc=f"evaluate {quality}", unit="image",
                               disable=not self.cfg.train.show_progress, dynamic_ncols=True):
                probability = self._predict(model, load_image(sample.image_path)).cpu()
                target = load_mask(sample.mask_path)[0]
                rows.append({"sample_id": sample.sample_id,
                             **overlap_metrics(probability, target, self.cfg.train.threshold),
                             **surface_metrics(probability, target, self.cfg.train.threshold)})
            all_results[quality] = {"per_case": rows, "summary": aggregate_metrics([{k: v for k, v in r.items() if k != "sample_id"} for r in rows]) if rows else {}}
        self._write_json(output_name, all_results)
        self._save_explanations(model, explanation_samples, Path(output_name).stem)

    def generate_report(self, checkpoint: str | Path):
        """Generate the complete full-resolution test report without retraining."""
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Best-validation checkpoint not found: {checkpoint}")
        model = self._model(checkpoint); model.eval()
        test_dir = self.output / "test"
        prediction_dir = test_dir / "predictions"
        comparison_dir = test_dir / "comparisons"
        overlay_dir = test_dir / "overlays"
        individual_gradcam = self.output / "gradcam" / "individual"
        gradcam_panels = self.output / "gradcam" / "panels"
        report_figures = self.output / "report" / "figures"
        report_tables = self.output / "report" / "tables"
        rows: list[dict[str, object]] = []
        gradcam_manifest = []
        samples = [sample for quality in ("HQ", "LQ")
                   for sample in select_samples(self.samples, quality, "test")]
        for sample in tqdm(samples, desc="full-resolution report", unit="image",
                           disable=not self.cfg.train.show_progress, dynamic_ncols=True):
            image = load_image(sample.image_path).to(self.device)
            target = load_mask(sample.mask_path)[0]
            probability, coverage = predict_sliding_window(
                model, image, self.cfg.inference.window_size, self.cfg.inference.overlap,
                self.cfg.inference.batch_size, self.cfg.inference.tta_enabled,
                self.cfg.inference.tta_transforms, return_coverage=True)
            probability = self._apply_memory(image, probability)
            if probability.shape != target.shape or torch.any(coverage <= 0):
                raise RuntimeError(f"Full-resolution fusion failed for {sample.sample_id}")
            probability_path = prediction_dir / "probability" / f"{sample.sample_id}.png"
            prediction_path = prediction_dir / "binary" / f"{sample.sample_id}.png"
            save_prediction(probability, self.cfg.train.threshold, probability_path, prediction_path)
            case_metrics = {
                **overlap_metrics(probability.cpu(), target, self.cfg.train.threshold),
                **surface_metrics(probability.cpu(), target, self.cfg.train.threshold),
            }
            row = {"sample_id": sample.sample_id, "quality": sample.quality,
                   "original_h": image.shape[-2], "original_w": image.shape[-1], **case_metrics}
            rows.append(row)
            comparison_path = comparison_dir / sample.sample_id
            contour_path = overlay_dir / f"{sample.sample_id}_contours.png"
            save_case_figures(image, target, probability, case_metrics, comparison_path,
                              contour_path, vector=False, threshold=self.cfg.train.threshold)

            _, cam, layer_name = sliding_window_gradcam(
                model, image, self.cfg.inference.window_size, self.cfg.inference.overlap,
                self.cfg.visualization.gradcam_percentile_low,
                self.cfg.visualization.gradcam_percentile_high,
                self.cfg.visualization.gradcam_smooth_sigma, self.cfg.train.threshold)
            if cam.shape != target.shape or not torch.isfinite(cam).all():
                raise RuntimeError(f"Full-resolution Grad-CAM failed for {sample.sample_id}")
            assets = save_gradcam_assets(image, cam, individual_gradcam, sample.sample_id)
            save_case_figures(image, target, probability, case_metrics, comparison_path,
                              contour_path, cam, gradcam_panels / sample.sample_id, vector=True,
                              threshold=self.cfg.train.threshold)
            gradcam_manifest.append({
                "sample_id": sample.sample_id, "image_path": str(sample.image_path),
                "gt_path": str(sample.mask_path), "prediction_path": str(prediction_path.resolve()),
                "gradcam_path": assets["cam_path"], "overlay_path": assets["overlay_path"],
                "original_h": image.shape[-2], "original_w": image.shape[-1],
                "dice": case_metrics["dice"], "iou": case_metrics["iou"],
                "hd95": case_metrics["hd95"], "checkpoint_path": str(checkpoint),
                "gradcam_target_layer": layer_name,
                "tile_size": list(self.cfg.inference.window_size),
                "overlap": self.cfg.inference.overlap,
                "overlap_pixels": [round(size * self.cfg.inference.overlap)
                                   for size in self.cfg.inference.window_size],
                "stride": [max(1, int(size * (1 - self.cfg.inference.overlap)))
                           for size in self.cfg.inference.window_size],
            })

        summaries = []
        cohorts = [("all", rows)] + [
            (quality, [row for row in rows if row["quality"] == quality])
            for quality in ("HQ", "LQ") if any(row["quality"] == quality for row in rows)]
        for cohort, cohort_rows in cohorts:
            for summary in summarize_metrics(
                    cohort_rows, self.cfg.inference.bootstrap_ci,
                    self.cfg.inference.bootstrap_iterations, self.cfg.inference.bootstrap_seed):
                summaries.append({"cohort": cohort, **summary})
        write_metric_tables(rows, summaries, test_dir)
        report_tables.mkdir(parents=True, exist_ok=True)
        for name in ("per_case_metrics.csv", "summary_metrics.csv", "summary_metrics.md"):
            import shutil
            shutil.copy2(test_dir / name, report_tables / name)
        selected = representative_ids(rows, self.cfg.visualization.representative_sample_ids)
        copy_representative_figures(selected, comparison_dir, gradcam_panels, report_figures)
        (self.output / "gradcam").mkdir(parents=True, exist_ok=True)
        (self.output / "gradcam" / "manifest.json").write_text(
            json.dumps(gradcam_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        payload = torch.load(checkpoint, map_location="cpu")
        history = payload.get("history", []) if isinstance(payload, dict) else []
        generated_curves = save_training_curves(history, self.output / "training")
        metadata = {
            "checkpoint": str(checkpoint), "checkpoint_selection": "best validation Dice",
            "threshold": self.cfg.train.threshold,
            "tile_size": list(self.cfg.inference.window_size),
            "overlap": self.cfg.inference.overlap,
            "overlap_pixels": [round(size * self.cfg.inference.overlap)
                               for size in self.cfg.inference.window_size],
            "stride": [max(1, int(size * (1 - self.cfg.inference.overlap)))
                       for size in self.cfg.inference.window_size],
            "fusion": "inverse-transform TTA logits, average logits, then uniformly average overlapping tile logits",
            "tta_enabled": self.cfg.inference.tta_enabled,
            "tta_transforms": list(self.cfg.inference.tta_transforms),
            "preprocessing": "RGB [0,1]; model wrapper applies configured normalization",
            "image_enhancement": "disabled during validation/test",
            "prompt_mode": self.cfg.model.prompt_mode,
            "test_case_ids": [sample.sample_id for sample in samples],
            "metrics": "binary threshold metrics; surface distances in pixels",
            "hd95_convention": "both empty=0; exactly one empty=image diagonal penalty",
            "ci_method": summaries[0]["ci_method"],
            "visualization_palette": {
                "true_positive": "green", "false_positive": "red", "false_negative": "blue",
                "gt_boundary": "cyan", "prediction_boundary": "magenta",
            },
            "gradcam_target_layer": sorted({row["gradcam_target_layer"] for row in gradcam_manifest}),
            "gradcam_postprocessing": {
                "percentile_low": self.cfg.visualization.gradcam_percentile_low,
                "percentile_high": self.cfg.visualization.gradcam_percentile_high,
                "smooth_sigma": self.cfg.visualization.gradcam_smooth_sigma,
            },
            "representative_cases": selected, "training_curve_sets": generated_curves,
        }
        write_metadata(self.output / "evaluation_metadata.json", metadata)
        self._write_json("metrics_report.json", {"per_case": rows, "summary": summaries})
        return metadata

    def run_ablation(self):
        """Train and evaluate one explicit combination of supervision sources."""
        cfg = self.cfg.ablation
        datasets: list[tuple[Dataset, float]] = []
        source_counts: dict[str, int] = {}

        def add_source(name: str, samples, weight: float):
            if not samples:
                raise ValueError(f"Ablation source {name} is enabled but contains no samples")
            datasets.append((self._dataset(samples, training=True), weight))
            source_counts[name] = len(samples)

        if cfg.use_hq_gt:
            add_source("hq_gt", select_samples(self.samples, "HQ", "train"), cfg.hq_weight)
        if cfg.use_lq_fewshot_gt:
            fewshot = select_samples(self.samples, "LQ", "fewshot")
            if cfg.fewshot_k is not None:
                if cfg.fewshot_k > len(fewshot):
                    raise ValueError(f"fewshot_k={cfg.fewshot_k} exceeds pool size {len(fewshot)}")
                fewshot = random.Random(self.cfg.seed).sample(fewshot, cfg.fewshot_k)
            add_source("lq_fewshot_gt", fewshot, cfg.lq_fewshot_weight)
        if cfg.use_pseudo_labels:
            add_source("pseudo_labels", self._load_accepted_pseudo(Path(cfg.pseudo_manifest)),
                       cfg.pseudo_weight)

        validation = select_samples(self.samples, cfg.validation_quality, cfg.validation_split)
        if not validation:
            raise ValueError(f"Validation set is empty: {cfg.validation_quality}/{cfg.validation_split}")
        checkpoint = self.output / "ablation_best.pt"
        model = self._model(Path(cfg.initial_checkpoint) if cfg.initial_checkpoint else None)
        loader = DataLoader(WeightedDataset(datasets), batch_size=self.cfg.train.batch_size,
                            shuffle=True, num_workers=self.cfg.data.num_workers)
        result = fit(model, loader, self._validation_loader(validation), self.device,
                     self.cfg.train.epochs, self.cfg.train.learning_rate,
                     self.cfg.train.weight_decay, self.cfg.train.early_stopping_patience,
                     checkpoint, self.cfg.train.amp, self.cfg.train.amp_dtype,
                     self.cfg.train.gradient_accumulation_steps, self.cfg.train.max_grad_norm,
                     **self._fit_options("ablation"))
        self._write_json("ablation_history.json", result.__dict__)
        self._save_explanations(model, validation, "ablation")
        self._write_json("experiment_manifest.json", {
            "name": cfg.name,
            "seed": self.cfg.seed,
            "initial_checkpoint": cfg.initial_checkpoint,
            "sources": source_counts,
            "fewshot_k": cfg.fewshot_k,
            "fewshot_sample_ids": [sample.sample_id for sample in fewshot] if cfg.use_lq_fewshot_gt else [],
            "weights": {"hq_gt": cfg.hq_weight, "lq_fewshot_gt": cfg.lq_fewshot_weight,
                        "pseudo_labels": cfg.pseudo_weight},
            "inference_mode": self.cfg.inference.mode,
            "validation": f"{cfg.validation_quality}/{cfg.validation_split}",
        })
        self.evaluate_checkpoint(checkpoint, "metrics_ablation.json")

    @staticmethod
    def _load_accepted_pseudo(path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"Pseudo manifest not found: {path}")
        from .data import Sample
        with path.open(encoding="utf-8-sig", newline="") as f:
            accepted = [r for r in csv.DictReader(f)
                        if r.get("accepted", "").strip().lower() == "true"]
        return [Sample(r["sample_id"], r["patient_id"], Path(r["image_path"]),
                       Path(r["mask_path"]), "LQ", "unlabeled") for r in accepted]

    def _write_json(self, name, value):
        (self.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
