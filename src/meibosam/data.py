from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import reflect_pad_to

VALID_QUALITY = {"HQ", "LQ"}
VALID_SPLITS = {"train", "val", "test", "fewshot", "calibration", "unlabeled"}


@dataclass(frozen=True)
class Sample:
    sample_id: str
    patient_id: str
    image_path: Path
    mask_path: Path | None
    quality: str
    split: str


def load_manifest(path: str | Path, validate: bool = True) -> list[Sample]:
    manifest = Path(path).resolve()
    required = {"sample_id", "patient_id", "image_path", "mask_path", "quality", "split"}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        samples = []
        for row in reader:
            def resolve(value: str) -> Path:
                p = Path(value)
                return p if p.is_absolute() else (manifest.parent / p).resolve()
            samples.append(Sample(
                row["sample_id"].strip(), row["patient_id"].strip(),
                resolve(row["image_path"].strip()),
                resolve(row["mask_path"].strip()) if row["mask_path"].strip() else None,
                row["quality"].strip().upper(), row["split"].strip().lower(),
            ))
    if validate:
        validate_manifest(samples)
    return samples


def validate_manifest(samples: Iterable[Sample], check_files: bool = True) -> None:
    samples = list(samples)
    if not samples:
        raise ValueError("Manifest contains no samples")
    ids: set[str] = set()
    patient_splits: dict[str, set[str]] = {}
    errors: list[str] = []
    for sample in samples:
        if not sample.sample_id or sample.sample_id in ids:
            errors.append(f"duplicate/empty sample_id: {sample.sample_id!r}")
        ids.add(sample.sample_id)
        if not sample.patient_id:
            errors.append(f"{sample.sample_id}: empty patient_id")
        patient_splits.setdefault(sample.patient_id, set()).add(sample.split)
        if sample.quality not in VALID_QUALITY:
            errors.append(f"{sample.sample_id}: invalid quality {sample.quality}")
        if sample.split not in VALID_SPLITS:
            errors.append(f"{sample.sample_id}: invalid split {sample.split}")
        if sample.split != "unlabeled" and sample.mask_path is None:
            errors.append(f"{sample.sample_id}: split {sample.split} requires a mask")
        if check_files and not sample.image_path.is_file():
            errors.append(f"{sample.sample_id}: image not found: {sample.image_path}")
        if check_files and sample.mask_path is not None and not sample.mask_path.is_file():
            errors.append(f"{sample.sample_id}: mask not found: {sample.mask_path}")
    for patient, splits in patient_splits.items():
        if len(splits) > 1:
            errors.append(f"patient leakage: {patient} occurs in {sorted(splits)}")
    if errors:
        raise ValueError("Invalid manifest:\n- " + "\n- ".join(errors))


def select_samples(samples: Iterable[Sample], quality: str | None = None,
                   split: str | None = None) -> list[Sample]:
    return [s for s in samples if (quality is None or s.quality == quality.upper())
            and (split is None or s.split == split.lower())]


def load_image(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_mask(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return torch.from_numpy((arr > 0).astype(np.float32))[None]


class SegmentationDataset(Dataset):
    def __init__(self, samples: list[Sample], size: tuple[int, int] | None = None,
                 transform_mode: str = "resize", augmentation: dict | None = None):
        self.samples = samples
        self.size = size
        self.transform_mode = transform_mode
        self.augmentation = augmentation
        if transform_mode not in {"resize", "random_crop", "center_crop", "none"}:
            raise ValueError(f"Unknown transform_mode: {transform_mode}")

    @staticmethod
    def _crop_without_resize(image: torch.Tensor, mask: torch.Tensor | None,
                             size: tuple[int, int], random_crop: bool):
        import torch.nn.functional as F
        target_h, target_w = size
        h, w = image.shape[-2:]
        pad_h, pad_w = max(0, target_h - h), max(0, target_w - w)
        if pad_h or pad_w:
            image = reflect_pad_to(image, target_h, target_w)
            if mask is not None:
                mask = F.pad(mask, (0, pad_w, 0, pad_h), mode="constant", value=0)
            h, w = image.shape[-2:]
        if random_crop:
            top = int(torch.randint(0, h - target_h + 1, ()).item())
            left = int(torch.randint(0, w - target_w + 1, ()).item())
        else:
            top, left = (h - target_h) // 2, (w - target_w) // 2
        image = image[:, top:top + target_h, left:left + target_w]
        mask = mask[:, top:top + target_h, left:left + target_w] if mask is not None else None
        return image, mask

    def _augment(self, image: torch.Tensor, mask: torch.Tensor | None):
        import torch.nn.functional as F
        cfg = self.augmentation
        if not cfg:
            return image, mask
        if torch.rand(()) < cfg["horizontal_flip_probability"]:
            image = torch.flip(image, (-1,))
            mask = torch.flip(mask, (-1,)) if mask is not None else None
        if torch.rand(()) < cfg["vertical_flip_probability"]:
            image = torch.flip(image, (-2,))
            mask = torch.flip(mask, (-2,)) if mask is not None else None
        if torch.rand(()) < cfg["rotate90_probability"]:
            # A 90/270-degree turn swaps H/W, so rectangular batches use 180 degrees.
            k = (int(torch.randint(1, 4, ()).item()) if image.shape[-2] == image.shape[-1]
                 else 2)
            image = torch.rot90(image, k, (-2, -1))
            mask = torch.rot90(mask, k, (-2, -1)) if mask is not None else None
        if torch.rand(()) < cfg["shift_scale_rotate_probability"]:
            import math
            angle = float(torch.empty(()).uniform_(-cfg["rotate_limit"], cfg["rotate_limit"]).item())
            scale = 1.0 + float(torch.empty(()).uniform_(-cfg["scale_limit"], cfg["scale_limit"]).item())
            shift_x = float(torch.empty(()).uniform_(-cfg["shift_limit"], cfg["shift_limit"]).item()) * 2
            shift_y = float(torch.empty(()).uniform_(-cfg["shift_limit"], cfg["shift_limit"]).item()) * 2
            radians = math.radians(angle)
            cosine, sine = math.cos(radians) / scale, math.sin(radians) / scale
            theta = image.new_tensor([[cosine, -sine, shift_x],
                                      [sine, cosine, shift_y]])[None]
            grid = F.affine_grid(theta, image[None].shape, align_corners=False)
            image = F.grid_sample(image[None], grid, mode="bilinear", padding_mode="reflection",
                                  align_corners=False)[0]
            if mask is not None:
                mask = F.grid_sample(mask[None], grid, mode="nearest", padding_mode="zeros",
                                     align_corners=False)[0]
        if torch.rand(()) < cfg["contrast_probability"]:
            low, high = cfg["contrast_range"]
            factor = float(torch.empty(()).uniform_(low, high).item())
            mean = image.mean(dim=(-2, -1), keepdim=True)
            image = (mean + factor * (image - mean)).clamp(0, 1)
        if torch.rand(()) < cfg["gamma_probability"]:
            low, high = cfg["gamma_range"]
            gamma = float(torch.empty(()).uniform_(low, high).item())
            image = image.clamp_min(1e-6).pow(gamma).clamp(0, 1)
        if torch.rand(()) < cfg["gaussian_noise_probability"]:
            low, high = cfg["gaussian_noise_variance"]
            variance = float(torch.empty(()).uniform_(low, high).item())
            image = (image + torch.randn_like(image) * (variance ** 0.5 / 255.0)).clamp(0, 1)
        if cfg["color_augmentation"] and torch.rand(()) < cfg["color_jitter_probability"]:
            brightness = float(torch.empty(()).uniform_(0.8, 1.2).item())
            contrast = float(torch.empty(()).uniform_(0.8, 1.2).item())
            saturation = float(torch.empty(()).uniform_(0.8, 1.2).item())
            image = (image * brightness).clamp(0, 1)
            mean = image.mean(dim=(-2, -1), keepdim=True)
            image = (mean + contrast * (image - mean)).clamp(0, 1)
            gray = image.mean(dim=0, keepdim=True)
            image = (gray + saturation * (image - gray)).clamp(0, 1)
        return image.contiguous(), mask.contiguous() if mask is not None else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        import torch.nn.functional as F
        sample = self.samples[index]
        image = load_image(sample.image_path)
        mask = load_mask(sample.mask_path) if sample.mask_path else None
        original_size = tuple(image.shape[-2:])
        if self.size and self.transform_mode == "resize":
            image = F.interpolate(image[None], self.size, mode="bilinear", align_corners=False)[0]
            if mask is not None:
                mask = F.interpolate(mask[None], self.size, mode="nearest")[0]
        elif self.size and self.transform_mode in {"random_crop", "center_crop"}:
            image, mask = self._crop_without_resize(
                image, mask, self.size, self.transform_mode == "random_crop")
        image, mask = self._augment(image, mask)
        return {"image": image, "mask": mask, "sample_id": sample.sample_id,
                "patient_id": sample.patient_id, "original_size": original_size}
