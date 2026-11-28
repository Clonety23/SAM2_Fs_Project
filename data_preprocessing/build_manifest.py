from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_SUFFIXES = ("_mask", "-mask", "_label", "-label", "_seg", "-seg")


@dataclass(frozen=True)
class Pair:
    stem: str
    image_path: Path
    mask_path: Path | None
    quality: str
    patient_id: str


def normalized_stem(path: Path, is_mask: bool = False) -> str:
    stem = path.stem
    if is_mask:
        lower = stem.lower()
        for suffix in MASK_SUFFIXES:
            if lower.endswith(suffix):
                return stem[:-len(suffix)]
    return stem


def index_files(directory: Path, is_mask: bool = False) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        key = normalized_stem(path, is_mask).casefold()
        if key in result:
            raise ValueError(f"Duplicate normalized name {key!r}: {result[key]} and {path}")
        result[key] = path.resolve()
    if not result:
        raise ValueError(f"No supported image files found in {directory}")
    return result


def patient_id_from_stem(stem: str, pattern: str | None) -> str:
    if pattern is None:
        return stem
    match = re.search(pattern, stem)
    if not match:
        raise ValueError(f"patient-id regex did not match {stem!r}")
    value = match.group(1) if match.lastindex else match.group(0)
    if not value:
        raise ValueError(f"patient-id regex produced an empty ID for {stem!r}")
    return value


def pair_quality(image_dir: Path, mask_dir: Path, quality: str,
                 patient_pattern: str | None, orphan_policy: str,
                 allow_missing_masks: bool = False) -> tuple[list[Pair], dict[str, list[str]]]:
    images = index_files(image_dir)
    masks = index_files(mask_dir, is_mask=True)
    missing_masks = sorted(set(images) - set(masks))
    orphan_masks = sorted(set(masks) - set(images))
    report = {"images_without_masks": missing_masks, "masks_without_images": orphan_masks}
    if missing_masks and not allow_missing_masks:
        raise ValueError(f"{quality}: {len(missing_masks)} images have no mask: {missing_masks[:10]}")
    if missing_masks and allow_missing_masks:
        print(f"WARNING: {quality}: {len(missing_masks)} images have no mask; assigning them to unlabeled", file=sys.stderr)
    if orphan_masks and orphan_policy == "error":
        raise ValueError(f"{quality}: {len(orphan_masks)} masks have no image: {orphan_masks[:10]}")
    if orphan_masks and orphan_policy == "warn":
        print(f"WARNING: {quality}: ignoring {len(orphan_masks)} masks without images", file=sys.stderr)
    pairs = []
    for key, image in images.items():
        stem = normalized_stem(image)
        pairs.append(Pair(stem, image, masks.get(key), quality,
                          patient_id_from_stem(stem, patient_pattern)))
    return pairs, report


def verify_pairs(pairs: list[Pair]) -> dict[str, object]:
    empty_masks = []
    checked_pairs = 0
    for pair in pairs:
        if pair.mask_path is None:
            continue
        checked_pairs += 1
        with Image.open(pair.image_path) as image, Image.open(pair.mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(f"Size mismatch for {pair.stem}: image={image.size}, mask={mask.size}")
            extrema = mask.convert("L").getextrema()
            if extrema == (0, 0):
                empty_masks.append(pair.stem)
    return {"checked_pairs": checked_pairs, "empty_masks": empty_masks}


def split_grouped(pairs: list[Pair], targets: list[tuple[str, int]], seed: int) -> dict[str, str]:
    grouped: dict[str, list[Pair]] = {}
    for pair in pairs:
        grouped.setdefault(pair.patient_id, []).append(pair)
    patient_ids = sorted(grouped)
    random.Random(seed).shuffle(patient_ids)
    assignment: dict[str, str] = {}
    cursor = 0
    for split, target_samples in targets[:-1]:
        assigned = 0
        while cursor < len(patient_ids) and assigned < target_samples:
            patient = patient_ids[cursor]
            assignment[patient] = split
            assigned += len(grouped[patient])
            cursor += 1
    final_split = targets[-1][0]
    for patient in patient_ids[cursor:]:
        assignment[patient] = final_split
    return assignment


def relative_path(path: Path, manifest: Path) -> str:
    return Path(os.path.relpath(path, manifest.parent)).as_posix()


def build_manifest(args: argparse.Namespace) -> dict[str, object]:
    hq, hq_pairing = pair_quality(args.hq_images, args.hq_masks, "HQ",
                                  args.patient_id_regex, args.orphan_policy)
    lq, lq_pairing = pair_quality(args.lq_images, args.lq_masks, "LQ",
                                  args.patient_id_regex, args.orphan_policy,
                                  allow_missing_masks=True)
    hq_patients = {pair.patient_id for pair in hq}
    lq_patients = {pair.patient_id for pair in lq}
    overlap = sorted(hq_patients & lq_patients)
    if overlap:
        raise ValueError("Patient IDs occur in both HQ and LQ directories; provide a correct "
                         f"--patient-id-regex or reorganize data. Examples: {overlap[:10]}")

    hq_test = round(len(hq) * args.hq_test_ratio)
    hq_val = round(len(hq) * args.hq_val_ratio)
    if hq_test + hq_val >= len(hq):
        raise ValueError("HQ validation and test sizes leave no training samples")
    lq_labeled = [pair for pair in lq if pair.mask_path is not None]
    lq_unpaired = [pair for pair in lq if pair.mask_path is None]
    lq_test = (args.lq_test_count if args.lq_test_count is not None
               else round(len(lq_labeled) * args.lq_test_ratio))
    if lq_test + args.lq_fewshot_count + args.lq_calibration_count > len(lq_labeled):
        raise ValueError(
            "LQ test, calibration and few-shot sizes cannot exceed the number of "
            f"paired LQ samples ({len(lq_labeled)})"
        )

    hq_assignment = split_grouped(hq, [("test", hq_test), ("val", hq_val), ("train", len(hq))], args.seed)
    lq_assignment = split_grouped(
        lq_labeled,
        [("test", lq_test), ("calibration", args.lq_calibration_count),
         ("fewshot", args.lq_fewshot_count), ("unlabeled", len(lq_labeled))],
        args.seed + 1,
    )
    rows = []
    selected: dict[str, list[str]] = {}
    for pair in hq + lq:
        if pair.quality == "HQ":
            split = hq_assignment[pair.patient_id]
        elif pair.mask_path is None:
            split = "unlabeled"
        else:
            split = lq_assignment[pair.patient_id]
        sample_id = f"{pair.quality.lower()}_{pair.stem}"
        mask_path = "" if split == "unlabeled" else relative_path(pair.mask_path, args.output)
        rows.append({"sample_id": sample_id, "patient_id": pair.patient_id,
                     "image_path": relative_path(pair.image_path, args.output),
                     "mask_path": mask_path, "quality": pair.quality, "split": split})
        selected.setdefault(split, []).append(sample_id)
    rows.sort(key=lambda row: (row["quality"], row["split"], row["sample_id"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "patient_id", "image_path",
                                                    "mask_path", "quality", "split"])
        writer.writeheader()
        writer.writerows(rows)
    verification = verify_pairs(hq + lq) if args.verify_images else {"checked_pairs": 0, "empty_masks": []}
    summary = {
        "manifest": str(args.output.resolve()), "seed": args.seed,
        "patient_id_strategy": args.patient_id_regex or "filename_stem",
        "counts": dict(sorted(Counter((row["quality"], row["split"]) for row in rows).items())),
        "pairing": {"HQ": hq_pairing, "LQ": lq_pairing}, "verification": verification,
        "selected_sample_ids": selected,
        "warning": "patient_id defaults to filename stem; replace with a regex if multiple files belong to one patient",
    }
    # JSON cannot encode tuple dictionary keys.
    summary["counts"] = {f"{quality}/{split}": count for (quality, split), count in
                         Counter((row["quality"], row["split"]) for row in rows).items()}
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a leak-resistant MeiboSAM manifest CSV")
    parser.add_argument("--hq-images", type=Path, required=True)
    parser.add_argument("--hq-masks", type=Path, required=True)
    parser.add_argument("--lq-images", type=Path, required=True)
    parser.add_argument("--lq-masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hq-val-ratio", type=float, default=0.10)
    parser.add_argument("--hq-test-ratio", type=float, default=0.20)
    parser.add_argument("--lq-test-ratio", type=float, default=0.20)
    parser.add_argument("--lq-test-count", type=int)
    parser.add_argument("--lq-fewshot-count", type=int, default=20)
    parser.add_argument("--lq-calibration-count", type=int, default=5,
                        help="Number of paired LQ samples reserved for memory reverse validation")
    parser.add_argument("--patient-id-regex", help="Regex; first capture group becomes patient_id")
    parser.add_argument("--orphan-policy", choices=("warn", "error", "ignore"), default="warn")
    parser.add_argument("--verify-images", action="store_true",
                        help="Open every image/mask, check matching dimensions and report empty masks")
    args = parser.parse_args(argv)
    for name in ("hq_val_ratio", "hq_test_ratio", "lq_test_ratio"):
        if not 0 <= getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1)")
    if (args.lq_fewshot_count <= 0 or args.lq_calibration_count <= 0 or
            (args.lq_test_count is not None and args.lq_test_count <= 0)):
        parser.error("LQ test, calibration and few-shot counts must be positive")
    args.output = args.output.resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    summary = build_manifest(parse_args(argv))
    print(json.dumps({"manifest": summary["manifest"], "counts": summary["counts"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
