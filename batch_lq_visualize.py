from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from meibosam.config import ProjectConfig
from meibosam.data import load_image, load_mask, select_samples
from meibosam.metrics import overlap_metrics, surface_metrics
from meibosam.pipeline import Pipeline
from meibosam.reporting import save_case_figures, save_prediction


CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt"}
CHECKPOINT_PRIORITY = ("hq_best", "final_best", "fewshot_best", "ablation_best")


@dataclass(frozen=True)
class Experiment:
    config: Path
    checkpoint: Path
    relative_dir: Path
    config_reason: str


def select_checkpoint(directory: Path) -> Path | None:
    candidates = sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES),
        key=lambda path: path.name.lower(),
    )
    if not candidates:
        return None
    by_stem = {path.stem.lower(): path for path in candidates}
    for stem in CHECKPOINT_PRIORITY:
        if stem in by_stem:
            return by_stem[stem]
    best = [path for path in candidates if "best" in path.stem.lower()]
    return best[0] if best else candidates[0]


def _is_non_model_directory(directory: Path, outputs_root: Path) -> bool:
    parts = [part.lower() for part in directory.relative_to(outputs_root).parts]
    return any(part in {"prediction", "predictions"} or part.startswith("memory_bank")
               for part in parts)


def _one_config(configs: list[Path]) -> Path | None:
    non_examples = [path for path in configs if path.stem.lower() != "example"]
    usable = non_examples or configs
    return usable[0] if len(usable) == 1 else None


def discover_experiments(config_root: Path, outputs_root: Path,
                         fallback_config: Path | None = None,
                         strict_configs: bool = False,
                         force_config: Path | None = None) -> tuple[list[Experiment], list[str]]:
    outputs_root = outputs_root.resolve()
    mapped: dict[Path, list[Path]] = {}
    model_configs: dict[str, list[Path]] = {}
    issues: list[str] = []
    for config_path in sorted(config_root.rglob("*.yaml")):
        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict) or "data" not in raw or "model" not in raw:
                continue
            config = ProjectConfig.from_yaml(config_path)
            experiment_dir = Path(config.output_dir).resolve()
            experiment_dir.relative_to(outputs_root)
        except ValueError:
            continue
        except Exception as exc:
            issues.append(f"配置读取失败: {config_path} ({exc})")
            continue
        mapped.setdefault(experiment_dir, []).append(config_path.resolve())
        model_configs.setdefault(config.model.name.lower(), []).append(config_path.resolve())

    experiments: list[Experiment] = []
    weight_dirs = {
        path.parent.resolve()
        for path in outputs_root.rglob("*")
        if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES
    }
    fallback = fallback_config.resolve() if fallback_config else None
    forced = force_config.resolve() if force_config else None
    if forced and not forced.is_file():
        return [], [f"强制配置不存在: {forced}"]
    for directory in sorted(weight_dirs, key=str):
        if _is_non_model_directory(directory, outputs_root):
            continue
        checkpoint = select_checkpoint(directory)
        if checkpoint is None:
            continue
        config = forced
        reason = "强制使用指定配置" if forced else "精确匹配 output_dir"
        if config is None:
            config = _one_config(mapped.get(directory, []))
        if config is None and directory in mapped:
            issues.append(f"跳过配置不唯一的实验: {directory}")
            continue
        if config is None and not strict_configs:
            path_text = str(directory.relative_to(outputs_root)).lower()
            named = [candidate for model_name, candidates in model_configs.items()
                     if model_name in path_text
                     for candidate in candidates if candidate.stem.lower() != "example"]
            named = list(dict.fromkeys(named))
            if len(named) == 1:
                config, reason = named[0], "根据目录中的模型名匹配"
        if config is None and not strict_configs:
            ancestors = [(mapped_dir, _one_config(configs))
                         for mapped_dir, configs in mapped.items()
                         if mapped_dir in directory.parents]
            ancestors = [(mapped_dir, candidate) for mapped_dir, candidate in ancestors
                         if candidate is not None]
            if ancestors:
                _, config = max(ancestors, key=lambda item: len(item[0].parts))
                reason = "继承最近父实验配置"
        if config is None and not strict_configs and fallback and fallback.is_file():
            config, reason = fallback, "使用回退配置"
        if config is None:
            issues.append(f"权重目录没有可用配置，跳过: {directory}")
            continue
        experiments.append(Experiment(
            config=config, checkpoint=checkpoint.resolve(),
            relative_dir=directory.relative_to(outputs_root), config_reason=reason,
        ))
    return experiments, issues


def save_metrics(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(experiment: Experiment, destination_root: Path,
                   threshold: float | None = None) -> int:
    output_dir = destination_root / experiment.relative_dir
    config = ProjectConfig.from_yaml(experiment.config)
    config.output_dir = str(output_dir.resolve())
    if threshold is not None:
        config.train.threshold = threshold
    pipeline = Pipeline(config)
    samples = select_samples(pipeline.samples, "LQ", "test")
    if not samples:
        raise ValueError("manifest 中没有 quality=LQ 且 split=test 的病例")

    model = pipeline._model(experiment.checkpoint)
    model.eval()
    rows: list[dict[str, object]] = []
    for sample in samples:
        image = load_image(sample.image_path)
        target = load_mask(sample.mask_path)[0]
        probability = pipeline._predict(model, image).cpu()
        metrics = {
            **overlap_metrics(probability, target, config.train.threshold),
            **surface_metrics(probability, target, config.train.threshold),
        }
        rows.append({"sample_id": sample.sample_id, **metrics})
        save_prediction(
            probability, config.train.threshold,
            output_dir / "predictions" / "probability" / f"{sample.sample_id}.png",
            output_dir / "predictions" / "binary" / f"{sample.sample_id}.png",
        )
        save_case_figures(
            image, target, probability, metrics,
            output_dir / "comparisons" / sample.sample_id,
            output_dir / "overlays" / f"{sample.sample_id}_contours.png",
            threshold=config.train.threshold,
        )

    save_metrics(rows, output_dir / "per_case_metrics.csv")
    (output_dir / "inference_metadata.json").write_text(json.dumps({
        "config": str(experiment.config),
        "checkpoint": str(experiment.checkpoint),
        "config_reason": experiment.config_reason,
        "quality": "LQ",
        "split": "test",
        "case_count": len(rows),
        "threshold": config.train.threshold,
        "inference_mode": config.inference.mode,
        "window_size": list(config.inference.window_size),
        "overlap": config.inference.overlap,
        "tta_enabled": config.inference.tta_enabled,
        "tta_transforms": list(config.inference.tta_transforms),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    del model, pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Use one preferred checkpoint per experiment to visualize LQ/test cases."
    )
    parser.add_argument("--outputs", type=Path, default=project_root / "outputs")
    parser.add_argument("--configs", type=Path, default=project_root / "configs")
    parser.add_argument("--destination", type=Path,
                        default=project_root / "outputs_lq_visualizations")
    parser.add_argument("--fallback-config", type=Path,
                        default=project_root / "configs" / "formal_train.yaml",
                        help="Config used when a weight directory cannot be matched.")
    parser.add_argument("--force-config", type=Path,
                        help="Use this config for every discovered model checkpoint.")
    parser.add_argument("--strict-configs", action="store_true",
                        help="Require an exact config output_dir match; disable all fallbacks.")
    parser.add_argument("--threshold", type=float,
                        help="Override the binary-mask threshold for every experiment.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the config/checkpoint/output plan.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        raise SystemExit("--threshold 必须在 0 到 1 之间")
    experiments, issues = discover_experiments(
        args.configs, args.outputs, args.fallback_config, args.strict_configs,
        args.force_config)
    for issue in issues:
        print(f"WARNING: {issue}")
    if not experiments:
        print("没有找到同时具备配置文件和权重文件的实验。")
        return 1

    print(f"找到 {len(experiments)} 个实验：")
    for experiment in experiments:
        print(f"- {experiment.relative_dir}: {experiment.checkpoint.name} "
              f"<- {experiment.config.name} ({experiment.config_reason})")
    if args.dry_run:
        return 0

    failures: list[str] = []
    for index, experiment in enumerate(experiments, 1):
        print(f"[{index}/{len(experiments)}] 正在处理 {experiment.relative_dir}")
        try:
            count = run_experiment(
                experiment, args.destination.resolve(), args.threshold)
            print(f"  完成：{count} 个 LQ/test 病例")
        except Exception as exc:
            failures.append(f"{experiment.relative_dir}: {type(exc).__name__}: {exc}")
            print(f"  失败：{type(exc).__name__}: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "outputs_root": str(args.outputs.resolve()),
        "destination_root": str(args.destination.resolve()),
        "completed": len(experiments) - len(failures),
        "failed": failures,
    }
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果目录：{args.destination.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
