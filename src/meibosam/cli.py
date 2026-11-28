from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

from .benchmark import run_benchmark
from .config import BUILTIN_MODELS, SAM2_CONFIGS, TORCHVISION_MODELS, ProjectConfig
from .data import load_manifest
from .pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meibosam")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-manifest")
    validate.add_argument("--manifest", required=True)
    sub.add_parser("list-models")
    benchmark = sub.add_parser("benchmark")
    benchmark.add_argument("--spec", required=True)
    check = sub.add_parser("check-environment")
    check.add_argument("--config", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--stage", required=True, choices=["hq_train", "zero_shot", "few_shot", "pseudo_label", "memory_build", "self_train", "evaluate", "gradcam", "report", "ablation"])
    run.add_argument("--model-stage", choices=["hq", "fewshot", "final"], default="final")
    run.add_argument("--checkpoint", help="Explicit best-validation checkpoint for evaluation/reporting")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-manifest":
        samples = load_manifest(args.manifest)
        print(f"Manifest valid: {len(samples)} samples")
        return 0
    if args.command == "list-models":
        print("\n".join(sorted(BUILTIN_MODELS | {"external"})))
        return 0
    if args.command == "benchmark":
        run_benchmark(args.spec)
        return 0
    if args.command == "check-environment":
        cfg = ProjectConfig.from_yaml(args.config)
        is_sam2 = cfg.model.name in SAM2_CONFIGS
        is_torchvision = cfg.model.name in TORCHVISION_MODELS
        checks = {
            "model": cfg.model.name,
            "python_gte_3_10": sys.version_info >= (3, 10),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "sam2_installed": importlib.util.find_spec("sam2") is not None,
            "torchvision_installed": importlib.util.find_spec("torchvision") is not None,
            "pretrained_checkpoint": not cfg.model.checkpoint or Path(cfg.model.checkpoint).is_file(),
            "sliding_without_resize": not is_sam2 or cfg.inference.mode != "sliding_window" or
                                      tuple(cfg.inference.window_size) == (cfg.model.input_size, cfg.model.input_size),
        }
        print(json.dumps(checks, indent=2))
        required = [checks["python_gte_3_10"], checks["cuda_available"],
                    checks["pretrained_checkpoint"], checks["sliding_without_resize"]]
        if is_sam2:
            required.append(checks["sam2_installed"])
        if is_torchvision:
            required.append(checks["torchvision_installed"])
        return 0 if all(required) else 1
    pipeline = Pipeline(ProjectConfig.from_yaml(args.config))
    if args.stage == "hq_train": pipeline.train_hq()
    elif args.stage == "zero_shot": pipeline.evaluate("hq")
    elif args.stage == "few_shot": pipeline.train_few_shot()
    elif args.stage == "pseudo_label": pipeline.generate_pseudo_labels()
    elif args.stage == "memory_build": pipeline.memory_build()
    elif args.stage == "self_train": pipeline.self_train()
    elif args.stage == "evaluate":
        if args.checkpoint:
            pipeline.evaluate_checkpoint(args.checkpoint, "metrics_external.json")
        else:
            pipeline.evaluate(args.model_stage)
    elif args.stage in {"gradcam", "report"}:
        checkpoint = (Path(args.checkpoint) if args.checkpoint else
                      pipeline.output / {"hq": "hq_best.pt", "fewshot": "fewshot_best.pt",
                                         "final": "final_best.pt"}[args.model_stage])
        pipeline.generate_report(checkpoint)
    elif args.stage == "ablation": pipeline.run_ablation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
