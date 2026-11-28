from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Weight:
    filename: str
    url: str
    description: str
    sha256_prefix: str | None = None


WEIGHTS = {
    "sam2.1_hiera_tiny": Weight(
        "sam2.1_hiera_tiny.pt",
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        "Meta SAM2.1 Hiera Tiny foundation checkpoint",
    ),
    "sam2.1_hiera_small": Weight(
        "sam2.1_hiera_small.pt",
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        "Meta SAM2.1 Hiera Small foundation checkpoint",
    ),
    "sam2.1_hiera_base_plus": Weight(
        "sam2.1_hiera_base_plus.pt",
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        "Meta SAM2.1 Hiera Base+ foundation checkpoint",
    ),
    "sam2.1_hiera_large": Weight(
        "sam2.1_hiera_large.pt",
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        "Meta SAM2.1 Hiera Large foundation checkpoint",
    ),
    "fcn_resnet50": Weight(
        "fcn_resnet50_coco-1167a1af.pth",
        "https://download.pytorch.org/models/fcn_resnet50_coco-1167a1af.pth",
        "TorchVision FCN-ResNet50 COCO/VOC initialization",
        "1167a1af",
    ),
    "deeplabv3_resnet50": Weight(
        "deeplabv3_resnet50_coco-cd0a2569.pth",
        "https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth",
        "TorchVision DeepLabV3-ResNet50 COCO/VOC initialization",
        "cd0a2569",
    ),
    "lraspp_mobilenet_v3_large": Weight(
        "lraspp_mobilenet_v3_large-d234d4ea.pth",
        "https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth",
        "TorchVision LRASPP-MobileNetV3-Large COCO/VOC initialization",
        "d234d4ea",
    ),
}


def _print_catalog() -> None:
    print("Available downloadable weights:")
    for name, weight in WEIGHTS.items():
        print(f"  {name:31s} -> checkpoints/{weight.filename}")
    print("  unet                           -> no official checkpoint; train from scratch")


def _download(name: str, output_dir: Path, force: bool) -> bool:
    weight = WEIGHTS[name]
    target = output_dir / weight.filename
    if target.is_file() and target.stat().st_size > 0 and not force:
        print(f"[skip] {name}: {target} already exists")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    print(f"[download] {name}\n  from: {weight.url}\n  to:   {target}")
    try:
        request = urllib.request.Request(weight.url, headers={"User-Agent": "MeiboSAM-weight-downloader/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response, temporary.open("wb") as handle:
            total = int(response.headers.get("Content-Length", 0))
            received = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                received += len(chunk)
                if total:
                    print(f"  {received / total:6.1%}", end="\r", flush=True)
        if temporary.stat().st_size == 0:
            raise OSError("server returned an empty file")
        if weight.sha256_prefix:
            digest = hashlib.sha256()
            with temporary.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if not digest.hexdigest().startswith(weight.sha256_prefix):
                raise OSError(
                    f"SHA256 mismatch: expected prefix {weight.sha256_prefix}, "
                    f"got {digest.hexdigest()}"
                )
        os.replace(temporary, target)
        print(f"  saved {target.stat().st_size / (1024 ** 2):.1f} MiB")
        return True
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        print(f"[failed] {name}: {exc}", file=sys.stderr)
        print("Manual download required:", file=sys.stderr)
        print(f"  URL:  {weight.url}", file=sys.stderr)
        print(f"  Save: {target.resolve()}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download official model weights into checkpoints/")
    parser.add_argument("--list", action="store_true", help="List supported weights without downloading")
    parser.add_argument("--model", action="append", choices=[*WEIGHTS, "all"],
                        help="Model to download; repeat this option or use all")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--force", action="store_true", help="Replace an existing checkpoint")
    args = parser.parse_args(argv)
    if args.list:
        _print_catalog()
        return 0
    requested = args.model or ["sam2.1_hiera_tiny"]
    names = list(WEIGHTS) if "all" in requested else list(dict.fromkeys(requested))
    output_dir = Path(args.output_dir).resolve()
    failures = [name for name in names if not _download(name, output_dir, args.force)]
    if failures:
        print(f"Could not download: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
