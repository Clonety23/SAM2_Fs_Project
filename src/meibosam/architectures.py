from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class _DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Standard four-level U-Net baseline with a binary segmentation head."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32):
        super().__init__()
        if in_channels <= 0 or base_channels <= 0:
            raise ValueError("UNet channel counts must be positive")
        widths = [base_channels * (2 ** index) for index in range(5)]
        self.encoders = nn.ModuleList([
            _DoubleConv(in_channels, widths[0]),
            *[_DoubleConv(widths[index - 1], widths[index]) for index in range(1, 5)],
        ])
        self.pool = nn.MaxPool2d(2)
        self.upconvs = nn.ModuleList([
            nn.ConvTranspose2d(widths[index], widths[index - 1], 2, stride=2)
            for index in range(4, 0, -1)
        ])
        self.decoders = nn.ModuleList([
            _DoubleConv(widths[index], widths[index - 1])
            for index in range(4, 0, -1)
        ])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        skips = []
        x = images
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([skip, x], dim=1))
        return self.head(x)


class TorchvisionSegmenter(nn.Module):
    """Normalizes TorchVision's OrderedDict output to binary logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)["out"]


TORCHVISION_MODELS = {
    "fcn_resnet50",
    "deeplabv3_resnet50",
    "lraspp_mobilenet_v3_large",
}


def _official_state(path: str | Path) -> dict[str, torch.Tensor]:
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu")
    return payload.get("model", payload) if isinstance(payload, dict) else payload


def build_torchvision_segmenter(name: str, pretrained_checkpoint: str | None = None) -> nn.Module:
    try:
        from torchvision.models.segmentation import (
            deeplabv3_resnet50, fcn_resnet50, lraspp_mobilenet_v3_large,
        )
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "TorchVision segmentation models require a torchvision build matching PyTorch. "
            "Install the project with: pip install -e '.[baselines]'"
        ) from exc

    builders = {
        "fcn_resnet50": fcn_resnet50,
        "deeplabv3_resnet50": deeplabv3_resnet50,
        "lraspp_mobilenet_v3_large": lraspp_mobilenet_v3_large,
    }
    if name not in builders:
        raise ValueError(f"Unknown TorchVision model: {name}")
    builder = builders[name]
    if pretrained_checkpoint:
        kwargs = {"weights": None, "weights_backbone": None, "num_classes": 21}
        if name != "lraspp_mobilenet_v3_large":
            kwargs["aux_loss"] = True
        model = builder(**kwargs)
        model.load_state_dict(_official_state(pretrained_checkpoint), strict=True)
        if name == "lraspp_mobilenet_v3_large":
            low = model.classifier.low_classifier
            high = model.classifier.high_classifier
            model.classifier.low_classifier = nn.Conv2d(low.in_channels, 1, 1)
            model.classifier.high_classifier = nn.Conv2d(high.in_channels, 1, 1)
        else:
            final = model.classifier[-1]
            model.classifier[-1] = nn.Conv2d(final.in_channels, 1, 1)
            model.aux_classifier = None
    else:
        kwargs = {"weights": None, "weights_backbone": None, "num_classes": 1}
        if name != "lraspp_mobilenet_v3_large":
            kwargs["aux_loss"] = False
        model = builder(**kwargs)
    return TorchvisionSegmenter(model)
