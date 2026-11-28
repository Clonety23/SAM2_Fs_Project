from __future__ import annotations

import importlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .architectures import TORCHVISION_MODELS, UNet, build_torchvision_segmenter
from .config import ModelConfig


SAM2_MODELS = {
    "sam2.1_hiera_tiny",
    "sam2.1_hiera_small",
    "sam2.1_hiera_base_plus",
    "sam2.1_hiera_large",
}


class DecoderBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(32, channels)
        while channels % groups:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels), nn.GELU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.block(value)


class MedicalMultiScaleDecoder(nn.Module):
    """SAM2 top-down feature fusion with four distinct deeply supervised scales."""

    def __init__(self, decoder_channels: int = 128):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.LazyConv2d(decoder_channels, 1) for _ in range(3)
        ])
        self.refinements = nn.ModuleList([DecoderBlock(decoder_channels) for _ in range(3)])
        self.final_refinement = DecoderBlock(decoder_channels)
        self.heads = nn.ModuleList([nn.Conv2d(decoder_channels, 1, 1) for _ in range(4)])

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]):
        if len(features) < 3:
            raise ValueError(f"Medical decoder requires at least three feature levels, got {len(features)}")
        features = features[-3:]  # high spatial resolution -> low spatial resolution
        fused = self.refinements[0](self.projections[2](features[2]))
        outputs = [self.heads[0](fused)]
        for stage, feature_index in enumerate((1, 0), start=1):
            lateral = self.projections[feature_index](features[feature_index])
            fused = F.interpolate(fused, lateral.shape[-2:], mode="bilinear", align_corners=False)
            fused = self.refinements[stage](fused + lateral)
            outputs.append(self.heads[stage](fused))
        fine_size = (min(output_size[0], fused.shape[-2] * 2),
                     min(output_size[1], fused.shape[-1] * 2))
        fused = F.interpolate(fused, fine_size, mode="bilinear", align_corners=False)
        fused = self.final_refinement(fused)
        outputs.append(self.heads[3](fused))
        outputs = [F.interpolate(value, output_size, mode="bilinear", align_corners=False)
                   for value in outputs]
        return {"logits": outputs[-1], "deep_supervision": outputs}


class TinySegmenter(nn.Module):
    """Small fully-convolutional model for pipeline tests, not a scientific baseline."""
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class SAM2SemanticSegmenter(nn.Module):
    """Differentiable binary semantic-segmentation head over official SAM2.1."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        try:
            from sam2.build_sam import build_sam2
        except ImportError as exc:
            raise RuntimeError(
                "Official SAM2 is not installed. Install facebookresearch/sam2 in a "
                "Python >=3.10 CUDA environment before formal training."
            ) from exc
        checkpoint = Path(config.checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM2 foundation checkpoint not found: {checkpoint}")
        self.sam = build_sam2(
            config.sam2_config, str(checkpoint), device="cpu", mode="train",
            apply_postprocessing=False,
        )
        self.input_size = config.input_size
        self.prompt_mode = config.prompt_mode
        if config.normalization == "minus_one_one":
            mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        else:
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        self.register_buffer("pixel_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.decoder_type = config.decoder_type
        if self.decoder_type == "medical_multiscale":
            self.sam.requires_grad_(False)
            self.sam.image_encoder.requires_grad_(not config.freeze_image_encoder)
            self.medical_decoder = MedicalMultiScaleDecoder(config.decoder_channels)
        else:
            if config.freeze_image_encoder:
                self.sam.image_encoder.requires_grad_(False)
            if config.freeze_prompt_encoder:
                self.sam.sam_prompt_encoder.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(
                f"SAM2 expects an unresized {self.input_size}x{self.input_size} patch, "
                f"got {tuple(images.shape[-2:])}"
            )
        images = (images - self.pixel_mean) / self.pixel_std
        backbone_out = self.sam.forward_image(images)
        _, vision_feats, _, feat_sizes = self.sam._prepare_backbone_features(backbone_out)
        if self.sam.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.sam.no_mem_embed
        batch_size = images.shape[0]
        feats = [
            feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]

        if self.decoder_type == "medical_multiscale":
            return self.medical_decoder(feats, images.shape[-2:])

        points = None
        if self.prompt_mode == "full_box":
            coords = images.new_tensor([[0, 0], [self.input_size - 1, self.input_size - 1]])
            coords = coords[None].expand(batch_size, -1, -1)
            labels = torch.tensor([[2, 3]], dtype=torch.int, device=images.device).expand(batch_size, -1)
            points = (coords, labels)
        sparse, dense = self.sam.sam_prompt_encoder(points=points, boxes=None, masks=None)
        if sparse.shape[0] == 1 and batch_size > 1:
            sparse = sparse.expand(batch_size, -1, -1)
        if dense.shape[0] == 1 and batch_size > 1:
            dense = dense.expand(batch_size, -1, -1, -1)
        low_res_masks, _, _, _ = self.sam.sam_mask_decoder(
            image_embeddings=feats[-1],
            image_pe=self.sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=feats[:-1],
        )
        return F.interpolate(low_res_masks, images.shape[-2:], mode="bilinear", align_corners=False)

    @torch.no_grad()
    def materialize_medical_decoder(self, device: torch.device) -> None:
        """Infer heterogeneous SAM2 feature channels before optimizer construction."""
        if self.decoder_type != "medical_multiscale":
            return
        was_training = self.training
        self.eval()
        self(torch.zeros(1, 3, self.input_size, self.input_size, device=device))
        self.train(was_training)


def _load_factory(dotted_path: str):
    module_name, separator, attr = dotted_path.partition(":")
    if not separator:
        module_name, _, attr = dotted_path.rpartition(".")
    if not module_name or not attr:
        raise ValueError("factory must look like package.module:function")
    return getattr(importlib.import_module(module_name), attr)


def _load_state(model: nn.Module, checkpoint: Path) -> None:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu")
    state = payload.get("model", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state)


def build_model(config: ModelConfig, device: torch.device,
                state_checkpoint: str | Path | None = None) -> nn.Module:
    if config.name == "tiny":
        model = TinySegmenter(config.in_channels)
    elif config.name == "unet":
        model = UNet(config.in_channels, config.base_channels)
    elif config.name in TORCHVISION_MODELS:
        if config.in_channels != 3:
            raise ValueError("TorchVision pretrained segmentation models require in_channels=3")
        pretrained = config.checkpoint if state_checkpoint is None else None
        model = build_torchvision_segmenter(config.name, pretrained)
    elif config.name in SAM2_MODELS:
        model = SAM2SemanticSegmenter(config)
    elif config.name == "external":
        model = _load_factory(config.factory)(config)
        if not isinstance(model, nn.Module):
            raise TypeError("external model factory must return torch.nn.Module")
    else:
        raise ValueError(f"Unknown model: {config.name}")
    if state_checkpoint:
        _load_state(model, Path(state_checkpoint))
    elif config.checkpoint and config.name not in SAM2_MODELS | TORCHVISION_MODELS:
        _load_state(model, Path(config.checkpoint))
    model = model.to(device)
    if isinstance(model, SAM2SemanticSegmenter) and not state_checkpoint:
        model.materialize_medical_decoder(device)
    return model


def extract_logits(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        logits = output
    elif isinstance(output, dict) and "logits" in output:
        logits = output["logits"]
    else:
        raise TypeError("Model must return a tensor or {'logits': tensor}")
    if logits.ndim == 3:
        logits = logits[:, None]
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError(f"Expected logits [B,1,H,W], got {tuple(logits.shape)}")
    return logits
