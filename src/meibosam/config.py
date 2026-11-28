from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


SAM2_CONFIGS = {
    "sam2.1_hiera_tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}
TORCHVISION_MODELS = {
    "fcn_resnet50", "deeplabv3_resnet50", "lraspp_mobilenet_v3_large",
}
BUILTIN_MODELS = {"tiny", "unet", *TORCHVISION_MODELS, *SAM2_CONFIGS}


@dataclass
class DataConfig:
    manifest: str
    image_size: tuple[int, int] = (512, 512)
    num_workers: int = 0
    augment: bool = False
    horizontal_flip_probability: float = 0.5
    vertical_flip_probability: float = 0.5
    rotate90_probability: float = 0.5
    contrast_probability: float = 0.5
    contrast_range: tuple[float, float] = (0.8, 1.3)
    gamma_probability: float = 0.3
    gamma_range: tuple[float, float] = (0.8, 1.2)
    shift_scale_rotate_probability: float = 0.0
    shift_limit: float = 0.05
    scale_limit: float = 0.10
    rotate_limit: float = 15.0
    gaussian_noise_probability: float = 0.0
    gaussian_noise_variance: tuple[float, float] = (1.0, 10.0)
    color_augmentation: bool = False
    color_jitter_probability: float = 0.2


@dataclass
class ModelConfig:
    name: str = "tiny"
    in_channels: int = 3
    base_channels: int = 32
    checkpoint: str | None = None
    factory: str | None = None
    sam2_config: str | None = None
    prompt_mode: str = "full_box"
    input_size: int = 1024
    freeze_image_encoder: bool = True
    freeze_prompt_encoder: bool = True
    decoder_type: str = "sam_mask_decoder"
    decoder_channels: int = 128
    normalization: str = "imagenet"


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    threshold: float = 0.5
    pseudo_weight: float = 0.3
    early_stopping_patience: int = 5
    amp: bool = True
    amp_dtype: str = "bfloat16"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float | None = 1.0
    show_progress: bool = True
    deep_supervision: bool = False
    deep_supervision_weights: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)


@dataclass
class VisualizationConfig:
    enabled: bool = True
    gradcam_enabled: bool = True
    gradcam_samples: int = 4
    gradcam_smooth_sigma: float = 1.0
    gradcam_percentile_low: float = 1.0
    gradcam_percentile_high: float = 99.0
    representative_sample_ids: tuple[str, ...] = ()


@dataclass
class InferenceConfig:
    mode: str = "sliding_window"
    window_size: tuple[int, int] = (512, 512)
    overlap: float = 0.25
    batch_size: int = 4
    tta_enabled: bool = True
    tta_transforms: tuple[str, ...] = ("none", "horizontal", "vertical", "both")
    bootstrap_ci: bool = True
    bootstrap_iterations: int = 10000
    bootstrap_seed: int = 42


@dataclass
class PseudoConfig:
    confidence_threshold: float = 0.9
    min_foreground_ratio: float = 0.001
    max_foreground_ratio: float = 0.7
    max_components: int = 50
    teacher_checkpoint: str | None = None


@dataclass
class ReverseValidationConfig:
    enabled: bool = True
    calibration_samples: int = 5
    calibration_split: str = "calibration"
    quality_threshold: float = 0.85


@dataclass
class MemoryRetrievalConfig:
    top_k: int = 5
    similarity: str = "cosine"


@dataclass
class MemoryStorageConfig:
    save_image_feature: bool = True
    save_mask_feature: bool = True
    save_quality_score: bool = True


@dataclass
class MemoryFusionConfig:
    enabled: bool = True
    mode: str = "attention"
    alpha: float = 0.25
    temperature: float = 0.1


@dataclass
class MemorySelfTrainingConfig:
    enabled: bool = True
    mask_alpha: float = 0.5
    loss_weight: float = 1.0


@dataclass
class MemoryConfig:
    enabled: bool = False
    bank_dir: str = "outputs/memory_bank"
    teacher_checkpoint: str | None = None
    reverse_validation: ReverseValidationConfig = field(default_factory=ReverseValidationConfig)
    retrieval: MemoryRetrievalConfig = field(default_factory=MemoryRetrievalConfig)
    storage: MemoryStorageConfig = field(default_factory=MemoryStorageConfig)
    fusion: MemoryFusionConfig = field(default_factory=MemoryFusionConfig)
    self_training: MemorySelfTrainingConfig = field(default_factory=MemorySelfTrainingConfig)


@dataclass
class AblationConfig:
    name: str = "hq_only"
    initial_checkpoint: str | None = None
    pseudo_manifest: str | None = None
    use_hq_gt: bool = True
    use_lq_fewshot_gt: bool = False
    use_pseudo_labels: bool = False
    fewshot_k: int | None = None
    hq_weight: float = 1.0
    lq_fewshot_weight: float = 1.0
    pseudo_weight: float = 0.3
    validation_quality: str = "HQ"
    validation_split: str = "val"


@dataclass
class ProjectConfig:
    seed: int = 42
    device: str = "auto"
    output_dir: str = "outputs/default"
    data: DataConfig = field(default_factory=lambda: DataConfig("data/manifest.csv"))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    pseudo: PseudoConfig = field(default_factory=PseudoConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProjectConfig":
        path = Path(path).resolve()
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data = DataConfig(**raw.get("data", {}))
        data.image_size = tuple(data.image_size)
        data.contrast_range = tuple(data.contrast_range)
        data.gamma_range = tuple(data.gamma_range)
        data.gaussian_noise_variance = tuple(data.gaussian_noise_variance)
        manifest = Path(data.manifest)
        data.manifest = str(manifest if manifest.is_absolute() else path.parent / manifest)
        inference = InferenceConfig(**raw.get("inference", {}))
        inference.window_size = tuple(inference.window_size)
        inference.tta_transforms = tuple(inference.tta_transforms)
        pseudo = PseudoConfig(**raw.get("pseudo", {}))
        memory_raw = raw.get("memory", {})
        memory = MemoryConfig(
            enabled=memory_raw.get("enabled", False),
            bank_dir=memory_raw.get("bank_dir", "outputs/memory_bank"),
            teacher_checkpoint=memory_raw.get("teacher_checkpoint"),
            reverse_validation=ReverseValidationConfig(**memory_raw.get("reverse_validation", {})),
            retrieval=MemoryRetrievalConfig(**memory_raw.get("retrieval", {})),
            storage=MemoryStorageConfig(**memory_raw.get("storage", {})),
            fusion=MemoryFusionConfig(**memory_raw.get("fusion", {})),
            self_training=MemorySelfTrainingConfig(**memory_raw.get("self_training", {})),
        )
        ablation = AblationConfig(**raw.get("ablation", {}))
        for obj, field_name in ((pseudo, "teacher_checkpoint"),
                                (memory, "teacher_checkpoint"),
                                (ablation, "initial_checkpoint"),
                                (ablation, "pseudo_manifest")):
            value = getattr(obj, field_name)
            if value:
                value_path = Path(value)
                setattr(obj, field_name, str(value_path if value_path.is_absolute() else
                                              (path.parent / value_path).resolve()))
        model = ModelConfig(**raw.get("model", {}))
        if model.checkpoint:
            checkpoint = Path(model.checkpoint)
            model.checkpoint = str(checkpoint if checkpoint.is_absolute() else
                                   (path.parent / checkpoint).resolve())
        train = TrainConfig(**raw.get("train", {}))
        train.deep_supervision_weights = tuple(train.deep_supervision_weights)
        cfg = cls(
            seed=raw.get("seed", 42), device=raw.get("device", "auto"),
            output_dir=raw.get("output_dir", "outputs/default"), data=data,
            model=model,
            train=train, inference=inference,
            pseudo=pseudo, ablation=ablation,
            memory=memory,
            visualization=VisualizationConfig(**raw.get("visualization", {})),
        )
        cfg.visualization.representative_sample_ids = tuple(
            cfg.visualization.representative_sample_ids)
        out = Path(cfg.output_dir)
        cfg.output_dir = str((out if out.is_absolute() else path.parent / out).resolve())
        bank_dir = Path(memory.bank_dir)
        memory.bank_dir = str((bank_dir if bank_dir.is_absolute() else path.parent / bank_dir).resolve())
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not 0 <= self.train.threshold <= 1:
            raise ValueError("train.threshold must be in [0, 1]")
        if not 0 <= self.inference.overlap < 1:
            raise ValueError("inference.overlap must be in [0, 1)")
        if self.inference.mode not in {"resize", "sliding_window"}:
            raise ValueError("inference.mode must be resize or sliding_window")
        if self.model.name not in BUILTIN_MODELS | {"external"}:
            raise ValueError(f"Unsupported model.name: {self.model.name}")
        if self.model.name == "external" and not self.model.factory:
            raise ValueError("model.factory is required when model.name=external")
        if self.model.in_channels <= 0 or self.model.base_channels <= 0:
            raise ValueError("model channel counts must be positive")
        if self.model.name in SAM2_CONFIGS:
            if not self.model.checkpoint:
                raise ValueError(f"model.checkpoint is required for {self.model.name}")
            if not self.model.sam2_config:
                self.model.sam2_config = SAM2_CONFIGS[self.model.name]
            if self.model.prompt_mode not in {"none", "full_box"}:
                raise ValueError("model.prompt_mode must be none or full_box")
            if self.model.decoder_type not in {"sam_mask_decoder", "medical_multiscale"}:
                raise ValueError("model.decoder_type must be sam_mask_decoder or medical_multiscale")
            if self.model.normalization not in {"imagenet", "minus_one_one"}:
                raise ValueError("model.normalization must be imagenet or minus_one_one")
            if self.inference.mode == "sliding_window" and tuple(self.inference.window_size) != (self.model.input_size, self.model.input_size):
                raise ValueError("SAM2 sliding-window size must equal model.input_size to avoid resizing")
        if self.train.gradient_accumulation_steps <= 0:
            raise ValueError("train.gradient_accumulation_steps must be positive")
        if self.train.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("train.amp_dtype must be float16 or bfloat16")
        probabilities = (
            self.data.horizontal_flip_probability, self.data.vertical_flip_probability,
            self.data.rotate90_probability, self.data.contrast_probability,
            self.data.gamma_probability,
            self.data.shift_scale_rotate_probability,
            self.data.gaussian_noise_probability,
            self.data.color_jitter_probability,
        )
        if any(not 0 <= probability <= 1 for probability in probabilities):
            raise ValueError("augmentation probabilities must be in [0, 1]")
        for name, bounds in (("contrast_range", self.data.contrast_range),
                             ("gamma_range", self.data.gamma_range),
                             ("gaussian_noise_variance", self.data.gaussian_noise_variance)):
            if len(bounds) != 2 or bounds[0] <= 0 or bounds[0] > bounds[1]:
                raise ValueError(f"data.{name} must contain two ordered positive values")
        if self.data.shift_limit < 0 or self.data.scale_limit < 0 or self.data.rotate_limit < 0:
            raise ValueError("shift/scale/rotate limits must be non-negative")
        if self.train.deep_supervision:
            if len(self.train.deep_supervision_weights) != 4:
                raise ValueError("deep_supervision_weights must contain four values")
            if any(weight <= 0 for weight in self.train.deep_supervision_weights):
                raise ValueError("deep_supervision_weights must be positive")
        if self.visualization.gradcam_samples < 0:
            raise ValueError("visualization.gradcam_samples must be non-negative")
        if not 0 <= self.visualization.gradcam_percentile_low < self.visualization.gradcam_percentile_high <= 100:
            raise ValueError("Grad-CAM percentiles must satisfy 0 <= low < high <= 100")
        if self.visualization.gradcam_smooth_sigma < 0:
            raise ValueError("visualization.gradcam_smooth_sigma must be non-negative")
        valid_tta = {"none", "horizontal", "vertical", "both"}
        if not self.inference.tta_transforms or set(self.inference.tta_transforms) - valid_tta:
            raise ValueError(f"inference.tta_transforms must contain only {sorted(valid_tta)}")
        if self.inference.bootstrap_iterations <= 0:
            raise ValueError("inference.bootstrap_iterations must be positive")
        if self.memory.reverse_validation.calibration_samples <= 0:
            raise ValueError("memory.reverse_validation.calibration_samples must be positive")
        if not 0 <= self.memory.reverse_validation.quality_threshold <= 1:
            raise ValueError("memory.reverse_validation.quality_threshold must be in [0, 1]")
        if self.memory.retrieval.top_k <= 0:
            raise ValueError("memory.retrieval.top_k must be positive")
        if self.memory.retrieval.similarity != "cosine":
            raise ValueError("memory.retrieval.similarity currently supports only cosine")
        if self.memory.fusion.mode != "attention":
            raise ValueError("memory.fusion.mode currently supports only attention")
        if not 0 <= self.memory.fusion.alpha <= 1 or self.memory.fusion.temperature <= 0:
            raise ValueError("memory fusion alpha must be in [0,1] and temperature positive")
        if not 0 <= self.memory.self_training.mask_alpha <= 1:
            raise ValueError("memory.self_training.mask_alpha must be in [0,1]")
        if self.memory.self_training.loss_weight <= 0:
            raise ValueError("memory.self_training.loss_weight must be positive")
        if not any((self.ablation.use_hq_gt, self.ablation.use_lq_fewshot_gt,
                    self.ablation.use_pseudo_labels)):
            raise ValueError("ablation must enable at least one training source")
        if self.ablation.use_pseudo_labels and not self.ablation.pseudo_manifest:
            raise ValueError("ablation.pseudo_manifest is required when pseudo labels are enabled")
        weights = (self.ablation.hq_weight, self.ablation.lq_fewshot_weight,
                   self.ablation.pseudo_weight)
        if any(weight <= 0 for weight in weights):
            raise ValueError("all ablation source weights must be positive")
        if self.ablation.fewshot_k is not None and self.ablation.fewshot_k <= 0:
            raise ValueError("ablation.fewshot_k must be positive or null")
        self.ablation.validation_quality = self.ablation.validation_quality.upper()
        self.ablation.validation_split = self.ablation.validation_split.lower()
