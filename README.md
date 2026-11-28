# MeiboSAM

数据目录尚未整理为 CSV 时，可先运行 [data_preprocessing/build_manifest.py](data_preprocessing/build_manifest.py)。详细参数和患者 ID 提取方式见 [数据预处理说明](data_preprocessing/README.md)。

## 仓库范围

本仓库仅包含实验代码、配置和使用说明。原始医学影像、患者级 manifest、训练权重、checkpoint 与运行输出不纳入版本控制；复现实验时请在本地准备这些文件。请勿将含患者标识或本机绝对路径的数据清单提交到公共仓库。

面向高/低质量睑板腺影像的可扩展分割工程骨架，对应论文中的完整实验链：

1. HQ 像素级监督训练；
2. 原图 resize 或重叠滑动窗口推理；
3. HQ→LQ zero-shot 评估；
4. K-shot 低质量域适配；
5. LQ 未标注集伪标签生成与筛选；
6. HQ GT、LQ GT 与伪标签加权自训练；
7. HQ-Test / LQ-Test 独立评估。

## 数据契约

所有样本登记在一个 CSV manifest 中，每行是一幅图像：

```csv
sample_id,patient_id,image_path,mask_path,quality,split
h001,p001,data/images/h001.png,data/masks/h001.png,HQ,train
h002,p002,data/images/h002.png,data/masks/h002.png,HQ,val
h003,p003,data/images/h003.png,data/masks/h003.png,HQ,test
l001,p101,data/images/l001.png,data/masks/l001.png,LQ,fewshot
l002,p102,data/images/l002.png,,LQ,unlabeled
l003,p103,data/images/l003.png,data/masks/l003.png,LQ,test
l004,p104,data/images/l004.png,data/masks/l004.png,LQ,calibration
```

约束：`sample_id` 唯一；同一 `patient_id` 只能属于一个 split；监督训练/验证/测试样本必须有 mask；mask 为单通道二值图。相对路径以 manifest 所在目录为基准。

## 快速开始

```powershell
pip install -e .
meibosam validate-manifest --manifest data/manifest.csv
meibosam run --config configs/example.yaml --stage hq_train
meibosam run --config configs/example.yaml --stage zero_shot
meibosam run --config configs/example.yaml --stage few_shot
meibosam run --config configs/example.yaml --stage pseudo_label
meibosam run --config configs/example.yaml --stage self_train
meibosam run --config configs/example.yaml --stage evaluate
meibosam run --config configs/formal_train.yaml --stage report --model-stage hq
```

运行测试（禁用本机环境中与本项目无关的 pytest 自动插件，避免启动变慢）：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest -q
```

## 各阶段前置与输出

| 阶段 | 前置输入 | 主要输出 |
|---|---|---|
| `hq_train` | HQ train/val + GT | `hq_best.pt` |
| `zero_shot` | `hq_best.pt` + HQ/LQ test | `metrics_hq.json` |
| `few_shot` | `hq_best.pt` + LQ fewshot GT | `fewshot_best.pt` |
| `pseudo_label` | `fewshot_best.pt` + LQ unlabeled | `pseudo_manifest.csv`, `pseudo_masks/` |
| `memory_build` | `pseudo_manifest.csv` + LQ calibration GT | `memory_bank/`, `memory_quality/` |
| `self_train` | HQ/LQ GT + accepted pseudo masks | `final_best.pt` |
| `evaluate` | 指定 checkpoint + HQ/LQ test | `metrics_<stage>.json` |
| `report` | 最佳 validation Dice checkpoint + HQ/LQ test | 全分辨率预测、统计表、Grad-CAM与论文图 |

## 全分辨率论文评估报告

HQ训练完成后，使用验证集 Dice 选出的 `hq_best.pt` 生成最终测试报告；该命令不会重新训练，
也不会根据测试集表现选择 checkpoint：

```powershell
meibosam run --config configs/formal_train.yaml --stage report --checkpoint outputs/formal/hq_best.pt
```

`gradcam` 命令使用相同的可复现报告路径，适合只需重新生成解释性结果时使用：

```powershell
meibosam run --config configs/formal_train.yaml --stage gradcam --checkpoint outputs/formal/hq_best.pt
```

报告输出到配置的 `output_dir`，包括 `test/per_case_metrics.csv`、`test/summary_metrics.csv`、
原尺寸概率图与二值mask、误差/边界图、`gradcam/manifest.json`、PNG/PDF/SVG图、训练曲线以及
`evaluation_metadata.json`。HD95/ASD以像素为单位；GT与预测都为空时记0，仅一方为空时采用图像
对角线作为有限的最坏情况惩罚。置信区间默认使用固定随机种子的百分位bootstrap。

如需批量使用每个实验的 `hq_best` 对 `LQ/test` 推理并保存作图素材，先预览自动匹配结果，再执行：

```powershell
python batch_lq_visualize.py --dry-run
python batch_lq_visualize.py
```

脚本按 `hq_best`、`final_best`、`fewshot_best`、`ablation_best`、其他含 `best` 的权重、其他权重的
顺序选择每个实验的 checkpoint。结果默认写入 `outputs_lq_visualizations/`，并保持 `outputs/`
下面的实验目录层级；每个实验包含 16-bit 概率图、二值 mask、五联对比图、轮廓叠加图和逐病例指标。
未精确匹配 `output_dir` 时，脚本会尝试按模型目录名匹配、继承最近父实验配置，最后回退到
`configs/formal_train.yaml`；`predictions/` 与 `memory_bank*/` 中的 `.pt` 不作为模型权重。可使用
`--threshold 0.5` 统一指定二值化阈值，或使用 `--strict-configs` 恢复仅精确匹配模式。
如确认所有 checkpoint 都采用正式模型架构，可添加
`--force-config configs/formal_train.yaml`，对所有权重强制使用同一个配置；加载不兼容的权重会记录失败并继续。

正式配置默认保留四路TTA：原图、水平翻转、垂直翻转和双翻转，逆变换后对概率取平均。可通过：

```yaml
inference:
  tta_enabled: true
  tta_transforms: [none, horizontal, vertical, both]
  bootstrap_ci: true
  bootstrap_iterations: 10000
  bootstrap_seed: 42
```

关闭bootstrap后，小样本置信区间使用Student t分布，而不是固定的1.96标准误。

推荐始终按上述顺序执行。测试集只被评估模块读取，不进入训练、伪标签生成或阈值选择。

## 训练监控、增强与可解释性

训练进度条基于 `tqdm`，实时显示当前阶段、batch 级 ETA、累计 loss 和 Dice。每个训练阶段会在
`outputs/.../visualizations/<stage>/training/` 自动保存：

- `history.csv`、`history.json`：逐 epoch 的 train/validation loss 与 Dice；
- `loss_dice_curves.png`：loss 和 Dice 双面板曲线；
- checkpoint 中同步保存最佳 epoch、最佳 validation Dice、对应 loss 和完整 history。

最佳 checkpoint 以 validation Dice 为主、loss 为同 Dice 下的平局判据。HQ、few-shot、伪标签、
self-training、ablation 和 evaluation 阶段会在 `visualizations/<stage>/gradcam/` 保存代表性病例。
有 GT 时四联图依次为原图、GT、预测和 Grad-CAM；无 GT 的伪标签样本为三联图。`manifest.json`
记录每个病例实际使用的目标层，目标层自动选择最后一个可训练卷积层。

正式配置默认启用同步水平/垂直翻转和 ShiftScaleRotate，并加入轻量高斯噪声。
ColorJitter 保留为显式开关且默认关闭。
几何变换始终同步作用于 mask，避免标签错位。相关开关集中在 `data` 和 `visualization`：

```yaml
data:
  augment: true
  horizontal_flip_probability: 0.5
  vertical_flip_probability: 0.25
  shift_scale_rotate_probability: 0.5
  shift_limit: 0.05
  scale_limit: 0.10
  rotate_limit: 15.0
  gaussian_noise_probability: 0.15
  gaussian_noise_variance: [1.0, 10.0]
  color_augmentation: false
train:
  show_progress: true
visualization:
  enabled: true
  gradcam_enabled: true
  gradcam_samples: 4
```

增强仅用于训练集；validation/test 保持确定性。建议先以当前参数作为基线，再通过消融实验单独比较
“无增强 / 几何增强 / 几何+对比度增强”，不要根据 test Dice 反复调参。

正式配置使用 Meta SAM2.1 Hiera Tiny Image Encoder，并连接三层特征投影、自顶向下融合的医学分割
decoder。decoder提供4个预测头，训练时使用`[0.1, 0.2, 0.3, 0.4]`深监督权重；正式配置
解冻Image Encoder，并使用`(x-0.5)/0.5`归一化。项目内的`tiny`小卷积模型仅供单元测试，
不用于论文实验。正式入口为`configs/formal_train.yaml`。

## 正式 SAM2.1 训练环境

官方 SAM2 建议使用 Python 3.10+、PyTorch 2.5.1+、匹配的 CUDA/torchvision；Windows 推荐在 WSL2 Ubuntu 中运行。先建立 GPU 环境，再安装官方仓库：

```bash
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
cd /path/to/SAM2_Fs_Project
pip install -e ".[formal]"
```

正式训练前执行：

```powershell
meibosam check-environment --config configs/formal_train.yaml
meibosam run --config configs/formal_train.yaml --stage hq_train
```

当前 Windows Python 环境若显示 `cuda_available: false` 或 `sam2_installed: false`，不要直接开始正式训练，应先切换到安装了官方 SAM2 的 CUDA 环境。

## 原尺寸滑窗规则

当 `inference.mode: sliding_window` 时：

- 训练从原图随机裁剪 `window_size` patch；
- 验证和测试均以 batch size 1 对完整原图滑窗；
- 小于窗口的图像使用 reflect padding，mask 使用零 padding；
- TTA先逆变换并平均logit，再按原图坐标平均重叠窗口logit，最后统一执行sigmoid；
- 整个 sliding-window 路径不调用 resize。

SAM2.1 原生输入为 1024×1024，因此正式配置将 `window_size` 与 `model.input_size` 都设为 1024。配置校验会拒绝二者不一致，防止隐式缩放。

## 目录职责

- `data.py`：manifest、患者级泄漏检查、图像读取。
- `models.py`：统一模型接口及外部 SAM2 适配入口。
- `inference.py`：resize 与 overlap sliding-window 推理。
- `training.py`：监督、few-shot 和加权混合监督训练。
- `pseudo.py`：伪标签置信度、形态过滤和导出。
- `metrics.py`：Dice、IoU、Precision、Recall、HD95、ASD。
- `pipeline.py`：论文阶段编排；`cli.py`：命令行入口。

## Ablation study 快速切换

统一入口会按照配置训练一个消融模型，并立即在固定的 HQ-Test 和 LQ-Test 上评估：

```powershell
meibosam run --config configs/ablations/hq_only.yaml --stage ablation
meibosam run --config configs/ablations/hq_plus_fewshot.yaml --stage ablation
meibosam run --config configs/pseudo_labels/hq_teacher.yaml --stage pseudo_label
meibosam run --config configs/ablations/hq_plus_pseudo.yaml --stage ablation
meibosam run --config configs/pseudo_labels/fewshot_teacher.yaml --stage pseudo_label
meibosam run --config configs/ablations/full.yaml --stage ablation
meibosam run --config configs/ablations/full_resize.yaml --stage ablation
```

主要开关位于 `ablation`：

```yaml
ablation:
  name: full_k20
  initial_checkpoint: null
  pseudo_manifest: ../../outputs/default/pseudo_manifest.csv
  use_hq_gt: true
  use_lq_fewshot_gt: true
  use_pseudo_labels: true
  fewshot_k: 20
  hq_weight: 1.0
  lq_fewshot_weight: 1.0
  pseudo_weight: 0.3
```

- `use_hq_gt`：是否使用高质量训练数据。
- `use_lq_fewshot_gt`：是否使用人工标注的低质量数据。
- `use_pseudo_labels`：是否使用筛选后的低质量伪标签。
- `fewshot_k`：从 LQ-Few-shot 候选池中按患者样本抽取 K 个；`null` 表示全部使用。
- `initial_checkpoint`：控制从头训练或从指定模型继续适配。
- `inference.mode`：切换 `resize` / `sliding_window` 推理消融。

伪标签配置中的 `pseudo.teacher_checkpoint` 明确指定教师模型。`hq_teacher.yaml` 用于“不使用 few-shot 信息”的伪标签实验，`fewshot_teacher.yaml` 用于完整方法，避免关闭某个模块后仍通过 checkpoint 间接使用该模块的信息。

每次实验独立输出 `ablation_best.pt`、`metrics_ablation.json` 和 `experiment_manifest.json`。最后一个文件记录随机种子、实际训练来源、样本数量、抽中的 few-shot ID、损失权重和推理方式，便于核对实验是否严格独立。

## 多网络架构 baseline

内置模型可以通过 `model.name` 切换，训练、few-shot、伪标签、滑窗推理和评估接口保持一致：

| model.name | 初始化 | 建议用途 |
|---|---|---|
| `unet` | 从头训练 | 经典卷积网络 baseline |
| `fcn_resnet50` | TorchVision 官方权重 | 经典语义分割 baseline |
| `deeplabv3_resnet50` | TorchVision 官方权重 | 强卷积网络 baseline |
| `lraspp_mobilenet_v3_large` | TorchVision 官方权重 | 轻量级 baseline |
| `sam2.1_hiera_tiny` | Meta SAM2.1 权重 | 当前主 baseline |
| `sam2.1_hiera_small` | Meta SAM2.1 权重 | SAM2 容量消融 |
| `sam2.1_hiera_base_plus` | Meta SAM2.1 权重 | SAM2 容量消融 |
| `sam2.1_hiera_large` | Meta SAM2.1 权重 | SAM2 容量消融 |
| `external` | 用户提供 | 接入任意返回 `B×1×H×W` logits 的模型 |

查看模型：

```powershell
meibosam list-models
```

完整示例配置位于 `configs/models/`。例如训练 DeepLabV3：

```powershell
python model_weights/download_weights.py --model deeplabv3_resnet50
meibosam check-environment --config configs/models/deeplabv3_resnet50.yaml
meibosam run --config configs/models/deeplabv3_resnet50.yaml --stage hq_train
meibosam run --config configs/models/deeplabv3_resnet50.yaml --stage evaluate --model-stage hq
```

不同网络应使用相同 manifest、患者级 split、训练轮数、阈值和推理模式；模型输出目录必须分开，避免 checkpoint 覆盖。

### 权重下载

独立下载器只把官方初始化权重写入项目的 `checkpoints/`：

```powershell
python model_weights/download_weights.py --list
python model_weights/download_weights.py --model sam2.1_hiera_tiny
python model_weights/download_weights.py --model fcn_resnet50 --model deeplabv3_resnet50
python model_weights/download_weights.py --model all
```

已有文件默认跳过，使用 `--force` 才会覆盖。下载过程先写入 `.part` 文件；只有完整下载结束才替换正式 checkpoint。若下载失败，程序会删除临时文件并打印官方 URL 与应保存的绝对路径，随后可用浏览器或下载工具手动保存。

U-Net 没有统一的官方预训练 checkpoint，配置中保持 `checkpoint: null` 并从头训练。TorchVision 模型需要与 PyTorch 匹配的 torchvision：

```powershell
pip install -e ".[baselines]"
```

### 一次比较多个 baseline

先分别训练 `configs/models/` 中需要的模型，再运行：

```powershell
meibosam benchmark --spec configs/benchmarks/all_architectures.yaml
```

benchmark YAML 中每个条目独立指定模型配置和训练 checkpoint，因此也可以混合比较网络架构、SAM2 模型尺寸、few-shot、伪标签、不同推理方式及 boundary 模型。设置 `enabled: false` 可临时关闭某个条目；`missing_checkpoint: error` 会阻止缺失模型导致的不完整比较，改为 `skip` 时会明确记录跳过项。

输出位于 `outputs/benchmarks/all_architectures/`：

- `benchmark_summary.csv`：各模型 Dice、IoU、HD95、ASD、Precision、Recall 的均值、标准差以及相对 reference 的差值；
- `benchmark_per_case.csv`：逐病例指标和配对差值；
- `benchmark_metrics.json`：完整机器可读结果；
- `prediction_mask/<model_id>/`：各模型预测；
- `comparison_panels/`：原图、GT 和任意数量模型的网格对比图。

`delta_dice/delta_iou > 0` 表示优于 reference；`delta_hd95/delta_asd < 0` 表示边界距离下降、结果更好。benchmark 会逐个释放模型和 CUDA cache，并强制检查所有模型使用完全相同且顺序一致的测试 sample ID。

## Quality-aware Memory Upgrade

Memory 是可选分支。默认 `memory.enabled: false`，不会加载 memory bank，也不会改变原始预测路径。

LQ 标注数据需要单独划分一部分为 `calibration`，不能同时放入 `fewshot`。推荐执行顺序：

```text
hq_train -> few_shot -> pseudo_label -> memory_build -> self_train -> evaluate
```

配置示例：

```yaml
memory:
  enabled: true
  bank_dir: ../outputs/memory_bank
  reverse_validation:
    enabled: true
    calibration_samples: 5
    calibration_split: calibration
    quality_threshold: 0.85
  retrieval:
    top_k: 5
    similarity: cosine
  fusion:
    enabled: true
    mode: attention
    alpha: 0.25
    temperature: 0.1
```

运行：

```powershell
meibosam run --config configs/formal_train.yaml --stage pseudo_label
meibosam run --config configs/formal_train.yaml --stage memory_build
meibosam run --config configs/formal_train.yaml --stage self_train
meibosam run --config configs/formal_train.yaml --stage evaluate --model-stage final
```

输出位于 `outputs/memory_bank/` 和 `outputs/memory_quality/`：

- `bank_metadata.json`：memory 条目、质量阈值和 calibration 样本记录；
- `<sample_id>.pt`：图像特征、mask 特征和 reverse Dice；
- `quality_scores.csv`：所有候选伪标签的 reverse validation 结果。

当前实现使用外部 memory guidance，不修改 SAM2 权重结构：查询图像与 memory image feature 做 cosine retrieval，再按质量分数和 attention 权重融合 support mask。未来可以在 `memory/reverse_validation.py` 中替换为原生 SAM2 memory encoder/propagation API。
