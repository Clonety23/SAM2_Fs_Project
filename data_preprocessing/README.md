# 数据清单预处理

`build_manifest.py` 将 HQ/LQ 图像目录与 mask 目录配对，按患者级随机划分，并生成 MeiboSAM 所需的 CSV。

默认划分：HQ 70% train、10% val、20% test；LQ 20% test、5 张 calibration、20 张 few-shot，其余为 unlabeled。

LQ 的处理规则是：只有 image 与 mask 文件名成功配对的样本，才会进入 LQ test、calibration 或 few-shot 候选；image 没有对应 mask 的样本会自动进入 unlabeled。已配对但没有被分配到监督 split 的样本，其 mask 也不会写入 CSV，避免训练泄漏。

```powershell
python data_preprocessing/build_manifest.py `
  --hq-images "path\to\dataset\high_Q" `
  --hq-masks "path\to\dataset\high_Q_mask" `
  --lq-images "path\to\dataset\low_Q" `
  --lq-masks "path\to\dataset\low_Q_mask" `
  --output "data\manifest.csv" `
  --lq-calibration-count 5 `
  --verify-images
```

Memory reverse validation 使用 `split=calibration` 的 LQ GT，且 calibration 样本不会进入 few-shot。可以通过参数调整：

```powershell
--lq-test-count 13 `
--lq-calibration-count 5 `
--lq-fewshot-count 20
```

例如当前有 64 个配对 LQ 样本时，默认会从这 64 个样本中划分 test/calibration/fewshot；所有未配对的 LQ image 以及剩余 paired LQ image 都会进入 `LQ/unlabeled`。

如同一患者有多幅图像，必须使用 `--patient-id-regex` 提取真实患者 ID。例如文件名 `P012_L_upper.png` 可使用：

```powershell
--patient-id-regex "^(P\d+)"
```

程序还会生成同名 `.report.json`，记录随机种子、各 split 数量、未配对 image、孤立标签、空 mask 和每个 split 的 sample ID。HQ image 缺失 mask、重复文件名、尺寸不一致或跨 HQ/LQ 的患者 ID 重叠时会停止；LQ image 缺失 mask 会被安全地归入 unlabeled。
