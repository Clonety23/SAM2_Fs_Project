# Model weight downloader

List all supported official initialization checkpoints:

```powershell
python model_weights/download_weights.py --list
```

Download one or more models into `checkpoints/`:

```powershell
python model_weights/download_weights.py --model sam2.1_hiera_tiny
python model_weights/download_weights.py --model deeplabv3_resnet50
python model_weights/download_weights.py --model all
```

If automatic download fails, the command exits with code 1 and prints both the official URL and the exact manual destination. Do not rename the downloaded file because the example YAML files reference these filenames.

