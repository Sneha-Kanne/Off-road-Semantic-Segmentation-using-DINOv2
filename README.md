# Off-road Semantic Segmentation with DINOv2

This repository contains an experimental semantic-segmentation pipeline for off-road scenes. It extracts DINOv2 image features and trains a pixel classifier for 10 labeled classes. It includes two training scripts, an evaluator for the original model, an image-mask colorization utility, and an experiment notebook.

This is a research/learning project, not a packaged application. The dataset and trained checkpoints are not included in the repository.

## What is included

```text
train_segmentation.py       # Original training pipeline (DINOv2 ViT-S/14)
train_segmentation_v2.py    # Augmented training pipeline (DINOv2 ViT-B/14)
test_segmentation.py        # Evaluation/inference for the original model architecture
visualize.py                # Colorize masks after setting input_folder in the script
RESULT.ipynb                # Experiment/results notebook
```

Training checkpoints, training statistics, and prediction outputs are generated locally; they are not checked into this repository.

## Model and labels

Both training pipelines use DINOv2 patch tokens and a learned segmentation head. The original script uses a ConvNeXt-style head and freezes the backbone. The v2 script uses a deeper upsampling head, data augmentation, a combined cross-entropy/Dice loss, and fine-tunes the final four ViT-B blocks.

The output is a per-pixel prediction for these class IDs:

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Trees |
| 2 | Lush Bushes |
| 3 | Dry Grass |
| 4 | Dry Bushes |
| 5 | Ground Clutter |
| 6 | Logs |
| 7 | Rocks |
| 8 | Landscape |
| 9 | Sky |

Masks must use the raw pixel values mapped by the scripts: `0`, `100`, `200`, `300`, `500`, `550`, `700`, `800`, `7100`, and `10000`, respectively.

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision compatible with your operating system and (optionally) CUDA installation
- Network access on the first run so `torch.hub` can download the DINOv2 implementation and pretrained backbone weights

Install the Python packages:

```bash
python -m pip install torch torchvision numpy matplotlib opencv-python tqdm pillow
```

## Dataset layout

The training scripts expect the dataset next to the repository, in the sibling directory `Offroad_Segmentation_Training_Dataset`:

```text
<parent>/
├── Off-road-Semantic-Segmentation-using-DINOv2/
└── Offroad_Segmentation_Training_Dataset/
    ├── train/
    │   ├── Color_Images/
    │   └── Segmentation/
    └── val/
        ├── Color_Images/
        └── Segmentation/
```

Each image must have a matching mask with the same filename in `Segmentation/`. Both scripts use this fixed relative location; they do not accept a dataset-path argument. The dataset is not downloaded by these scripts.

For evaluation, `test_segmentation.py` defaults to the sibling directory `Offroad_Segmentation_testImages/`, with the same `Color_Images/` and `Segmentation/` subdirectories and matching filenames. You can provide another dataset directory with `--data_dir`.

## Train

From the repository directory:

```bash
python train_segmentation.py
```

The original pipeline trains for 10 epochs, writes training plots and metrics to `train_stats/`, and saves `segmentation_head.pth` in the repository directory.

To run the alternative v2 training pipeline:

```bash
python train_segmentation_v2.py
```

It creates `train_stats_v2/`, saves the best head as `segmentation_head_v2_best.pth`, and saves the final head as `segmentation_head.pth`. The v2 script does not currently write the plots or metrics summary that the original training script writes.

**Checkpoint compatibility:** `test_segmentation.py` implements only the original ConvNeXt-style head. The v2 script uses a different head and a ViT-B backbone, so its checkpoints cannot be loaded by that evaluator even though v2 also writes a file named `segmentation_head.pth`. V2 computes validation IoU during training, but this repository does not currently include a separate evaluator for v2 checkpoints.

Both pipelines use CUDA when available and otherwise run on CPU. Training can require substantial compute and memory, especially for v2.

## Evaluate the original model

After training the original pipeline, run:

```bash
python test_segmentation.py --model_path segmentation_head.pth --data_dir ../Offroad_Segmentation_testImages --output_dir predictions
```

The evaluator uses the DINOv2 ViT-S/14 backbone and saves:

```text
predictions/
├── masks/                  # Raw class-ID prediction masks
├── masks_color/            # Colorized prediction masks
├── comparisons/            # Input / ground-truth / prediction comparisons
├── evaluation_metrics.txt  # Mean and per-class IoU
└── per_class_metrics.png   # Per-class IoU chart
```

`--model_path`, `--data_dir`, `--output_dir`, `--batch_size`, and `--num_samples` are supported. The script computes IoU, Dice, and pixel accuracy, but the saved metrics summary contains mean IoU and per-class IoU.

## Colorize a mask

`visualize.py` colorizes image files in a folder and writes them to a `colorized/` subfolder. Before running it, edit `input_folder` near the top of the script to point to the folder containing the masks.

## Limitations

- No dataset, pretrained checkpoint, or generated prediction files are included.
- Dataset paths are fixed in the training scripts.
- The standalone evaluator supports only the original training architecture.
- `visualize.py` requires its input path to be configured in the script.
- Results depend on the dataset, training configuration, hardware, and pretrained DINOv2 weights; no accuracy level is guaranteed.
