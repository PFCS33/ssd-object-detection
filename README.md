# SSD Object Detection

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-ee4c2c?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-0.23-ee4c2c?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?logo=opencv&logoColor=white)
![Albumentations](https://img.shields.io/badge/Albumentations-2.0-FCA121?logo=albumentations&logoColor=white)
![W&B](https://img.shields.io/badge/W%26B-Logging-FFCC33?logo=weightsandbiases&logoColor=black)
![SSD](https://img.shields.io/badge/SSD-Single%20Shot%20Detector-blue)
![Object Detection](https://img.shields.io/badge/Object%20Detection-CV-orange)
![mAP@50](https://img.shields.io/badge/mAP%4050-18.7%25-brightgreen)

A PyTorch implementation of Single Shot MultiBox Detector (SSD) for real-time object detection on images with cats, dogs, and people.

![demo](pics/ssd.png)

## Highlights

- **Custom CNN backbone** — 13 Conv-BN-ReLU layers, channel progression: 3 → 64 → 128 → 256 → 512 → 256
- **Multi-scale detection** — 4 feature map scales (10×10, 5×5, 3×3, 1×1), 540 anchors total
- **Single-shot pipeline** — no region proposals, direct classification and regression on feature maps
- **IoU-based anchor matching** — assigns ground truth to default boxes by IoU > 0.5; if no box passes the threshold, falls back to the highest-IoU box so every object gets at least one anchor
- **Bounding box regression** — log-scale width/height encoding for numerically stable training
- **Non-Maximum Suppression** — greedy per-class filtering with configurable IoU overlap threshold
- **mAP@50 evaluation** — full PASCAL VOC 2007 11-point interpolated precision-recall computation
- **Dual augmentation pipeline** — both a manual implementation (crop, flip, color jitter) and an Albumentations-based pipeline, with ablation study comparing the two

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | PyTorch 2.8, torchvision |
| Augmentation | Albumentations, OpenCV |
| Metrics | torchmetrics, NumPy |
| Visualization | Matplotlib, OpenCV |
| Hardware | CUDA GPU (also supports MPS and CPU) |

## Architecture

**Input:** 320×320 RGB images

**Backbone:** 13 convolutional layers. Each block is Conv2d → BatchNorm → ReLU. Stride-2 convolutions handle downsampling.

**Detection heads** branch off at four scales:

| Scale | Feature Map | Anchors |
|-------|-------------|---------|
| Large | 10 × 10 | 400 |
| Medium | 5 × 5 | 100 |
| Small | 3 × 3 | 36 |
| Tiny | 1 × 1 | 4 |

Each cell produces 4 default boxes with different sizes and aspect ratios. Every box predicts 4 class scores (cat, dog, person, background) and 4 bounding box offsets.

**Loss:** Cross-entropy for classification + 2× Smooth L1 for localization.

![feature maps](pics/ft.png)

## Key Implementation Details

- **Anchor generation:** 4 boxes per cell — sizes `[small, large, large×√2, large/√2]` with matching aspect ratios
- **GT matching:** each ground truth box is assigned to all default boxes with IoU > 0.5; if none qualifies, the single highest-IoU default box is used as fallback
- **Box encoding:** offsets are encoded as `tx = (gx - px) / pw`, `ty = (gy - py) / ph`, `tw = log(gw / pw)`, `th = log(gh / ph)`
- **NMS:** per-class greedy suppression with overlap threshold 0.2 and confidence threshold 0.5
- **Augmentation ablation:** manual pipeline (random crop + horizontal flip + color jitter) vs. Albumentations (RandomResizedCrop, MotionBlur, GaussianBlur, GaussNoise, ColorJitter). Both produce similar final mAP (~0.17–0.19)

## Quick Start

### Install

```bash
git clone <repo-url>
cd ssd-object-detection
pip install -r requirements.txt
```

### Run with shell script

```bash
./run.sh train                                    # Train from scratch
./run.sh test <model_id>                          # Test with default settings
./run.sh test <model_id> data/infer/ 0.6          # Custom data path + threshold
./run.sh eval <model_id>                          # Generate PR curves
```

### Run with Python directly

```bash
python main.py train
python main.py test --id 20251117_020302 --data data/test/images/ --th 0.5
python main.py eval --id 20251117_020302
```

## Project Structure

```
.
├── main.py                 # Entry point (train / test / eval modes)
├── model.py                # SSD network + SSD_loss function
├── dataset.py              # COCO data loader, default box generation, GT matching
├── train.py                # Training loop, validation, test inference
├── utils.py                # NMS, mAP, PR curves, visualization, box decoding
├── run.sh                  # Shell wrapper for all commands
├── requirements.txt        # Python dependencies
├── data/
│   ├── train/              # Training images + annotations (not tracked)
│   │   ├── images/
│   │   └── annotations/
│   └── infer/              # 10 sample images for inference demo
└── results/                # Timestamped experiment outputs
    └── YYYYMMDD_HHMMSS/
        ├── best_model.pt   # Best model weights (git-ignored)
        ├── best_params.txt # Hyperparameters snapshot
        ├── loss.png        # Train/val loss curves
        ├── mAp.png         # mAP over epochs
        ├── lr.png          # Learning rate schedule
        └── best-plot-pr.png # Precision-recall curves
```

## Results

### Training Performance

Trained for 120 epochs with SGD (lr=5e-4, momentum=0.9) and MultiStepLR scheduling at epochs 80 and 100.

| Metric | Value |
|--------|-------|
| mAP@50 (validation) | **0.1874** |
| Training loss | 0.3402 |
| Validation loss | 0.7888 |

**Per-class AP:**

| Class | AP |
|-------|-----|
| Cat | 0.160 |
| Dog | 0.154 |
| Person | 0.248 |

Person detection achieves the highest AP. The model works well on single-object images and same-class multi-object scenes. It struggles with mixed cat/dog scenes due to similar low-level features between the two classes.

### Training Curves

![Training Loss](results/20251117_102621/loss.png)
*Train/val loss curves over 120 epochs. Both converge steadily with a clear LR drop at epoch 80.*

![mAP Progression](results/20251117_102621/mAp.png)
*Validation mAP climbs throughout training, stabilizing around epoch 80.*

### Precision-Recall Curves

![PR Curves](results/20251117_102621/best-plot-pr.png)
*Per-class PR curves evaluated with 11-point interpolation (PASCAL VOC 2007 metric).*

## Acknowledgments

Built as part of CMPT 742: Practices in Visual Computing I at Simon Fraser University. Based on the SSD paper:

> Liu, W., Anguelov, D., Erhan, D., Szegedy, C., Reed, S., Fu, C., & Berg, A. C. (2016). *SSD: Single Shot MultiBox Detector.* ECCV 2016.

---

**Author:** Yunshan Feng
