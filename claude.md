# SSD Object Detection

## Project Overview
PyTorch implementation of Single Shot MultiBox Detector (SSD) for multi-class object detection (cat, dog, person). Built as part of CMPT 742 at SFU.

## Architecture
- Input: 320×320 RGB images
- Backbone: 13-layer CNN (Conv-BN-ReLU blocks), channels: 3→64→128→256→512→256
- Multi-scale detection heads at 10×10, 5×5, 3×3, 1×1 feature maps
- 4 default boxes per cell → 540 total anchors
- Output: per-anchor class confidence (4 classes) + bounding box offsets (4 values)

## Key Components

### Files
- `model.py` — SSD network architecture and loss function (cross-entropy + smooth L1)
- `dataset.py` — COCO-format data loader, default box generation, GT-to-anchor matching (IoU-based)
- `train.py` — Training loop, validation with mAP evaluation, test inference
- `main.py` — Entry point with argparse (train / test / eval modes)
- `utils.py` — NMS, mAP@50 calculation (11-point interpolation), visualization, box decoding
- `run.sh` — Shell wrapper for train/test/eval commands

### Algorithms Implemented
- Default bounding box generation with multi-scale anchors
- IoU-based GT-to-anchor matching (threshold=0.5, with best-match fallback)
- Bounding box regression (log-scale width/height encoding)
- Non-Maximum Suppression (per-class greedy NMS)
- mAP@50 evaluation (PASCAL VOC 2007 11-point interpolation)
- Data augmentation: manual (crop, flip, color jitter) and Albumentations pipeline

### Training Config
- Optimizer: SGD (lr=5e-4, momentum=0.9, weight_decay=1e-4)
- Scheduler: MultiStepLR (milestones=[80, 100], gamma=0.1)
- Epochs: 100-120, Batch size: 32
- Loss: cross-entropy (obj + bg) + 2× smooth L1 (localization)
- Train/Val split: 90/10

## Results
- Best mAP@50: 0.1874 (validation set)
- Per-class AP: cat=0.160, dog=0.154, person=0.248
- Final model: loss_train=0.3402, loss_val=0.7888

## Commands
```bash
./run.sh train                              # Train
./run.sh test <model_id>                    # Test
./run.sh eval <model_id>                    # Evaluate (PR curves)
python main.py test --id <id> --data <path> --th <threshold>
```

## Dependencies
PyTorch 2.8+, torchvision, albumentations, opencv-python, matplotlib, torchmetrics, numpy

## Directory Structure
```
├── model.py          # SSD architecture + loss
├── dataset.py        # Data loading + anchor generation
├── train.py          # Train/eval/test loops
├── main.py           # CLI entry point
├── utils.py          # NMS, mAP, visualization
├── run.sh            # Shell runner
├── requirements.txt  # Dependencies
├── data/
│   ├── train/        # Training images + annotations
│   └── infer/        # 10 test images for report
└── results/          # Timestamped training outputs
    └── YYYYMMDD_HHMMSS/
        ├── best_model.pt
        ├── loss.png, mAp.png, lr.png
        └── predict/  # Detection visualizations
```
