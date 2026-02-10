# SSD Object Detection

A PyTorch implementation of Single Shot MultiBox Detector (SSD) for real-time object detection on images with cats, dogs, and people.

<!-- TODO: Add a hero banner image here — a 2x3 grid of detection outputs showing bounding boxes on sample images -->

## Highlights

- **Custom CNN backbone** with 13 convolutional layers and batch normalization
- **Multi-scale feature maps** at 4 different scales (10×10, 5×5, 3×3, 1×1) with 540 anchors total
- **Efficient single-shot detection** — no region proposals, direct prediction on feature maps
- **Anchor matching strategy** using IoU with intelligent fallback to prevent unmatched ground truth
- **Bounding box regression** with log-scale encoding for stable training
- **Non-Maximum Suppression** implementation for filtering overlapping predictions
- **Comprehensive evaluation** using mAP@50 with PASCAL VOC 2007 11-point interpolation
- **Data augmentation** — dual pipeline comparison (manual + Albumentations library)
- **Ablation study** analyzing the impact of different augmentation strategies

## Architecture

The model uses a lightweight custom backbone specifically designed for this task:

**Input:** 320×320 RGB images

**Backbone:** 13 convolutional layers with the following channel progression:
- 3 → 64 → 128 → 256 → 512 → 256 channels
- Each conv layer followed by batch normalization and ReLU activation
- Strategic downsampling for efficient feature extraction

**Detection Head:** Multi-scale predictor with:
- 4 default boxes per grid cell
- 540 total anchors across all scales
- Per-anchor class scores (cat, dog, person, background) and bounding box offsets

**Loss Function:** Weighted combination of:
- Cross-entropy loss for classification
- Smooth L1 loss for bounding box regression

<!-- TODO: Add an architecture diagram showing the flow from input image through backbone, multi-scale feature maps, and prediction heads -->

## Results

### Training Performance

The model was trained for 120 epochs with SGD optimizer (learning rate 5e-4, momentum 0.9) and MultiStepLR scheduling at epochs 80 and 100.

**Final Metrics:**
- Training loss: 0.3402
- Validation loss: 0.7888
- **mAP@50 (validation): 0.1874**

**Per-Class AP:**
| Class | AP |
|-------|-----|
| Cat | 0.160 |
| Dog | 0.154 |
| Person | 0.248 |

Person detection achieved the highest performance, suggesting the network learned distinctive person features well. The model performs strongly on single-object scenarios and same-class multi-object scenes, but exhibits some confusion between cats and dogs due to their similar visual features.

### Training Curves

![Training Loss](results/20251117_102621/loss.png)
*Loss curves show steady convergence with appropriate validation gap.*

![mAP Progression](results/20251117_102621/mAp.png)
*Mean Average Precision improved consistently across training.*

### Precision-Recall Analysis

![PR Curves](results/20251117_102621/best-plot-pr.png)
*Per-class precision-recall curves with class-wise AP values.*

## Quick Start

### Installation

```bash
git clone <repo-url>
cd ssd-detection
pip install torch torchvision albumentations
```

### Training

```bash
python main.py train
```

### Testing

```bash
python main.py test --id 20251117_020302 --data data/test/images/ --threshold 0.5
```

### Evaluation

```bash
python main.py eval --id 20251117_020302
```

## Project Structure

```
.
├── main.py                 # Entry point (train / test / eval)
├── model.py                # SSD architecture + loss function
├── dataset.py              # Data loading, anchor generation, GT matching
├── train.py                # Training loop, validation, test inference
├── utils.py                # NMS, mAP, visualization, box decoding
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
        ├── best_params.txt # Hyperparameters of best checkpoint
        ├── loss.png        # Train/val loss curves
        ├── mAp.png         # mAP over epochs
        ├── lr.png          # Learning rate schedule
        └── best-plot-pr.png # Precision-recall curves
```

**Annotation Format:** Each `.txt` file contains one line per object:
```
class_id x_min y_min width height
```
- `class_id`: 0=cat, 1=dog, 2=person
- Coordinates are in pixels

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning Framework | PyTorch |
| Computer Vision | torchvision |
| Data Augmentation | Albumentations |
| Metrics & Evaluation | torchmetrics, NumPy |
| Visualization | Matplotlib |
| Training | CUDA-enabled GPU |

## Key Implementation Details

- **Anchor Generation:** Multi-scale default boxes computed per cell with aspect ratios [1.0, 2.0, 0.5]
- **Ground Truth Matching:** IoU-based assignment with fallback strategy to ensure no ground truth boxes remain unmatched
- **Bounding Box Encoding:** Log-scale encoding for width/height to stabilize regression targets
- **NMS:** Greedy suppression with per-class thresholding (IoU threshold: 0.45)
- **Data Augmentation:** Comparison of hand-crafted augmentation pipeline vs. Albumentations library with ablation study results
- **Evaluation:** PASCAL VOC 2007 11-point interpolation for mAP@50 computation


## Acknowledgments

This project was developed as part of CMPT 742: Practices in Visual Computing I at Simon Fraser University. The implementation is based on the SSD paper:

Liu, W., Anguelov, D., Erhan, D., Szegedy, C., Reed, S., Fu, C., & Berg, A. C. (2016). SSD: Single Shot MultiBox Detector. In *European Conference on Computer Vision* (pp. 21-37). Springer International Publishing.

Special thanks to the course instructors for guidance on architecture design and evaluation methodology.

---

**Author:** Yunshan Feng

