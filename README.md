# Object Detection System from Scratch

A complete object detection system built from scratch (no pre-training) using PASCAL VOC 2007 dataset.

## Overview

This project implements a custom CNN-based object detector trained from scratch to detect 3 object classes:
- **person**
- **car**
- **dog**

## Project Structure

```
Object Detection/
├── data/
│   ├── voc2007/              # Downloaded PASCAL VOC 2007 dataset
│   └── processed/            # Processed annotations and splits
├── src/
│   ├── dataset.py            # VOC dataset parser and PyTorch Dataset class
│   ├── model.py              # Custom CNN object detector
│   ├── augmentation.py       # Data augmentation with bbox handling
│   ├── train.py              # Training script
│   ├── evaluate.py           # Evaluation script (mAP, FPS, model size)
│   ├── webcam_detect.py      # Real-time webcam detection
│   ├── inference.py          # Image inference script
│   ├── utils.py              # Helper functions (IoU, NMS, visualization)
│   ├── overfit_test.py       # Overfitting test script
│   ├── debug_eval.py         # Bounding box format debugging
│   └── save_model_weights.py # Extract model weights from checkpoint
├── checkpoints/              # Saved model checkpoints
├── webcam_outputs/           # Saved webcam detection frames
├── outputs/                  # Saved inference results
├── download_voc.py           # Script to download PASCAL VOC 2007
├── requirements.txt          # Python dependencies
├── IMPROVEMENTS.md           # Model improvements documentation
└── README.md                 # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download PASCAL VOC 2007 dataset:
```bash
python download_voc.py
```

**Note**: If automatic download fails, download manually from [PASCAL VOC website](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) and place the extracted files in `data/voc2007/`.

## Implementation Details

### 1. Dataset Download & Preparation (`data/voc2007`, `src/dataset.py`)

- **Download PASCAL VOC 2007**: Script to download and extract VOC2007 dataset
- **VOC Parser**: Parse XML annotations, extract bounding boxes for target classes (person, car, dog)
- **Filtering**: Keep only images containing at least one target class, remove other annotations
- **Dataset Split**: 70% train, 20% validation, 10% test (stratified by class presence)
- **PyTorch Dataset**: Implement `VOCDataset` class returning (image, boxes, labels) with proper collation

### 2. Model Architecture (`src/model.py`)

**Custom CNN Object Detector:**

- **Backbone**: 3 convolution blocks
  - Each block: Conv2d(3×3) → BatchNorm → ReLU → MaxPool2d(2×2)
  - Block 1: Input channels → 64
  - Block 2: 64 → 128
  - Block 3: 128 → 256
- **Feature Map**: Global Average Pooling → FC layer to fixed-size feature vector (256 → 512)
- **Detection Heads**:
  - **Bounding Box Head**: FC layer → 4 outputs (x, y, w, h) normalized coordinates
  - **Classification Head**: FC layer → 3 class scores + background → Softmax
- **Weight Initialization**: 
  - He initialization for all conv layers
  - Xavier initialization for FC layers
- **Output Format**: Returns (bboxes, class_scores) for each image
- **Max Detections**: 10 detections per image

### 3. Data Augmentation (`src/augmentation.py`)

**Training Augmentations** (using Albumentations):

- Horizontal flip (with bbox x-coordinate update)
- Random scaling (0.8-1.2x) with bbox scaling
- Brightness adjustment (±20%) - no bbox change
- Small rotation (±10°) with bbox rotation adjustment
- Resize to fixed input size (224×224)

**Validation/Test**: Only resize and normalization, no augmentation

### 4. Training Pipeline (`src/train.py`)

- **Loss Functions**:
  - Bounding Box Loss: Smooth L1 Loss
  - Classification Loss: Cross Entropy Loss
  - Total Loss: `box_loss + class_loss`
- **Optimizer**: Adam with lr=1e-3
- **Training Loop**: 30-50 epochs, batch_size=8 or 16
- **Checkpointing**: 
  - Save best model based on validation loss
  - Saves both full checkpoint and weights-only file
- **Logging**: Track train/val loss per epoch

### 5. Evaluation (`src/evaluate.py`)

- **mAP@0.5**: Use torchmetrics for mean Average Precision at IoU≥0.5 on test set
- **FPS**: Measure inference speed (frames/second) on test data
- **Model Size**: Calculate and report .pth file size in MB
- **Visualization**: Optional - save detection results on sample images

### 6. Real-time Detection (`src/webcam_detect.py`)

- Live object detection using webcam
- Real-time bounding box drawing with class labels
- Save frames with detections
- FPS display option

### 7. Utility Functions (`src/utils.py`)

- **IoU Calculation**: Intersection over Union for bounding boxes
- **NMS**: Non-Maximum Suppression to remove duplicate detections
- **Visualization**: Draw bounding boxes and labels on images
- **Coordinate Conversion**: Normalize/denormalize bounding boxes

## Architecture Flow

```mermaid
graph TD
    A[VOC 2007 Dataset] --> B[Dataset Parser]
    B --> C[Filter 3 Classes]
    C --> D[Train/Val/Test Split]
    D --> E[Data Augmentation]
    E --> F[Custom CNN Model]
    F --> G[Conv Block 1]
    G --> H[Conv Block 2]
    H --> I[Conv Block 3]
    I --> J[Global Avg Pooling]
    J --> K[Feature Map 512]
    K --> L[Bbox Head]
    K --> M[Class Head]
    L --> N[Smooth L1 Loss]
    M --> O[Cross Entropy Loss]
    N --> P[Total Loss]
    O --> P
    P --> Q[Adam Optimizer]
    Q --> R[Best Model Checkpoint]
    R --> S[Evaluation: mAP/FPS/Size]
```

## Usage

### Training

Train the model from scratch:
```bash
python -m src.train
```

**Training parameters** (can be customized via command-line arguments):
- Learning rate: 1e-3 (default)
- Optimizer: Adam
- Epochs: 30-50 (default: 50)
- Batch size: 8 or 16 (default: 8)
- Loss: Smooth L1 (bbox) + Cross Entropy (classification)
- Input size: 224×224 (default)

**New Training Features** (see `TRAINING_IMPROVEMENTS.md` for details):
- ✅ Learning rate scheduler (automatic LR reduction)
- ✅ Early stopping (prevents overfitting)
- ✅ Gradient clipping (training stability)
- ✅ mAP evaluation during training
- ✅ Weights & Biases integration (experiment tracking)
- ✅ Training curve visualization
- ✅ Improved checkpointing
- ✅ Mixed precision training (GPU, faster)
- ✅ Configuration file support (YAML)

**Example with custom parameters**:
```bash
python -m src.train --batch_size 16 --epochs 30 --lr 0.001
```

**Example with all improvements**:
```bash
python -m src.train --use_wandb --use_amp --eval_map_every 10
```

**Example with config file**:
```bash
python -m src.train --config config.yaml
```

See `TRAINING_IMPROVEMENTS.md` for complete documentation of all training features.

### Evaluation

Evaluate the trained model:
```bash
python -m src.evaluate --model_path checkpoints/best_model.pth
```

**Metrics computed**:
- **mAP@0.5**: Mean Average Precision at IoU ≥ 0.5
- **FPS**: Inference speed (frames per second)
- **Model Size**: File size in MB

**Example**:
```bash
python -m src.evaluate --model_path checkpoints/best_model.pth --batch_size 8
```

### Real-time Webcam Detection

Run live object detection using your webcam:
```bash
python -m src.webcam_detect --model_path checkpoints/best_model.pth
```

**Controls**:
- Press `q` to quit
- Press `s` to save current frame with detections

**Options**:
```bash
# Use different camera (if you have multiple)
python -m src.webcam_detect --model_path checkpoints/best_model.pth --camera 1

# Adjust detection threshold (lower = more detections, may include false positives)
python -m src.webcam_detect --model_path checkpoints/best_model.pth --score_threshold 0.2

# Display FPS
python -m src.webcam_detect --model_path checkpoints/best_model.pth --fps_display
```

### Image Detection

Detect objects in a single image or directory of images:
```bash
python -m src.inference --model_path checkpoints/best_model.pth --image_path path/to/image.jpg
```

For directory of images:
```bash
python -m src.inference --model_path checkpoints/best_model.pth --image_path path/to/images/
```

### Testing & Debugging

**Overfitting Test** (verify pipeline works):
```bash
python -m src.overfit_test
```
Expected: mAP > 0.8 on 10 training images after 50 epochs

**Debug Bounding Box Format**:
```bash
python -m src.debug_eval
```

## Key Design Decisions

1. **Single-stage detector**: Simple architecture suitable for 3 classes and small dataset
2. **Fixed input size**: Resize all images to consistent size (224×224) for batch processing
3. **Multi-object handling**: Model outputs multiple detections per image (one per object, max 10)
4. **No NMS in model**: Apply Non-Maximum Suppression during evaluation if needed
5. **Normalized coordinates**: Bounding boxes stored as (x, y, w, h) normalized to [0,1]
6. **Global Average Pooling**: Used instead of flattening to reduce model size significantly
7. **From scratch training**: No pre-trained weights, all weights initialized randomly

## Dataset

- **Source**: PASCAL VOC 2007
- **Classes**: person, car, dog
- **Split**: 70% train, 20% validation, 10% test
- **Augmentation**: 
  - Training: Horizontal flip, scaling, brightness, rotation (±10°)
  - Validation/Test: Only resize and normalize

## Dependencies

See `requirements.txt` for full list:
- PyTorch, torchvision
- torchmetrics (for mAP)
- albumentations (for augmentation with bbox support)
- opencv-python (for image processing)
- numpy, pandas
- tqdm (progress bars)
- matplotlib (for visualization)
- pycocotools (for mAP calculation)
- lxml (for XML parsing)
- Pillow (for image loading)
- wandb (for experiment tracking, optional)
- pyyaml (for config file support)

## Files Created

1. `download_voc.py` - Dataset download script
2. `src/dataset.py` - VOC dataset class and parser
3. `src/model.py` - CNN object detector model
4. `src/augmentation.py` - Data augmentation pipeline
5. `src/train.py` - Training script
6. `src/evaluate.py` - Evaluation script
7. `src/utils.py` - Utility functions (IoU, NMS, visualization)
8. `src/webcam_detect.py` - Real-time webcam detection
9. `src/inference.py` - Image inference script
10. `src/overfit_test.py` - Overfitting test script
11. `src/debug_eval.py` - Bounding box format debugging
12. `src/save_model_weights.py` - Extract model weights from checkpoint
13. `requirements.txt` - Dependencies
14. `README.md` - Project documentation

## Model Improvements

See `IMPROVEMENTS.md` for details on:
- Model size reduction (1180 MB → < 25 MB expected)
- Architecture optimizations
- Bounding box format fixes
- Loss function improvements

## Training Improvements

See `TRAINING_IMPROVEMENTS.md` for details on:
- Learning rate scheduling
- Early stopping
- Gradient clipping
- mAP evaluation during training
- Weights & Biases integration
- Training visualization
- Mixed precision training
- Configuration file support

## Expected Results

After training with the improved architecture:

| Metric | Expected Range |
|--------|----------------|
| mAP@0.5 | 0.40 - 0.60 |
| FPS | 12-20 |
| Model Size | < 25 MB |

## License

This project is for educational purposes.
