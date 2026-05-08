# Focal Loss Optimizer - Semantic Segmentation

A production-ready PyTorch implementation of a U-Net architecture featuring Focal Loss optimization, designed to maximize Intersection over Union (IoU) on hard-to-detect classes.

## Project Structure

- `config.py`: Centralized hyperparameters, path mappings, and hardware toggles.
- `dataset.py`: PyTorch `Dataset` with safe image loading and `albumentations` transformations.
- `model.py`: Modular U-Net implementation paired with a custom `FocalLoss` module.
- `train.py`: Training loop with Automatic Mixed Precision (AMP) and checkpointing.
- `test.py`: Inference evaluation script with strict execution speed metrics and Confusion Matrix generation.
- `report.md`: Mathematical explanation of Focal Loss vs. Cross-Entropy.

## Setup Instructions

1. **Environment Setup**
   ```bash
   pip install torch torchvision numpy opencv-python albumentations tqdm scikit-learn
   ```

2. **Data Preparation**
   Organize your dataset in the following structure (or modify paths in `config.py`):
   ```
   data/
   ├── train/
   │   ├── images/
   │   └── masks/
   ├── val/
   │   ├── images/
   │   └── masks/
   └── test/
       ├── images/
       └── masks/
   ```

3. **Training**
   Start training with mixed precision optimization:
   ```bash
   python train.py --epochs 100
   ```

4. **Inference & Speed Testing**
   Evaluate the model's IoU and benchmark inference time (Target: < 50ms):
   ```bash
   python test.py
   ```

## Hardware Optimizations

- **AMP (Automatic Mixed Precision)**: Enabled by default in `train.py` to accelerate gradients and reduce memory footprint.
- **Inference Timing**: The `test.py` script utilizes `torch.cuda.synchronize()` and `time.perf_counter()` to strictly measure the forward pass execution time, ensuring it meets the <50ms constraint.
