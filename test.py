import os
import time
import argparse
import logging
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

from config import Config
from model import UNet
from dataset import SegmentationDataset
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def calculate_iou(preds, labels, num_classes):
    """
    Calculate Intersection over Union per class.
    """
    preds = preds.flatten()
    labels = labels.flatten()
    
    ious = []
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds[target_inds]).sum()
        union = pred_inds.sum() + target_inds.sum() - intersection
        
        if union == 0:
            ious.append(float('nan'))  # Ignore class if it is not present in targets
        else:
            ious.append(float(intersection) / float(max(union, 1)))
            
    return np.array(ious)

def evaluate_model():
    logger.info("Loading model...")
    model = UNet(in_channels=3, out_channels=Config.NUM_CLASSES).to(Config.DEVICE)
    
    if os.path.exists(Config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, map_location=Config.DEVICE))
    else:
        logger.warning(f"No weights found at {Config.BEST_MODEL_PATH}. Using untrained model.")
        
    model.eval()

    val_transform = A.Compose([
        A.Resize(height=Config.IMAGE_HEIGHT, width=Config.IMAGE_WIDTH),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])

    test_ds = SegmentationDataset(
        image_dir=Config.TEST_IMG_DIR,
        mask_dir=Config.TEST_MASK_DIR,
        transform=val_transform
    )

    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    total_time = 0.0
    all_preds = []
    all_targets = []
    
    logger.info("Starting inference speed test and evaluation...")
    
    with torch.no_grad():
        for idx, (data, target) in enumerate(test_loader):
            data = data.to(Config.DEVICE)
            
            # Start timer
            start_time = time.perf_counter()
            
            # Run inference
            pred = model(data)
            pred = torch.argmax(pred, dim=1)
            
            # End timer
            end_time = time.perf_counter()
            
            # Wait for cuda to finish if benchmarking accurately
            if Config.DEVICE == "cuda":
                torch.cuda.synchronize()
                end_time = time.perf_counter()

            exec_time = (end_time - start_time) * 1000 # in ms
            total_time += exec_time
            
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.numpy())

    if len(test_loader) == 0:
        logger.warning("Test dataset is empty. Cannot evaluate.")
        return

    avg_time = total_time / len(test_loader)
    logger.info(f"Average Inference Time per Image: {avg_time:.2f} ms")
    if avg_time > 50:
        logger.warning("Constraint Warning: Inference time exceeds 50ms constraint.")
    else:
        logger.info("Speed Constraint Met: Inference < 50ms.")

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Calculate overall metrics
    ious = calculate_iou(all_preds, all_targets, Config.NUM_CLASSES)
    
    logger.info("\n--- Per-Class IoU ---")
    for i, iou in enumerate(ious):
        cls_name = Config.CLASS_NAMES[i] if i < len(Config.CLASS_NAMES) else f"Class {i}"
        if not np.isnan(iou):
            logger.info(f"{cls_name} ({i}): {iou:.4f}")
            
    mIoU = np.nanmean(ious)
    logger.info(f"\nMean IoU: {mIoU:.4f}")

    # Generate Confusion Matrix
    cm = confusion_matrix(all_targets.flatten(), all_preds.flatten(), labels=list(range(Config.NUM_CLASSES)))
    logger.info("\nConfusion Matrix:")
    logger.info(cm)

if __name__ == "__main__":
    evaluate_model()
