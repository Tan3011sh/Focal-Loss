import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SegmentationDataset(Dataset):
    """
    Robust PyTorch Dataset for Semantic Segmentation.
    Handles corrupted files gracefully.
    """
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        try:
            self.images = os.listdir(image_dir)
        except FileNotFoundError:
            logger.warning(f"Directory not found: {image_dir}")
            self.images = []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index]) # Assumes mask has same name as image
        
        try:
            # Using cv2 for fast image reading
            image = cv2.imread(img_path)
            if image is None:
                raise ValueError(f"Corrupted or missing image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Mask should be loaded as grayscale
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Corrupted or missing mask: {mask_path}")
        except Exception as e:
            logger.error(str(e))
            # Fallback to random black image/mask if corrupted, to avoid crashing training loop
            # Real production system might handle this at preprocessing step.
            image = np.zeros((256, 256, 3), dtype=np.uint8)
            mask = np.zeros((256, 256), dtype=np.uint8)

        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
        
        # Mask needs to be Long for CrossEntropy/Focal Loss
        return image, mask.long()

def get_dataloaders(config):
    """
    Returns train and validation dataloaders.
    """
    train_transform = A.Compose(
        [
            A.Resize(height=config.IMAGE_HEIGHT, width=config.IMAGE_WIDTH),
            A.Rotate(limit=35, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    val_transform = A.Compose(
        [
            A.Resize(height=config.IMAGE_HEIGHT, width=config.IMAGE_WIDTH),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    train_ds = SegmentationDataset(
        image_dir=config.TRAIN_IMG_DIR,
        mask_dir=config.TRAIN_MASK_DIR,
        transform=train_transform
    )
    
    val_ds = SegmentationDataset(
        image_dir=config.VAL_IMG_DIR,
        mask_dir=config.VAL_MASK_DIR,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        shuffle=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        shuffle=False
    )
    
    return train_loader, val_loader
