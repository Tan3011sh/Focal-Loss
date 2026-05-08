"""
Configuration file for Semantic Segmentation project.
Centralizes hyperparameters, file paths, and hardware toggles.
"""
import torch

class Config:
    # Hardware & Performance
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_AMP = True  # Automatic Mixed Precision for faster training
    NUM_WORKERS = 4
    PIN_MEMORY = True

    # Dataset & Paths
    TRAIN_IMG_DIR = "data/train/images"
    TRAIN_MASK_DIR = "data/train/masks"
    VAL_IMG_DIR = "data/val/images"
    VAL_MASK_DIR = "data/val/masks"
    TEST_IMG_DIR = "data/test/images"
    TEST_MASK_DIR = "data/test/masks"
    
    # Checkpoints
    CHECKPOINT_DIR = "checkpoints"
    BEST_MODEL_PATH = f"{CHECKPOINT_DIR}/best_model.pth"

    # Hyperparameters
    LEARNING_RATE = 1e-4
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    IMAGE_HEIGHT = 256
    IMAGE_WIDTH = 256
    NUM_CLASSES = 10

    # Focal Loss Settings
    FOCAL_GAMMA = 2.0
    # Optional: Alpha weights to penalize hard-to-detect classes (e.g., Logs=7, Ground Clutter=5)
    # This will be passed to FocalLoss if provided. Length must equal NUM_CLASSES.
    # Set to None if you want uniform weighting.
    FOCAL_ALPHA = None 

    # Class Mapping (Example)
    CLASS_NAMES = [
        "Background", "Class1", "Class2", "Class3", "Class4", 
        "Ground Clutter", "Class6", "Logs", "Class8", "Class9"
    ]
