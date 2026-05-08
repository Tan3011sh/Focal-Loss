import os
import argparse
import logging
import random
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from config import Config
from dataset import get_dataloaders
from model import UNet, FocalLoss

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('train.log')
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed=42):
    """Ensure reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_pixels = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x)
            preds = torch.argmax(preds, dim=1)
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)

    acc = float(num_correct) / float(num_pixels) * 100
    model.train()
    return acc

def train_one_epoch(loader, model, optimizer, loss_fn, scaler, epoch):
    loop = tqdm(loader, desc=f"Epoch {epoch}")
    total_loss = 0.0

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(Config.DEVICE)
        targets = targets.to(Config.DEVICE)

        # Forward + AMP
        with torch.amp.autocast(device_type='cuda', enabled=Config.USE_AMP):
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # Backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    avg_loss = total_loss / len(loader)
    logger.info(f"Epoch [{epoch}] Training Loss: {avg_loss:.4f}")

def main(args):
    set_seed(42)
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)

    model = UNet(in_channels=3, out_channels=Config.NUM_CLASSES).to(Config.DEVICE)
    
    # We use Focal Loss to handle class imbalance and hard-to-detect classes
    loss_fn = FocalLoss(alpha=Config.FOCAL_ALPHA, gamma=Config.FOCAL_GAMMA)
    
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    train_loader, val_loader = get_dataloaders(Config)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda', enabled=Config.USE_AMP)

    best_acc = 0.0

    logger.info("Starting training loop...")
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        train_one_epoch(train_loader, model, optimizer, loss_fn, scaler, epoch)
        
        # Validation
        val_acc = check_accuracy(val_loader, model, device=Config.DEVICE)
        logger.info(f"Validation Accuracy: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            logger.info(f"New best accuracy: {best_acc:.2f}%. Saving model...")
            torch.save(model.state_dict(), Config.BEST_MODEL_PATH)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS, help="Number of training epochs")
    args = parser.parse_args()
    
    # Update config from args if needed
    Config.NUM_EPOCHS = args.epochs
    
    main(args)
