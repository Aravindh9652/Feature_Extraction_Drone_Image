# Training script for geospatial segmentation

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset.dataset import SegmentationDataset
from utils import get_transforms, dice_score, iou_score, save_checkpoint
import segmentation_models_pytorch as smp

# Paths
IMAGE_DIR = r'C:/Users/vajja/IIT_Tiru/data/ORTHO.tif'
MASK_DIR = r'C:/Users/vajja/processing/mask_05m.tif'
TILE_IMAGE_DIR = r'c:/Users/vajja/IIT_Tiru/Empty/project/dataset/images/'
TILE_MASK_DIR = r'c:/Users/vajja/IIT_Tiru/Empty/project/dataset/masks/'
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

# Hyperparameters
BATCH_SIZE = 8
NUM_CLASSES = 5
EPOCHS = 5
LR = 1e-3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Dataset and DataLoader

if __name__ == "__main__":
    # All code inside main block for Windows compatibility
    train_dataset = SegmentationDataset(TILE_IMAGE_DIR, TILE_MASK_DIR, transform=get_transforms('train'))
    # Limit to 100 samples for fast training
    from torch.utils.data import Subset
    subset_indices = list(range(min(100, len(train_dataset))))
    train_subset = Subset(train_dataset, subset_indices)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights='imagenet',
        in_channels=3,
        classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_dice = 0
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        dice = dice_score(model, train_loader, DEVICE)
        iou = iou_score(model, train_loader, DEVICE)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Dice: {dice:.4f} | IoU: {iou:.4f}")
        if dice > best_dice:
            best_dice = dice
            save_checkpoint(model, os.path.join(MODEL_DIR, 'best_model.pth'))
    print('Training complete.')
