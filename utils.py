# Utility functions for geospatial segmentation

import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import os
import matplotlib.pyplot as plt

CLASS_COLORS = [
    (0, 0, 0),        # background
    (255, 0, 0),      # buildings
    (0, 255, 0),      # roads
    (0, 0, 255),      # water
    (255, 255, 0),    # assets
]

def get_transforms(mode='train'):
    if mode == 'train':
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225]),
        ])

def dice_score(model, loader, device):
    model.eval()
    dice = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            intersection = (preds == masks).float().sum()
            dice += (2. * intersection) / (preds.numel() + masks.numel())
    return dice / len(loader)

def iou_score(model, loader, device):
    model.eval()
    iou = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            intersection = ((preds == masks) & (masks > 0)).float().sum()
            union = ((preds > 0) | (masks > 0)).float().sum()
            iou += intersection / (union + 1e-6)
    return iou / len(loader)

def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)

def save_mask(mask, path):
    mask_img = Image.fromarray(mask.astype(np.uint8))
    mask_img.save(path)

def overlay_mask(image_path, mask):
    image = Image.open(image_path).convert('RGB')
    mask_img = Image.fromarray(mask.astype(np.uint8), mode='P')
    mask_img.putpalette(np.array(CLASS_COLORS, dtype=np.uint8).flatten())
    overlay = Image.blend(image, mask_img.convert('RGB'), alpha=0.4)
    return overlay
