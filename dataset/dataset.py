# PyTorch Dataset for segmentation tiles
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir=None, transform=None, infer=False):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.infer = infer
        self.images = sorted([f for f in os.listdir(images_dir) if f.endswith('.npy')])
        if not infer and masks_dir:
            self.masks = sorted([f for f in os.listdir(masks_dir) if f.endswith('.npy')])
        else:
            self.masks = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        img = np.load(img_path)
        if img.shape[2] > 3:
            img = img[:,:,:3]  # Use RGB only if 4-band
        # Pad image to 512x512 if needed
        if img.shape[0] != 512 or img.shape[1] != 512:
            pad_h = 512 - img.shape[0]
            pad_w = 512 - img.shape[1]
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img.transpose(2,0,1)).float() / 255.0
        if self.masks is not None:
            mask_path = os.path.join(self.masks_dir, self.masks[idx])
            mask = np.load(mask_path)
            # Pad mask to 512x512 if needed
            if mask.shape[0] != 512 or mask.shape[1] != 512:
                pad_h = 512 - mask.shape[0]
                pad_w = 512 - mask.shape[1]
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant')
            mask = torch.from_numpy(mask).long()
            return img, mask
        else:
            return img

def reconstruct_from_tiles(model, loader, device):
    # Dummy: just stacks predictions for demo
    preds = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch
            images = images.to(device)
            outputs = model(images)
            pred = torch.argmax(outputs, dim=1).cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds, axis=0)
