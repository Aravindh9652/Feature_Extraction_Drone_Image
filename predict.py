import os
import torch
from torch.utils.data import DataLoader
from dataset.dataset import SegmentationDataset
from utils import get_transforms, overlay_mask, save_mask
import segmentation_models_pytorch as smp
import rasterio
import numpy as np
from tqdm import tqdm
from PIL import Image

# Paths
OUTPUT_DIR = r'c:/Users/vajja/IIT_Tiru/Empty/project/outputs/'
os.makedirs(OUTPUT_DIR, exist_ok=True)
MODEL_PATH = r'c:/Users/vajja/IIT_Tiru/Empty/project/models/best_model.pth'
TEST_IMAGE_PATH = r'c:/Users/vajja/IIT_Tiru/Empty/project/data/raw/test/live-demo/BASANTPUR_434297_ORTHO.tif'
TILE_SIZE = 512
TEMP_TILE_DIR = os.path.join(OUTPUT_DIR, 'test_tiles')
OUTPUT_MASK_PATH = os.path.join(OUTPUT_DIR, 'prediction_mask.tif')
OVERLAY_PATH = os.path.join(OUTPUT_DIR, 'prediction_overlay.png')

def tile_test_image():
    try:
        os.makedirs(TEMP_TILE_DIR, exist_ok=True)
        print(f"TEMP_TILE_DIR: {TEMP_TILE_DIR}")
        print(f"Checking if test image exists: {os.path.exists(TEST_IMAGE_PATH)} at {TEST_IMAGE_PATH}")
        with rasterio.open(TEST_IMAGE_PATH) as src_img:
            h, w = src_img.height, src_img.width
            print(f"Test image shape: {h}x{w}")
            idx = 0
            tile_coords = []
            for y in range(0, h, TILE_SIZE):
                for x in range(0, w, TILE_SIZE):
                    window = rasterio.windows.Window(x, y, TILE_SIZE, TILE_SIZE)
                    img_tile = src_img.read(window=window)
                    img_tile = np.transpose(img_tile, (1, 2, 0))
                    if img_tile.shape[0] != TILE_SIZE or img_tile.shape[1] != TILE_SIZE:
                        print(f"Skipping tile at ({y},{x}) due to shape {img_tile.shape}")
                        continue
                    tile_path = os.path.join(TEMP_TILE_DIR, f"img_{idx}.npy")
                    np.save(tile_path, img_tile)
                    print(f"Saved tile: {tile_path}")
                    tile_coords.append((y, x))
                    idx += 1
            print(f"Saved {idx} test tiles.")
            if idx == 0:
                print("WARNING: No tiles were saved! Check image size and TILE_SIZE.")
            return h, w, tile_coords
    except Exception as e:
        print(f"Error during tiling: {e}")
        raise

def main():
    print("STARTING PREDICTION SCRIPT")
    h, w, tile_coords = tile_test_image()

    # Dataset and DataLoader
    val_dataset = SegmentationDataset(TEMP_TILE_DIR, None, transform=get_transforms('val'), infer=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    # Model
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = smp.Unet(
        encoder_name='resnet34',
        encoder_weights=None,
        in_channels=3,
        classes=5,
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Predict and reconstruct
    try:
        pred_tiles = []
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)):
                    images = batch[0]
                else:
                    images = batch
                images = images.to(DEVICE)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                pred_tiles.extend(preds)
        print(f"Predicted {len(pred_tiles)} tiles.")


        # Merge tiles back to full image
        full_mask = np.zeros((h, w), dtype=np.uint8)
        for idx, (y, x) in enumerate(tile_coords):
            # Ensure tile is class indices (0, 1, 2, 3, 4)
            tile = pred_tiles[idx]
            # If tile has unexpected values, map to closest class index
            if tile.max() > 4:
                # Simple thresholding: map all values to 0 (background)
                # or use np.digitize if you know the value ranges for each class
                # Here, we use a placeholder: set all nonzero to 1
                tile = np.where(tile > 0, 1, 0).astype(np.uint8)
            full_mask[y:y+TILE_SIZE, x:x+TILE_SIZE] = tile
        print(f"Full mask shape: {full_mask.shape}")

        # Save output mask as GeoTIFF
        with rasterio.open(TEST_IMAGE_PATH) as src_img:
            meta = src_img.meta.copy()
            meta.update({"count": 1, "dtype": 'uint8'})
            with rasterio.open(OUTPUT_MASK_PATH, 'w', **meta) as dst:
                dst.write(full_mask, 1)
        print(f"Saved prediction mask: {OUTPUT_MASK_PATH}")

        # Save overlay as PNG (convert GeoTIFF to RGB for overlay)
        with rasterio.open(TEST_IMAGE_PATH) as src_img:
            img = src_img.read([1,2,3])
            img = np.transpose(img, (1,2,0))
            img = np.clip(img, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img)
        mask_img = Image.fromarray(full_mask, mode='P')
        from utils import CLASS_COLORS
        mask_img.putpalette(np.array(CLASS_COLORS, dtype=np.uint8).flatten())
        overlay = Image.blend(pil_img.convert('RGB'), mask_img.convert('RGB'), alpha=0.4)
        overlay.save(OVERLAY_PATH)
        print(f"Saved overlay: {OVERLAY_PATH}")
        print('Prediction and visualization complete.')
    except Exception as e:
        print(f"Error during prediction or saving: {e}")

if __name__ == "__main__":
    main()

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
val_dataset = SegmentationDataset(TEMP_TILE_DIR, None, transform=get_transforms('val'), infer=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

# Model
model = smp.Unet(
    encoder_name='resnet34',
    encoder_weights=None,
    in_channels=3,
    classes=5,
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()


# Predict and reconstruct
try:
    pred_tiles = []
    with torch.no_grad():
        for batch in val_loader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch
            images = images.to(DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            pred_tiles.extend(preds)
    print(f"Predicted {len(pred_tiles)} tiles.")

    # Merge tiles back to full image
    full_mask = np.zeros((h, w), dtype=np.uint8)
    for idx, (y, x) in enumerate(tile_coords):
        full_mask[y:y+TILE_SIZE, x:x+TILE_SIZE] = pred_tiles[idx]
    print(f"Full mask shape: {full_mask.shape}")

    # Save output mask
    with rasterio.open(TEST_IMAGE_PATH) as src_img:
        meta = src_img.meta.copy()
        meta.update({"count": 1, "dtype": 'uint8'})
        with rasterio.open(OUTPUT_MASK_PATH, 'w', **meta) as dst:
            dst.write(full_mask, 1)
    print(f"Saved prediction mask: {OUTPUT_MASK_PATH}")

    # Visualization
    overlay = overlay_mask(TEST_IMAGE_PATH, full_mask)
    overlay.save(OVERLAY_PATH)
    print(f"Saved overlay: {OVERLAY_PATH}")
    print('Prediction and visualization complete.')
except Exception as e:
    print(f"Error during prediction or saving: {e}")

