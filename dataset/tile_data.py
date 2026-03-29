# Tile generator for large GeoTIFF images and masks
import os
import rasterio
import numpy as np
from tqdm import tqdm

IMAGE_PATH = r'C:/Users/vajja/IIT_Tiru/Empty/project/data/raw/train/Training_dataSet_2/BADETUMNAR_450157_BANGAPAL_450155_CHHOTETUMAR_450149_MOFALNAR_450150_ORTHO.tif'
MASK_PATH = r'C:/Users/vajja/processing/mask_05m.tif'
TILE_SIZE = 512
OUT_IMAGE_DIR = r'c:/Users/vajja/IIT_Tiru/Empty/project/dataset/images/'
OUT_MASK_DIR = r'c:/Users/vajja/IIT_Tiru/Empty/project/dataset/masks/'

os.makedirs(OUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUT_MASK_DIR, exist_ok=True)

def is_empty(mask_tile, threshold=0.90):
    # Skip tiles with mostly background (class 0)
    return (mask_tile == 0).sum() / mask_tile.size > threshold

def save_tile(arr, path):
    np.save(path, arr)

def main():
    with rasterio.open(IMAGE_PATH) as src_img, rasterio.open(MASK_PATH) as src_mask:
        h, w = src_mask.height, src_mask.width
        idx = 0
        for y in tqdm(range(0, h, TILE_SIZE)):
            for x in range(0, w, TILE_SIZE):
                window = rasterio.windows.Window(x, y, TILE_SIZE, TILE_SIZE)
                img_tile = src_img.read(window=window)
                mask_tile = src_mask.read(1, window=window)
                # img_tile: (bands, H, W) -> (H, W, bands)
                img_tile = np.transpose(img_tile, (1, 2, 0))
                if img_tile.shape[0] != TILE_SIZE or img_tile.shape[1] != TILE_SIZE:
                    continue
                # Disabled empty-tile skipping: save all tiles
                img_tile_path = os.path.join(OUT_IMAGE_DIR, f"img_{idx}.npy")
                mask_tile_path = os.path.join(OUT_MASK_DIR, f"mask_{idx}.npy")
                np.save(img_tile_path, img_tile)
                np.save(mask_tile_path, mask_tile)
                idx += 1
        print(f"Saved {idx} tiles.")

if __name__ == '__main__':
    main()
