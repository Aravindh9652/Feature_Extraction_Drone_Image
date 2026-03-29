# Geospatial AI Segmentation Pipeline (SVAMITVA)

## Project Structure
```
project/
  data/                # (optional) for raw data
  dataset/
    images/            # 512x512 image tiles (generated)
    masks/             # 512x512 mask tiles (generated)
    tile_data.py       # Tiling script
    dataset.py         # PyTorch Dataset
  models/              # Saved models
  train.py             # Training script
  predict.py           # Inference script
  utils.py             # Utilities (metrics, transforms, viz)
  requirements.txt     # Dependencies
```

## Setup & Usage

1. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Generate tiles**
   ```
   python dataset/tile_data.py
   ```

3. **Train model**
   ```
   python train.py
   ```

4. **Predict**
   ```
   python predict.py
   ```

5. **Output**
   - Predicted mask: `C:/Users/vajja/IIT_Tiru/project_output/pred_mask.tif`
   - Overlay visualization: `C:/Users/vajja/IIT_Tiru/project_output/overlay.png`

## Notes
- Update `IMAGE_PATH` and `MASK_PATH` in `tile_data.py` if your data location changes.
- Designed for Windows, supports GPU if available.
- Uses U-Net (ResNet34 encoder) via segmentation_models_pytorch.
