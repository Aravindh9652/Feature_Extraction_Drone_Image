# Code Citations

## License: unknown
https://github.com/sharvi24/Image_Segmentation/tree/d2c0fed40d9336a100cd698a073ff9bd30039d77/dataset.py

```
(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        mask_path = os.path.join(self.masks_dir, self.masks[idx
```


## License: unknown
https://github.com/pugilist-dev/semantic_segmentation/tree/6970d33a83e9404610f57d58b4224519411bf5e3/test.py

```
("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.
```

