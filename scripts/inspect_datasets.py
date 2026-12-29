from pathlib import Path
from PIL import Image
import numpy as np

datasets = {
    "TN3K": (
        Path("Thyroid Dataset/tn3k/trainval-image"),
        Path("Thyroid Dataset/tn3k/trainval-mask")
    ),
    "BUSBRA": (
        Path("BUSBRA/Images"),
        Path("BUSBRA/Masks")
    )
}

for name, (img_dir, mask_dir) in datasets.items():
    print(f"\n========== {name} ==========")

    images = sorted(img_dir.iterdir())
    masks = sorted(mask_dir.iterdir())

    print("Images:", len(images))
    print("Masks:", len(masks))

    for img_path in images[:5]:
        if name == "TN3K":
            mask_path = mask_dir / img_path.name
        else:
            mask_name = img_path.name.replace("bus_", "mask_")
            mask_path = mask_dir / mask_name

        print(f"\nImage: {img_path.name}")
        print("Mask:", mask_path.name)
        print("Mask exists:", mask_path.exists())

        if mask_path.exists():
            with Image.open(img_path) as img, Image.open(mask_path) as mask:
                arr = np.array(mask)
                print("Image size:", img.size)
                print("Mask size:", mask.size)
                print("Mask unique values:", np.unique(arr)[:20])
