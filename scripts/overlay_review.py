
from pathlib import Path
from PIL import Image
import numpy as np

image_dir = Path("Thyroid Dataset/tn3k/trainval-image")
mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

output_dir = Path("overlay_results")
output_dir.mkdir(exist_ok=True)

names = [
    "0003.jpg",
    "0066.jpg",
    "0071.jpg",
    "0079.jpg",
    "0084.jpg",
    "0086.jpg",
    "0089.jpg",
    "0098.jpg",
    "0106.jpg",
    "0173.jpg",
    "0180.jpg",
    "0196.jpg",
    "0012.jpg",
    "1088.jpg",
]

for name in names:

    img_path = image_dir / name
    mask_path = mask_dir / name

    if not img_path.exists() or not mask_path.exists():
        print("Missing:", name)
        continue

    image = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    if image.size != mask.size:
        print("SIZE MISMATCH:", name, image.size, mask.size)
        continue

    img = np.array(image).astype(np.float32)
    binary = np.array(mask) >= 128

    # Red overlay
    red = np.zeros_like(img)
    red[:, :, 0] = 255

    img[binary] = (
        0.55 * img[binary] +
        0.45 * red[binary]
    )

    result = Image.fromarray(
        np.clip(img, 0, 255).astype(np.uint8)
    )

    result.save(output_dir / name)

    print("Saved:", name)

print("\nOverlay review completed!")
