from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

img_dir = Path("Thyroid Dataset/tn3k/trainval-image")
mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

filenames = ["0000.jpg", "0001.jpg", "0002.jpg", "0003.jpg", "0004.jpg"]

fig, axes = plt.subplots(5, 3, figsize=(12, 18))

for i, filename in enumerate(filenames):

    image = np.array(Image.open(img_dir / filename).convert("RGB"))
    mask = np.array(Image.open(mask_dir / filename).convert("L"))

    binary_mask = (mask >= 128).astype(np.uint8)

    overlay = image.copy()
    overlay[binary_mask == 1] = (
        0.5 * overlay[binary_mask == 1] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title(f"Original: {filename}")

    axes[i, 1].imshow(binary_mask, cmap="gray")
    axes[i, 1].set_title("Binary Ground Truth")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Ground Truth Overlay")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig("tn3k_visual_inspection.png", dpi=150)
plt.show()
