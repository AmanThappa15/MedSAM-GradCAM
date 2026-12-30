
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

img_dir = BASE_DIR / "Thyroid Dataset" / "tn3k" / "trainval-image"
mask_dir = BASE_DIR / "Thyroid Dataset" / "tn3k" / "trainval-mask"

sample_names = [
    "0000.jpg",
    "0001.jpg",
    "0002.jpg",
    "0003.jpg",
    "0004.jpg"
]

fig, axes = plt.subplots(
    len(sample_names), 4,
    figsize=(16, 18)
)

for i, name in enumerate(sample_names):

    image = np.array(Image.open(img_dir / name).convert("RGB"))

    mask = np.array(Image.open(mask_dir / name).convert("L"))

    binary_128 = (mask >= 128).astype(np.uint8)
    binary_250 = (mask >= 250).astype(np.uint8)

    overlay = image.copy()

    overlay[binary_128 == 1] = (
        0.5 * overlay[binary_128 == 1]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title(f"{name} - Original")

    axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[i, 1].set_title("Original mask")

    axes[i, 2].imshow(binary_128, cmap="gray")
    axes[i, 2].set_title("Binary >= 128")

    axes[i, 3].imshow(overlay)
    axes[i, 3].set_title("Overlay >= 128")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

output_dir = BASE_DIR / "results" / "mask_analysis"
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "tn3k_mask_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
