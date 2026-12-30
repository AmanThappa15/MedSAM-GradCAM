
from pathlib import Path
from PIL import Image
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

mask_dir = BASE_DIR / "Thyroid Dataset" / "tn3k" / "trainval-mask"

files = sorted(mask_dir.glob("*.jpg"))

total_pixels = 0
different_pixels = 0

per_mask_differences = []

for path in files:

    with Image.open(path) as mask:
        arr = np.array(mask.convert("L"))

    mask_128 = arr >= 128
    mask_250 = arr >= 250

    difference = np.count_nonzero(mask_128 != mask_250)

    total_pixels += arr.size
    different_pixels += difference

    per_mask_differences.append((path.name, difference))

print("Total masks:", len(files))
print("Total pixels:", total_pixels)
print("Different pixels:", different_pixels)

print(
    "Difference percentage:",
    f"{different_pixels / total_pixels * 100:.6f}%"
)

print("\nTop 10 masks with most differences:")

for name, count in sorted(
    per_mask_differences,
    key=lambda x: x[1],
    reverse=True
)[:10]:
    print(name, count)
