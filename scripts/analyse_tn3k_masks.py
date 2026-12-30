
from pathlib import Path
from PIL import Image
import numpy as np
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

mask_dir = BASE_DIR / "Thyroid Dataset" / "tn3k" / "trainval-mask"

mask_files = sorted(p for p in mask_dir.iterdir() if p.is_file())

# Actual pixel frequency
pixel_counts = np.zeros(256, dtype=np.int64)

thresholds = [1, 128, 200, 250]

foreground_pixels = {t: 0 for t in thresholds}
foreground_percentages = {t: [] for t in thresholds}

for path in mask_files:

    with Image.open(path) as mask:
        arr = np.array(mask.convert("L"))

    pixel_counts += np.bincount(
        arr.ravel(), minlength=256
    )

    for t in thresholds:
        count = np.count_nonzero(arr >= t)
        foreground_pixels[t] += count

        foreground_percentages[t].append(
            count / arr.size * 100
        )

print("\n========== PIXEL DISTRIBUTION ==========")

total_pixels = pixel_counts.sum()

print("Total masks:", len(mask_files))
print("Total pixels:", total_pixels)

print("\nIntensity frequencies:")

for value, count in enumerate(pixel_counts):
    if count > 0:
        print(
            f"Intensity {value:3d}: "
            f"{count:,} pixels "
            f"({count / total_pixels * 100:.4f}%)"
        )

print("\n========== THRESHOLD COMPARISON ==========")

for t in thresholds:

    percentages = foreground_percentages[t]

    print(f"\nThreshold: {t}")

    print(
        "Total foreground pixels:",
        f"{foreground_pixels[t]:,}"
    )

    print(
        "Overall foreground percentage:",
        f"{foreground_pixels[t] / total_pixels * 100:.4f}%"
    )

    print(
        "Average foreground percentage per mask:",
        f"{np.mean(percentages):.4f}%"
    )

    print(
        "Minimum foreground percentage:",
        f"{np.min(percentages):.4f}%"
    )

    print(
        "Maximum foreground percentage:",
        f"{np.max(percentages):.4f}%"
    )
