
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage

mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

names = [
    "0428.jpg", "0974.jpg", "1259.jpg",
    "1269.jpg", "1282.jpg", "1320.jpg",
    "1325.jpg", "1495.jpg", "2325.jpg",
    "2424.jpg", "2530.jpg", "2532.jpg"
]

for name in names:

    mask = np.array(
        Image.open(mask_dir / name).convert("L")
    ) >= 128

    labels, count = ndimage.label(mask)

    objects = ndimage.find_objects(labels)

    print(f"\n{name}")

    for i, slc in enumerate(objects):

        if slc is None:
            continue

        component_area = np.sum(labels[slc] == i + 1)

        y_slice, x_slice = slc

        height = y_slice.stop - y_slice.start
        width = x_slice.stop - x_slice.start

        print(
            f" Component {i+1}: "
            f"Area={component_area}, "
            f"Width={width}, Height={height}, "
            f"BBox=({x_slice.start}, {y_slice.start}, "
            f"{x_slice.stop}, {y_slice.stop})"
        )
