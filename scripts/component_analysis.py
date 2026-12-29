
from pathlib import Path
from PIL import Image
import numpy as np
from scipy import ndimage

mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

second_component_areas = []
largest_component_areas = []
small_components = []

for path in sorted(mask_dir.glob("*")):

    mask = np.array(
        Image.open(path).convert("L")
    )

    binary = mask >= 128

    labels, count = ndimage.label(binary)

    component_sizes = np.bincount(
        labels.ravel()
    )[1:]

    if len(component_sizes) == 0:
        continue

    component_sizes = sorted(
        component_sizes,
        reverse=True
    )

    largest_component_areas.append(
        component_sizes[0]
    )

    if len(component_sizes) > 1:

        second = component_sizes[1]

        second_component_areas.append(second)

        if second < 500:
            small_components.append(
                (path.name, component_sizes)
            )

print("Total masks:", len(largest_component_areas))

print(
    "Masks with multiple components:",
    len(second_component_areas)
)

print(
    "Masks with second component below 500 pixels:",
    len(small_components)
)

if second_component_areas:
    print(
        "Average second component area:",
        np.mean(second_component_areas)
    )

print("\nFirst 20 small-component examples:")

for item in small_components[:20]:
    print(item)
