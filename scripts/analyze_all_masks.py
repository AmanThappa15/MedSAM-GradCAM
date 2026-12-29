from pathlib import Path
from PIL import Image
import numpy as np

mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

areas = []
empty = []
multiple = []
total = 0

for path in sorted(mask_dir.glob("*")):
    mask = np.array(Image.open(path).convert("L"))
    binary = mask >= 128

    area = np.sum(binary)
    total += 1

    if area == 0:
        empty.append(path.name)

    # Count connected foreground components
    from scipy import ndimage
    labels, count = ndimage.label(binary)

    if count > 1:
        multiple.append((path.name, count, area))

    areas.append((path.name, area, binary.size))

areas.sort(key=lambda x: x[1])

print("Total masks:", total)
print("Empty masks:", len(empty))
print("Multiple-component masks:", len(multiple))

print("\n10 smallest foreground regions:")
for item in areas[:10]:
    print(item)

print("\nFirst 20 masks with multiple components:")
for item in multiple[:20]:
    print(item)
