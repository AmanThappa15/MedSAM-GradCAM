from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage

image_dir = Path("Thyroid Dataset/tn3k/trainval-image")
mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

output = Image.new("RGB", (1000, 1200), "white")
draw = ImageDraw.Draw(output)

suspicious = []

for path in sorted(mask_dir.glob("*")):

    mask = np.array(
        Image.open(path).convert("L")
    )

    binary = mask >= 128

    labels, count = ndimage.label(binary)

    area = binary.sum()

    if count > 1 or area < 500:
        suspicious.append((path.name, count, area))

# Show first 12 suspicious examples
for i, (name, count, area) in enumerate(suspicious[:12]):

    image_path = image_dir / name
    mask_path = mask_dir / name

    img = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    img.thumbnail((280, 140))
    mask.thumbnail((280, 140))

    x = (i % 2) * 500
    y = (i // 2) * 195

    output.paste(img, (x, y + 25))
    output.paste(mask.convert("RGB"), (x + 280, y + 25))

    draw.text(
        (x, y),
        f"{name} | Components: {count} | Area: {area}",
        fill="black"
    )

output.save("tn3k_mask_review.png")

print("Total suspicious masks:", len(suspicious))
print("Saved: tn3k_mask_review.png")