
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage

image_dir = Path("Thyroid Dataset/tn3k/trainval-image")
mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

names = [
    "0428.jpg", "0974.jpg", "1259.jpg",
    "1269.jpg", "1282.jpg", "1320.jpg",
    "1325.jpg", "1495.jpg", "2325.jpg",
    "2424.jpg", "2530.jpg", "2532.jpg"
]

thumb_w, thumb_h = 300, 200
cell_w, cell_h = 620, 250

sheet = Image.new(
    "RGB",
    (cell_w * 2, cell_h * 6),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, name in enumerate(names):

    image = Image.open(image_dir / name).convert("RGB")
    mask = np.array(
        Image.open(mask_dir / name).convert("L")
    )

    binary = mask >= 128

    labels, count = ndimage.label(binary)

    components = np.bincount(labels.ravel())[1:]

    img = np.array(image).astype(np.float32)

    red = np.zeros_like(img)
    red[:, :, 0] = 255

    img[binary] = (
        0.55 * img[binary] +
        0.45 * red[binary]
    )

    overlay = Image.fromarray(
        np.uint8(np.clip(img, 0, 255))
    )

    overlay.thumbnail((thumb_w, thumb_h))

    x = (i % 2) * cell_w
    y = (i // 2) * cell_h

    sheet.paste(overlay, (x, y + 30))

    draw.text(
        (x, y + 5),
        f"{name} | Components: {sorted(components, reverse=True)}",
        fill="black"
    )

sheet.save("small_component_review.png")

print("Saved small_component_review.png")
