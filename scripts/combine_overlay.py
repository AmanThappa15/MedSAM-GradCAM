
from pathlib import Path
from PIL import Image, ImageDraw

folder = Path("overlay_results")
files = sorted(folder.glob("*.jpg"))

thumb_w = 350
thumb_h = 250
cols = 3
rows = (len(files) + cols - 1) // cols

sheet = Image.new(
    "RGB",
    (cols * thumb_w, rows * (thumb_h + 35)),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, path in enumerate(files):
    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb_w - 10, thumb_h - 10))

    x = (i % cols) * thumb_w
    y = (i // cols) * (thumb_h + 35)

    sheet.paste(img, (x, y + 30))
    draw.text((x + 5, y + 5), path.name, fill="black")

sheet.save("final_overlay_review.png")

print("Saved final_overlay_review.png")
