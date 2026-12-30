from pathlib import Path
from PIL import Image, ImageDraw
import math

root = Path("outputs")
samples = sorted(root.glob("test_gradcam_*_prediction_mask.png"))

if not samples:
    raise SystemExit("No test prediction masks found.")

columns = 4
cell_w, cell_h = 320, 270
rows = math.ceil(len(samples) / 1)
sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
draw = ImageDraw.Draw(sheet)

for i, mask_file in enumerate(samples):
    sample = mask_file.stem.replace("test_gradcam_", "").replace("_prediction_mask", "")
    files = [
        (f"GT overlay {sample}", root / f"test_gradcam_{sample}.png"),
        (f"Prediction overlay {sample}", root / f"test_gradcam_{sample}_pred_guided.png"),
        (f"GT heatmap {sample}", root / f"test_gradcam_{sample}_heatmap.png"),
        (f"Prediction mask {sample}", mask_file)
    ]

    row = i
    for col, (label, path) in enumerate(files):
        if not path.exists():
            continue
        img = Image.open(path).convert("RGB")
        img.thumbnail((cell_w - 12, cell_h - 42))
        x = col * cell_w
        y = row * cell_h
        draw.text((x + 6, y + 5), label, fill="black")
        sheet.paste(img, (x + 6, y + 30))

sheet.save(root / "test_visual_inspection.png")
print("Saved outputs/test_visual_inspection.png")
