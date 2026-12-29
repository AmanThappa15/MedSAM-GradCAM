from pathlib import Path
from PIL import Image
import numpy as np

mask_dir = Path("Thyroid Dataset/tn3k/trainval-mask")

for filename in ["0000.jpg", "0001.jpg", "0002.jpg", "0003.jpg", "0004.jpg"]:
    path = mask_dir / filename

    mask = np.array(Image.open(path).convert("L"))

    print(f"\n========== {filename} ==========")
    print("Minimum:", mask.min())
    print("Maximum:", mask.max())
    print("Mean:", mask.mean())

    print("Pixels <= 10:", np.sum(mask <= 10))
    print("Pixels between 11 and 127:", np.sum((mask > 10) & (mask < 128)))
    print("Pixels >= 128:", np.sum(mask >= 128))

    print("Percentage >= 128:", np.mean(mask >= 128) * 100)
