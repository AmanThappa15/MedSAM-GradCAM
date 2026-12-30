from pathlib import Path
import csv
import numpy as np
import imageio.v3 as iio

root = Path("outputs")
mask_dir = Path(r"C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\test-mask")

rows = []

for pred_file in sorted(root.glob("test_gradcam_*_prediction_mask.png")):
    sample = pred_file.stem.replace("test_gradcam_", "").replace("_prediction_mask", "")
    gt_file = mask_dir / f"{sample}.jpg"

    if not gt_file.exists():
        continue

    gt = iio.imread(gt_file)
    if gt.ndim == 3:
        gt = gt[..., 0]
    gt = gt > 127

    results = []
    for suffix in ["heatmap", "pred_heatmap"]:
        cam = np.load(root / f"test_gradcam_{sample}_{suffix}.npy")

        if cam.shape != gt.shape:
            raise ValueError(f"Shape mismatch: {sample}")

        total = cam.sum()
        energy = cam[gt].sum() / max(total, 1e-12)
        area = gt.mean()
        enrichment = energy / max(area, 1e-12)
        pointing = bool(gt.ravel()[np.argmax(cam)])

        results.extend([energy, enrichment, int(pointing)])

    rows.append([sample, gt.mean(), *results])

header = [
    "Sample", "GT_area_fraction",
    "GT_CAM_energy", "GT_CAM_enrichment", "GT_CAM_pointing",
    "Pred_CAM_energy", "Pred_CAM_enrichment", "Pred_CAM_pointing"
]

with open(root / "explanation_evaluation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

a = np.array([r[1:] for r in rows], dtype=float)

print("Samples:", len(rows))
print("Mean GT area fraction:", round(a[:, 0].mean(), 4))
print("Mean GT-CAM localization:", round(a[:, 1].mean(), 4))
print("Mean prediction-CAM localization:", round(a[:, 4].mean(), 4))
print("Mean GT-CAM enrichment:", round(a[:, 2].mean(), 4))
print("Mean prediction-CAM enrichment:", round(a[:, 5].mean(), 4))
print("GT-CAM pointing accuracy:", round(a[:, 3].mean(), 4))
print("Prediction-CAM pointing accuracy:", round(a[:, 6].mean(), 4))
print("Saved outputs/explanation_evaluation.csv")
