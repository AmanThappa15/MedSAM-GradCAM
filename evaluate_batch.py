from pathlib import Path
import csv
import numpy as np
import imageio.v3 as iio

root = Path("outputs")
test_images = Path(r"C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k\test-mask")

rows = []

for pred_file in sorted(root.glob("test_gradcam_*_prediction_mask.png")):
    sample = pred_file.stem.replace("test_gradcam_", "").replace("_prediction_mask", "")
    gt_file = test_images / f"{sample}.jpg"
    gt = iio.imread(gt_file)
    pred = iio.imread(pred_file)

    if gt.ndim == 3:
        gt = gt[..., 0]
    if pred.ndim == 3:
        pred = pred[..., 0]

    if gt.shape != pred.shape:
        print("Skipping size mismatch:", sample)
        continue

    gt = gt > 127
    pred = pred > 127

    intersection = np.logical_and(gt, pred).sum()
    dice = 2 * intersection / max(gt.sum() + pred.sum(), 1)
    iou = intersection / max(np.logical_or(gt, pred).sum(), 1)

    gt_cam = np.load(root / f"test_gradcam_{sample}_heatmap.npy")
    pred_cam = np.load(root / f"test_gradcam_{sample}_pred_heatmap.npy")

    energy_gt = gt_cam[gt].sum() / max(gt_cam.sum(), 1e-12)
    energy_pred = pred_cam[gt].sum() / max(pred_cam.sum(), 1e-12)
    correlation = np.corrcoef(gt_cam.ravel(), pred_cam.ravel())[0, 1]

    rows.append([sample, dice, iou, energy_gt, energy_pred, correlation])

if not rows:
    raise SystemExit("No evaluation results found.")

with open(root / "test_evaluation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Sample", "Dice", "IoU", "GT_CAM_localization", "Pred_CAM_localization", "CAM_correlation"])
    writer.writerows(rows)

data = np.array([r[1:] for r in rows], dtype=float)

print("\nSamples evaluated:", len(rows))
print("Mean Dice:", round(data[:, 0].mean(), 4))
print("Mean IoU:", round(data[:, 1].mean(), 4))
print("Mean GT-CAM localization:", round(data[:, 2].mean(), 4))
print("Mean prediction-CAM localization:", round(data[:, 3].mean(), 4))
print("Mean CAM correlation:", round(np.nanmean(data[:, 4]), 4))
print("Dice standard deviation:", round(data[:, 0].std(), 4))
print("IoU standard deviation:", round(data[:, 1].std(), 4))
print("Saved outputs/test_evaluation.csv")
