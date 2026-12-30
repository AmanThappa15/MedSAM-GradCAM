import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

base = Path(r"C:\Users\DELL\OneDrive\Desktop\Thyroid Dataset\Thyroid Dataset\tn3k")
out = Path("outputs")

image = np.array(Image.open(base / "test-image" / "0004.jpg").convert("L"))
gt = np.array(Image.open(base / "test-mask" / "0004.jpg").convert("L"))
pred = np.array(Image.open(out / "test_gradcam_0004_prediction_mask.png").convert("L"))
gt_cam = np.load(out / "test_gradcam_0004_heatmap.npy")
pred_cam = np.load(out / "test_gradcam_0004_pred_heatmap.npy")

gt = (gt > 127).astype(np.uint8)
pred = (pred > 127).astype(np.uint8)

fig, ax = plt.subplots(1, 5, figsize=(22, 5))

ax[0].imshow(image, cmap="gray")
ax[0].set_title("Original ultrasound")

ax[1].imshow(image, cmap="gray")
ax[1].contour(gt, levels=[0.5], colors=["lime"], linewidths=1.5)
ax[1].set_title("Ground-truth contour")

ax[2].imshow(image, cmap="gray")
ax[2].contour(pred, levels=[0.5], colors=["red"], linewidths=1.5)
ax[2].set_title("Predicted mask contour")

im1 = ax[3].imshow(gt_cam, cmap="jet", vmin=0, vmax=1)
ax[3].set_title("GT-guided CAM")
fig.colorbar(im1, ax=ax[3], fraction=0.046)

im2 = ax[4].imshow(pred_cam, cmap="jet", vmin=0, vmax=1)
ax[4].set_title("Prediction-guided CAM")
fig.colorbar(im2, ax=ax[4], fraction=0.046)

for a in ax:
    a.axis("off")

fig.suptitle("MedSAM + Grad-CAM++ | Test sample 0004", fontsize=15)
plt.tight_layout()
fig.savefig(out / "sample_0004_full_comparison.png", dpi=250,
            bbox_inches="tight")
plt.close(fig)

print("Saved:", out / "sample_0004_full_comparison.png")
