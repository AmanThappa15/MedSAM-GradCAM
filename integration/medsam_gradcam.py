import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.transform import resize
from segment_anything import sam_model_registry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gradcam.gradcam_plus_plus import GradCAMPlusPlus


def load_image(path):
    image = imread(str(path))
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3 and image.shape[2] > 3:
        image = image[:, :, :3]

    h, w = image.shape[:2]
    resized = resize(image, (1024, 1024), order=3,
                     preserve_range=True, anti_aliasing=True).astype(np.uint8)
    resized = resized.astype(np.float32)
    resized = (resized - resized.min()) / max(
        float(resized.max() - resized.min()), 1e-8)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).unsqueeze(0).float()
    return image, tensor, h, w


def load_mask(path, h, w):
    mask = imread(str(path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.shape != (h, w):
        raise ValueError("Image and mask dimensions do not match.")
    binary = mask > 127
    if not binary.any():
        raise ValueError("Ground-truth mask is empty.")
    return binary


def save_overlay(image, heatmap, path, title):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image, cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.45)
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(image_path, mask_path, checkpoint, output):
    device = torch.device("cpu")
    image, image_tensor, h, w = load_image(image_path)
    gt_mask = load_mask(mask_path, h, w)
    image_tensor = image_tensor.to(device)

    ys, xs = np.where(gt_mask)
    box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                   dtype=np.float32)
    box *= np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h],
                    dtype=np.float32)
    box_tensor = torch.tensor(box, dtype=torch.float32,
                              device=device)[None, None, :]

    print("Loading pretrained MedSAM...")
    model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
    model.to(device)
    model.eval()

    cam = GradCAMPlusPlus(model.image_encoder.blocks[-1])
    model.zero_grad(set_to_none=True)

    print("Running MedSAM...")
    embedding = model.image_encoder(image_tensor)
    sparse, dense = model.prompt_encoder(
        points=None, boxes=box_tensor, masks=None)

    logits, _ = model.mask_decoder(
        image_embeddings=embedding,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False)

    full_logits = F.interpolate(
        logits, size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    gt_tensor = torch.from_numpy(gt_mask).to(device)
    gt_score = full_logits[gt_tensor].mean()

    probabilities = torch.sigmoid(full_logits).detach()
    pred_mask = probabilities > 0.5
    if not pred_mask.any():
        threshold = torch.quantile(probabilities.flatten(), 0.99)
        pred_mask = probabilities >= threshold

    pred_score = full_logits[pred_mask].mean()
    pred_mask_np = pred_mask.cpu().numpy()

    print("Generating GT-guided heatmap...")
    gt_heatmap = cam.generate(gt_score, (h, w)).cpu().numpy()

    print("Generating prediction-guided heatmap...")
    pred_heatmap = cam.generate(pred_score, (h, w)).cpu().numpy()
    cam.close()

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.stem

    save_overlay(image, gt_heatmap, output,
                 "MedSAM - GT-Guided Grad-CAM++")
    save_overlay(image, pred_heatmap,
                 output.parent / f"{stem}_pred_guided.png",
                 "MedSAM - Prediction-Guided Grad-CAM++")

    np.save(output.parent / f"{stem}_heatmap.npy", gt_heatmap)
    np.save(output.parent / f"{stem}_pred_heatmap.npy", pred_heatmap)
    plt.imsave(output.parent / f"{stem}_heatmap.png",
               gt_heatmap, cmap="jet")
    plt.imsave(output.parent / f"{stem}_pred_heatmap.png",
               pred_heatmap, cmap="jet")
    plt.imsave(output.parent / f"{stem}_prediction_mask.png",
               pred_mask_np, cmap="gray")

    print("SUCCESS: Both Grad-CAM++ methods generated.")
    print("GT overlay:", output.resolve())
    print("Prediction overlay:",
          (output.parent / f"{stem}_pred_guided.png").resolve())
    print("Prediction mask:",
          (output.parent / f"{stem}_prediction_mask.png").resolve())
    print("GT heatmap range:", float(gt_heatmap.min()),
          float(gt_heatmap.max()))
    print("Prediction heatmap range:", float(pred_heatmap.min()),
          float(pred_heatmap.max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/gt_gradcam_0000.png")
    args = parser.parse_args()
    run(args.image, args.mask, args.checkpoint, args.output)
