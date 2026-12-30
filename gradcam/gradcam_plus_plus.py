import torch
import torch.nn.functional as F


class GradCAMPlusPlus:
    """
    Grad-CAM++ for segmentation models.

    Supports channels-last transformer activations and
    channels-first convolutional activations.
    """

    def __init__(self, target_layer):
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self._save_activation
        )

    def _save_activation(self, module, inputs, output):
        self.activations = output

        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, score, output_size):
        """
        Generate a Grad-CAM++ heatmap.

        Args:
            score: Scalar segmentation score.
            output_size: (height, width) of the desired heatmap.
        """

        if self.activations is None:
            raise RuntimeError("No activations captured.")

        self.gradients = None

        if not score.requires_grad:
            raise RuntimeError("Segmentation score has no gradient.")

        score.backward(retain_graph=True)

        if self.gradients is None:
            raise RuntimeError("No gradients captured.")

        activations = self.activations
        gradients = self.gradients

        # Convert transformer [B,H,W,C] to [B,C,H,W].
        if activations.ndim == 4 and activations.shape[-1] > activations.shape[1]:
            activations = activations.permute(0, 3, 1, 2)
            gradients = gradients.permute(0, 3, 1, 2)

        if activations.ndim != 4:
            raise ValueError("Expected four-dimensional activations.")

        grad2 = gradients.pow(2)
        grad3 = gradients.pow(3)

        sum_activations_grad3 = (
            activations * grad3
        ).sum(dim=(2, 3), keepdim=True)

        denominator = 2 * grad2 + sum_activations_grad3

        denominator = torch.where(
            denominator.abs() > 1e-8,
            denominator,
            torch.ones_like(denominator)
        )

        alpha = grad2 / denominator

        weights = (
            alpha * F.relu(gradients)
        ).sum(dim=(2, 3), keepdim=True)

        heatmap = (
            weights * activations
        ).sum(dim=1, keepdim=True)

        heatmap = F.relu(heatmap)

        heatmap = F.interpolate(
            heatmap,
            size=output_size,
            mode="bilinear",
            align_corners=False
        )

        heatmap = heatmap[0, 0]

        heatmap = heatmap - heatmap.min()
        heatmap = heatmap / (heatmap.max() + 1e-8)

        if not torch.isfinite(heatmap).all():
            raise RuntimeError("Grad-CAM++ produced invalid values.")

        return heatmap.detach()

    def close(self):
        """Remove the registered forward hook."""
        self.forward_handle.remove()
