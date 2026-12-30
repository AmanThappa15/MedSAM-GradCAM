# MedSAM with Grad-CAM++ Explainability

## Overview

This project integrates Grad-CAM++ with the Medical Segment Anything Model (MedSAM) to investigate visual explanations of thyroid nodule segmentation in ultrasound images from the TN3K dataset.

The project generates ground-truth-guided and prediction-guided explanation maps and evaluates segmentation performance using Dice and Intersection over Union (IoU).

## Project Components

- MedSAM ViT-B pretrained segmentation model.
- Grad-CAM++ implementation using activation hooks and gradients.
- Ground-truth-guided and prediction-guided explanation maps.
- Segmentation mask and heatmap visualization.
- Dice and IoU evaluation.
- Quantitative explanation evaluation.
- Two-sample thyroid ultrasound demonstration.

## Repository Structure

- `gradcam/` - Grad-CAM++ implementation.
- `integration/` - MedSAM and Grad-CAM++ integration.
- `outputs/` - Generated masks, heatmaps, evaluation results and reports.
- `demo.ps1` - Single-command thyroid ultrasound demonstration.
- `run_batch.ps1` - Batch evaluation on test images.
- `evaluate_batch.py` - Segmentation and CAM evaluation.
- `evaluate_explanations.py` - Explanation localization evaluation.
- `make_contact_sheet.py` - Generates a visual summary of test experiments.
- `visualize_0004.py` - Generates detailed visual comparison for sample 0004.

## Requirements

- Python 3.10
- PyTorch
- torchvision
- NumPy
- Matplotlib
- Pillow
- scikit-image
- SciPy
- Official MedSAM repository and ViT-B checkpoint

The experiments were run using a CPU-based PyTorch environment.

## Dataset and Checkpoint

The TN3K thyroid ultrasound dataset is used.

The dataset contains training and test images with corresponding segmentation masks.

The dataset and pretrained MedSAM checkpoint are stored separately and are not included in this repository.

## Execution

Run the complete thyroid ultrasound demonstration from the project root:

```powershell
.\demo.ps1
```

The demonstration runs two TN3K experiments:

1. **Training sample 0000:** Demonstrates MedSAM segmentation and Grad-CAM++ explanations on a training image.
2. **Test sample 0004:** Demonstrates the same pipeline on an independent test image.

Each experiment generates:

- Ground-truth-guided Grad-CAM++ visualization.
- Prediction-guided Grad-CAM++ visualization.
- Predicted segmentation mask.
- Explanation heatmaps.

Generated results are saved in the `outputs/` directory.

**Important:** Both experiments use ground-truth-derived bounding-box prompts. The test experiment is therefore an oracle-prompted segmentation evaluation, not fully automatic segmentation.

For individual images, the integration script accepts image, mask, checkpoint and output paths.

## Segmentation Evaluation

### Five Training Samples

Five training samples were evaluated using ground-truth-derived bounding-box prompts.

| Sample | Dice | IoU |
|---|---:|---:|
| 0000 | 0.9276 | 0.8650 |
| 0001 | 0.9162 | 0.8454 |
| 0002 | 0.9067 | 0.8293 |
| 0003 | 0.2502 | 0.1430 |
| 0004 | 0.8297 | 0.7090 |
| **Mean** | **0.7661** | **0.6783** |

### Ten Test Samples

The first ten test images, selected in filename order, were evaluated.

| Metric | Mean |
|---|---:|
| Dice | 0.8869 |
| IoU | 0.8077 |
| GT-CAM localization energy | 0.1280 |
| Prediction-CAM localization energy | 0.1262 |
| CAM correlation | 0.9324 |

Dice standard deviation: 0.0920.

IoU standard deviation: 0.1330.

Detailed results are saved in `outputs/test_evaluation.csv`.

## Explanation Evaluation

Additional explanation metrics were calculated for the ten test samples.

| Metric | GT-guided CAM | Prediction-guided CAM |
|---|---:|---:|
| Mean enrichment | 0.8631 | 0.8322 |
| Pointing-game accuracy | 10% | 10% |

Detailed results are saved in `outputs/explanation_evaluation.csv`.

The mean enrichment values below 1 indicate that the heatmap energy inside the ground-truth region was below the corresponding uniform-area baseline on average.

The high CAM correlation indicates similarity between the two explanation maps, but does not establish explanation faithfulness or clinical validity.

## Grad-CAM++ Methodology

The final transformer block of the MedSAM image encoder is used as the target layer.

Activation gradients are used to calculate channel weights and generate spatial explanation maps.

The implementation uses a gradient-power approximation involving squared and cubed gradients rather than explicitly calculating higher-order derivatives. Therefore, it should be understood as an approximation of Grad-CAM++.

Two explanation targets are generated:

1. **Ground-truth-guided:** Mean segmentation logits inside the ground-truth mask.
2. **Prediction-guided:** Mean segmentation logits inside the predicted foreground mask.

## Limitations

- Ground-truth-derived bounding boxes are used as prompts; segmentation is not fully automatic.
- The test experiment covers only ten images and is not a full TN3K test-set evaluation.
- The first ten test images were selected in filename order.
- Sample 0003 in the training experiment demonstrates a substantial segmentation failure.
- Explanation localization metrics are limited, with mean enrichment below 1.
- Pointing-game accuracy is low and is influenced by the size of the target region.
- Similar explanation maps do not establish causal faithfulness.
- The gradient-power implementation is an approximation rather than an exact higher-order Grad-CAM++ calculation.
- The project has not undergone clinical validation.

## Acknowledgements

MedSAM and the TN3K dataset are acknowledged as the foundations of this project. Please follow their original publications, licenses and dataset usage requirements.

## Disclaimer

This project is intended for research and educational purposes only. It is not a clinically validated diagnostic system.
