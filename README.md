\# MedSAM with Grad-CAM++ Explainability



\## Overview



This project integrates Grad-CAM++ with the Medical Segment Anything Model (MedSAM) to visualize image regions contributing to segmentation predictions on thyroid ultrasound images from the TN3K dataset.



\## Project Components



\- MedSAM ViT-B segmentation model.

\- Grad-CAM++ implementation using activation hooks and gradients.

\- Ground-truth-guided and prediction-guided explanation maps.

\- Segmentation mask visualization.

\- Dice and IoU evaluation.



\## Repository Structure



\- `gradcam/` — Grad-CAM++ implementation.

\- `integration/` — MedSAM integration and augmentation.

\- `README.md` — Project documentation.



\## Requirements



\- Python 3.10

\- PyTorch and torchvision

\- NumPy

\- Matplotlib

\- Pillow

\- scikit-image

\- SciPy

\- Official MedSAM repository and ViT-B checkpoint.



\## Dataset



TN3K thyroid ultrasound dataset, containing training and test images and masks.



The dataset and model checkpoint are stored separately and are not included in this repository.



\## Execution



Run from the project root:



```powershell

conda run -n medsam python .\\integration\\medsam\_gradcam.py

```



Ensure dataset and checkpoint paths in the script match your local environment.



\## Preliminary Results



Five TN3K training samples were evaluated using ground-truth-derived bounding-box prompts.



| Sample | Dice |

|---|---:|

| 0000 | 0.9276 |

| 0001 | 0.9162 |

| 0002 | 0.9067 |

| 0003 | 0.2502 |

| 0004 | 0.8297 |

| \*\*Mean\*\* | \*\*0.7661\*\* |



These results are preliminary and do not represent test-set performance.



\## Grad-CAM++ Methodology



The final image encoder transformer block is used as the target layer. Activation gradients are used to calculate channel weights and generate spatial explanation maps.



The implementation uses a gradient-power approximation involving squared and cubed gradients rather than explicitly calculating higher-order derivatives.



Two explanation targets are used:



1\. Ground-truth-guided: mean segmentation logits inside the ground-truth mask.

2\. Prediction-guided: mean segmentation logits inside the predicted foreground mask.



\## Limitations



\- Ground-truth-derived bounding boxes are used as prompts; segmentation is not fully automatic.

\- Only five training samples have been evaluated.

\- Sample 0003 demonstrates a substantial segmentation failure.

\- Similar explanation maps can occur when target regions overlap.

\- Heatmaps do not establish clinically meaningful localization.

\- This project is a research demonstration, not a clinical diagnostic system.



\## Acknowledgements



MedSAM and TN3K are acknowledged as the foundations of this project. Please follow their original publications, licenses, and dataset usage requirements.

