# System Architecture – MedSAM-GradCAM

## 1. Overview

MedSAM-GradCAM is an Explainable Artificial Intelligence (XAI) pipeline that combines **Medical Segment Anything Model (MedSAM)** with **Grad-CAM++** to perform thyroid nodule segmentation and provide visual explanations of the model's predictions.

The system consists of four major stages:

1. **Data Preparation:** Loading and preprocessing thyroid ultrasound images and their corresponding ground-truth masks.
2. **Medical Image Segmentation:** Using MedSAM to identify and segment thyroid nodules with bounding-box prompts.
3. **Explainability:** Applying Grad-CAM++ to visualize image regions contributing to the segmentation prediction.
4. **Evaluation:** Assessing segmentation accuracy and explanation localization using quantitative metrics.

## 2. High-Level System Architecture

The following diagram illustrates the complete workflow:

```mermaid
flowchart TD
    A["TN3K Dataset"] --> B["Data Preprocessing"]

    B --> C["Ultrasound Image"]
    B --> D["Ground-Truth Segmentation Mask"]

    D --> E["Bounding Box Extraction"]
    C --> F["MedSAM Segmentation Pipeline"]
    E --> F

    F --> G["Image Encoder (ViT-B)"]
    E --> H["Prompt Encoder"]
    
    G --> I["Image Embeddings"]
    H --> J["Prompt Embeddings"]

    I --> K["Mask Decoder"]
    J --> K

    K --> L["Segmentation Logits"]
    L --> M["Predicted Segmentation Mask"]

    G --> N["Grad-CAM++ Explainability"]
    L --> N

    N --> O["Ground-Truth-Guided CAM"]
    N --> P["Prediction-Guided CAM"]

    M --> Q["Visualization"]
    O --> Q
    P --> Q

    Q --> R["Final Explainability Results"]

    M --> S["Segmentation Evaluation"]
    O --> T["Explanation Evaluation"]
    P --> T
```

*Note: The ground-truth mask is used to derive bounding-box prompts in the documented evaluation pipeline. It is not an independently predicted localization.*

## 3. MedSAM Segmentation Architecture

MedSAM is based on the Segment Anything Model (SAM), adapted for medical image segmentation.

It consists of three primary components:

### 3.1 Image Encoder

- Uses a Vision Transformer (ViT-B) backbone.
- Processes the input ultrasound image.
- Extracts high-dimensional visual features.
- Generates image embeddings used by the mask decoder.

### 3.2 Prompt Encoder

- Receives bounding-box coordinates specifying the region of interest.
- Converts spatial prompts into prompt embeddings.
- Provides localization information to guide segmentation.

### 3.3 Mask Decoder

- Receives image embeddings and prompt embeddings.
- Combines visual and spatial information.
- Generates segmentation logits.
- Produces the final binary segmentation mask after post-processing.

### MedSAM Internal Workflow

```mermaid
flowchart LR
    A["Ultrasound Image"] --> B["Image Encoder (ViT-B)"]
    B --> C["Image Embeddings"]

    D["Bounding Box Prompt"] --> E["Prompt Encoder"]
    E --> F["Prompt Embeddings"]

    C --> G["Mask Decoder"]
    F --> G

    G --> H["Segmentation Logits"]
    H --> I["Binary Segmentation Mask"]
```

## 4. Grad-CAM++ Explainability Architecture

Grad-CAM++ is integrated with MedSAM to provide visual explanations of the segmentation model's predictions.

Instead of treating the segmentation output as a black box, the explainability module examines feature activations and gradients within the image encoder.

### 4.1 Feature Extraction

The final transformer block of the ViT image encoder is used as the target layer.

Forward hooks capture feature activations, while gradient hooks capture the gradients generated during backpropagation.

### 4.2 Gradient-Based Importance Calculation

Grad-CAM++ uses gradient information to estimate the importance of individual feature channels.

The implementation uses squared and cubed gradient terms to approximate the importance weights.

### 4.3 Heatmap Generation

The weighted feature activations are combined to generate a spatial heatmap.

The heatmap is resized to the original image dimensions and overlaid on the ultrasound image to visualize the regions contributing to the segmentation output.

### Grad-CAM++ Workflow

```mermaid
flowchart TD
    A["MedSAM Image Encoder"] --> B["Target Layer: Final ViT-B Transformer Block"]

    B --> C["Forward Pass"]
    C --> D["Capture Feature Activations"]

    E["Segmentation Logits"] --> F["Target Score Selection"]
    F --> G["Backward Pass"]

    G --> H["Capture Gradients"]

    D --> I["Gradient-Based Importance Weights"]
    H --> I

    I --> J["Weighted Feature Combination"]
    J --> K["ReLU Activation"]
    K --> L["Spatial Heatmap"]

    L --> M["Resize and Normalize"]
    M --> N["Overlay on Ultrasound Image"]
    N --> O["Grad-CAM++ Visualization"]
```

## 5. Explainability Strategies

The implementation evaluates two types of CAM explanations.

| Strategy | Description |
|---|---|
| Ground-Truth-Guided CAM | Uses the ground-truth nodule region to define the segmentation-logit target score. |
| Prediction-Guided CAM | Uses the predicted foreground region to define the segmentation-logit target score. |

Comparing these explanations helps investigate whether the model focuses on similar image regions when evaluated against the actual nodule region and its own predicted segmentation.

## 6. Evaluation Architecture

The system evaluates segmentation quality and explanation localization independently.

### 6.1 Segmentation Evaluation

The predicted segmentation mask is compared against the ground-truth mask.

Metrics:

- **Dice Similarity Coefficient (DSC):** Measures the overlap between predicted and ground-truth masks.
- **Intersection over Union (IoU):** Measures the ratio of intersection to union between the two masks.

### 6.2 Explainability Evaluation

The generated CAM maps are evaluated using:

- **Localization Energy:** Measures the CAM activation concentrated within the target region.
- **Mean Enrichment:** Evaluates the relative concentration of CAM activation in the target region.
- **Pointing Game Accuracy:** Checks whether the maximum CAM activation falls within the target region.
- **CAM Correlation:** Measures the similarity between the two generated CAM maps.

## 7. Complete Evaluation Workflow

```mermaid
flowchart TD
    A["Predicted Segmentation Mask"] --> B["Compare with Ground Truth"]
    B --> C["Dice Coefficient"]
    B --> D["IoU"]

    E["Ground-Truth-Guided CAM"] --> F["Explanation Evaluation"]
    G["Prediction-Guided CAM"] --> F

    F --> H["Localization Energy"]
    F --> I["Mean Enrichment"]
    F --> J["Pointing Game Accuracy"]
    F --> K["CAM Correlation"]

    C --> L["Final Evaluation Report"]
    D --> L
    H --> L
    I --> L
    J --> L
    K --> L
```

## 8. Key Architectural Characteristics

- **Foundation Model:** Utilizes pretrained MedSAM with a ViT-B image encoder.
- **Prompt-Based Segmentation:** Uses bounding-box prompts to guide segmentation.
- **Explainable AI:** Integrates Grad-CAM++ for gradient-based visual interpretation.
- **Dual Explanation Strategy:** Generates ground-truth-guided and prediction-guided CAM maps.
- **Quantitative Evaluation:** Evaluates both segmentation accuracy and explanation localization.

## 9. Architectural Summary

The architecture combines a medical image segmentation foundation model with a gradient-based explainability technique.

MedSAM performs the primary segmentation task, while Grad-CAM++ provides visual insights into the image features contributing to the segmentation output.

The integration creates a pipeline for studying both the segmentation performance and interpretability of deep learning models in thyroid ultrasound imaging.

**Important:** The generated heatmaps provide model-based visual explanations and should not be interpreted as proof of clinical reasoning or diagnostic validity.