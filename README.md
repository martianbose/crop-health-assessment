## Overview

This repository presents an end-to-end pattern recognition and machine learning framework for automated tomato foliar pathology classification across six PlantVillage categories (Healthy, Bacterial Spot, Early Blight, Late Blight, Septoria Leaf Spot, and Leaf Mold). It benchmarks a compact 12-dimensional handcrafted descriptor pipeline (6 GLCM texture features and 6 RGB channel mean/std statistics) against a 3-block CustomCropCNN trained on 224x224 RGB tensors, alongside a Streamlit diagnostic interface and supporting coursework documentation.

## System Architecture

```mermaid
flowchart LR
    A["PlantVillage Tomato Images (N=330)"] --> B["Resize 224x224 & Stratified 70/15/15 Split"]
    B --> C["12-D Features: 6 GLCM + 6 RGB Stats"]
    B --> D["ImageNet Tensor + Train Augmentations"]
    C --> E["SVM (RBF: 94.00%) & RF (92.00%)"]
    D --> F["CustomCropCNN (3-Block: 90.00%)"]
    F --> G["Streamlit Diagnostic App"]
```

## System Architecture

![System Architecture](assets/system_architecture.png)

# Crop Health Assessment Using Pattern Recognition and Machine Learning

Six-class PlantVillage tomato foliar pathology classifier comparing 12-D handcrafted features (6 GLCM + 6 RGB stats) against a 3-block CustomCropCNN.

## Canonical Benchmark (N = 330, 70/15/15 Split)
- SVM (RBF, C=1, gamma=0.01): 94.00% (47/50)
- Random Forest (250 trees, max_depth=10): 92.00% (46/50)
- CustomCropCNN (3-block, 15 epochs): 90.00% (45/50)

> Note: experiments/defense_slides_n6225.pptx records a separate N=6,225 run (92.6% CNN).
