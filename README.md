# 🧬 Digital Pathology Mini-Projects

This repository contains two compact deep-learning projects in **digital pathology**, both implemented as Kaggle notebooks.
It demonstrates hands-on experience with **U-Net-based segmentation** and **CNN-based classification** for histopathological images.


---

## 1️⃣ Nuclei Segmentation (U-Net)

**Goal:** Detect and segment cell nuclei from microscopy images.  
**Dataset:** [2018 Data Science Bowl (Kaggle)](https://www.kaggle.com/competitions/data-science-bowl-2018)  
**Model:** U-Net implemented with PyTorch/TensorFlow  
**Key techniques:** Binary cross-entropy loss, data augmentation, dice coefficient, Grad-CAM++

#### 🔍 Visual Results
| Description | Example |
|-------------|----------|
| Sample Data | ![](examples/segmentation/sample_segmentation_data.png) |
| Data Distribution | ![](examples/segmentation/distribution_nuclei_count.png) |
| Training Curve | ![](examples/segmentation/unet_training_curve.png) |
| Predictions | ![](examples/segmentation/prediction_results_unet.png) |
| Explainability (Grad-CAM++) | ![](examples/segmentation/gradcampp_heatmap.png) |

---

## 2️⃣ Tumor Patch Classification (CNN)

**Goal:** Classify histopathology patches as *tumor* or *normal*.  
**Dataset:** [Histopathologic Cancer Detection (Kaggle)](https://www.kaggle.com/competitions/histopathologic-cancer-detection)  
**Model:** Convolutional Neural Network (CNN)  
**Key techniques:** Image normalization, binary cross-entropy, Grad-CAM visualization.

#### 🔍 Visual Results
| Description | Example |
|-------------|----------|
| Class Distribution | ![](examples/classification/class_distribution.png) |
| Sample Patches | ![](examples/classification/sample_patches_each_class.png) |
| Training Curve | ![](examples/classification/training_validation_loss.png) |
| Confusion Matrix | ![](examples/classification/confusion_matrix.png) |
| Grad-CAM (Normal vs Cancer) | ![](examples/classification/gradcam_normal.png) ![](examples/classification/gradcam_cancer.png) |

---

## ⚙️ Environment Setup
```bash
pip install -r requirements.txt
