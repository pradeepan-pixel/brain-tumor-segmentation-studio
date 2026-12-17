<p align="center">
  <img src="screenshots/banner.png" alt="Brain Tumor Segmentation Studio Banner" width="100%">
</p>

<h1 align="center">Brain Tumor Segmentation Studio</h1>

<p align="center">
A Deep Learning Desktop Application for Brain Tumor Segmentation from Multi-Modal MRI using a Custom 3D U-Net
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red?style=for-the-badge&logo=pytorch)
![PyQt6](https://img.shields.io/badge/PyQt6-Desktop%20GUI-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</p>

---

#  Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Application Preview](#-application-preview)
- [System Architecture](#️-system-architecture)
- [Methodology](#-methodology)
- [Results](#-results)
- [Limitations](#-limitations)
- [Automated PDF Report](#-automated-pdf-report)
- [Dataset](#-dataset)
- [Technologies Used](#️-technologies-used)
- [Project Structure](#-project-structure)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Future Improvements](#-future-improvements)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)

---

# Project Overview

Brain Tumor Segmentation Studio is a desktop application that automatically detects and segments brain tumors from multi-modal MRI scans using a custom-built **3D U-Net** deep learning model trained on the **BraTS2021 dataset**.

The application provides an end-to-end workflow—from loading MRI scans and performing segmentation to visualizing results in both **2D and 3D**, computing tumor statistics, and exporting reports.

---

#  Key Features

- Custom 3D U-Net implementation in PyTorch
-  Multi-modal MRI support (FLAIR, T1, T1CE, T2)
-  Interactive PyQt6 desktop application
-  Automatic tumor segmentation
-  Interactive 3D tumor visualization
-  2D MRI slice viewer
-  Tumor volume and prediction statistics
-  PDF report generation
-  Model checkpoint loading
-  GPU acceleration using CUDA

---

# Application Preview

##  Home Screen

![Home](screenshots/homepage.png)

The application's landing screen, where a patient case and trained model are selected before running inference.

---

##  Loading Patient MRI

![Patient](screenshots/patients_load.png)

Loading a BraTS2021 patient folder — all four MRI modalities (FLAIR, T1, T1CE, T2) are read in and prepared for the pipeline.

---

##  Loading Trained Model

![Model](screenshots/model.png)

Loading a trained `.pth` checkpoint into the app for inference.

---

##  Brain Tumor Prediction

![Prediction](screenshots/prediction_074.png)

Segmentation output overlaid on the MRI slice, showing the predicted tumor region.

---

##  3D Tumor Visualization

![3D](screenshots/3d_generated.png)

Interactive 3D reconstruction of the segmented tumor volume.

---

##  3D Surface Rendering

![Surface](screenshots/3d_volume.png)

Surface-rendered view of the tumor volume for closer inspection of shape and boundaries.

---

##  3D Wireframe

![Wireframe](screenshots/3d_wireframe.png)

Wireframe rendering mode, useful for viewing internal tumor structure alongside the surface mesh.

---

# System Architecture

```text
               BraTS2021 Dataset
                      │
                      ▼
         MRI Preprocessing Pipeline
                      │
                      ▼
              Custom 3D U-Net
                      │
                      ▼
            Trained Model (.pth)
                      │
                      ▼
          PyQt6 Desktop Application
                      │
      ┌───────────────┴───────────────┐
      ▼                               ▼
 2D MRI Viewer                 3D Tumor Viewer
      │                               │
      └───────────────┬───────────────┘
                      ▼
          Prediction & PDF Report
```

---

# Methodology

## 1️ Input MRI

- Multi-modal MRI volumes
- FLAIR
- T1
- T1CE
- T2

![Input](screenshots/1_input_3d.png)

---

## 2️MRI Preprocessing

- Intensity normalization
- Volume resizing
- Tensor conversion

![Preprocessing](screenshots/2_preprocessing.png)

---

## 3️ Feature Extraction

The encoder extracts hierarchical spatial features using 3D convolutions.

![Features](screenshots/3_features.png)

---

## 4️ Segmentation Output

The decoder reconstructs a voxel-wise tumor mask.

![Segmentation](screenshots/4_segmentation.png)

---

## 5️ Tumor Classification

The predicted segmentation is used to determine whether a tumor is present and to compute tumor statistics.

![Classification](screenshots/5_classification.png)

---

## 6️ Complete Pipeline

![Pipeline](screenshots/6_methodology.png)

---

# Results

Training used 184 BraTS2021 patients. The shipped checkpoint (`best.pth`, epoch 36) reached a **training Dice of about 0.85**, and about **0.86 Dice** on a sample held-out test patient (see `COMPLETEOVERVIEW.md`).

The table below is **one example prediction** (a single patient, BraTS2021_00043), not an average over a test set.

| Metric | Value |
|---------|------:|
| Dataset | BraTS2021 |
| Model | Custom 3D U-Net |
| Output | Binary Whole Tumor Segmentation |
| Epoch | 36 |
| Inference Time | **2.76 s** |
| Dice Score | **0.9461** |
| Jaccard (IoU) | **0.8977** |
| Sensitivity | **0.9978** |
| Precision | **0.8995** |
| Tumor Volume | **109.504 ml** |
| Confidence | **0.946** |

> Single-case example: **BraTS2021_00043**. Scores on other patients vary.

---

#  Project Scope & Limitations

- The current implementation focuses on **whole tumor (WT) segmentation** using a binary classification approach, providing a clear and efficient demonstration of 3D medical image segmentation.

- The project is developed and evaluated using the **BraTS2021 dataset**, ensuring consistency with a widely recognized benchmark in brain tumor segmentation research.

- The desktop application is designed for **academic learning, research, and project demonstration**, showcasing the complete workflow from MRI loading and preprocessing to segmentation, visualization, and report generation.

- Performance may vary when applied to MRI scans acquired using different scanners, imaging protocols, or datasets outside the training distribution.

- Future versions can be extended to support **multi-class tumor sub-region segmentation**, additional datasets, and enhanced clinical visualization features.

---

# Automated PDF Report

After every prediction, **Brain Tumor Segmentation Studio** automatically generates a detailed PDF report summarizing the prediction results, quantitative metrics, visualizations, and inference methodology.

## Report Includes

- Patient Information
-  Inference Time
-  Tumor Volume & Voxel Count
-  Maximum Tumor Diameter
-  Tumor Bounding Box & Centroid
-  Dice Score
-  Jaccard (IoU)
-  Sensitivity (Recall)
-  Precision
-  3D MRI Visualization
-  MRI Preprocessing Output
-  Encoder Feature Maps
-  Segmentation Output
-  Classification Probability Map
-  Complete Methodology Explanation

## Report Preview

![Report Preview](screenshots/report.png)

##  Sample PDF

**[Download Sample Prediction Report](docs/sample_report.pdf)**

The generated report is useful for documentation, analysis, project demonstrations, and research presentations.

---

# Dataset

This project was trained and evaluated using the **BraTS2021 (Brain Tumor Segmentation Challenge 2021)** dataset.

### MRI Modalities
- FLAIR
- T1
- T1CE
- T2

### Official Dataset
https://www.synapse.org/Synapse:syn25829067

> **Note:** The BraTS2021 dataset is not included in this repository due to licensing and storage limitations. Please download it from the official source above.
---

# Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming | Python |
| Deep Learning | PyTorch |
| GUI | PyQt6 |
| Medical Imaging | Nibabel |
| Visualization | Matplotlib, PyVista, VTK |
| Dataset | BraTS2021 |
| Version Control | Git & GitHub |

---

# Project Structure

```text
brain_tumor_segmentation
│
├── checkpoints/
├── docs/
├── inference_app/
│   └── main_gui.py        # Application entry point — run this file
├── screenshots/
├── src/
├── README.md
├── COMPLETEOVERVIEW.md
└── requirements.txt
```

> **Note:** `inference_app/main_gui.py` is the application entry point. If a separate `main.py` exists at the repository root, verify it is still needed — otherwise remove it to avoid confusion about which file to run.

---
#  Installation

## 1. Clone the repository

```bash
git clone https://github.com/pradeepan-pixel/brain-tumor-segmentation-studio.git
cd brain-tumor-segmentation-studio
```

---

## 2. Create a Python Virtual Environment

```bash
python3 -m venv venv
```

---

## 3. Activate the Virtual Environment

### Linux / Ubuntu

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

---

## 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

## 5. Install the Project Dependencies

```bash
pip install -r requirements.txt
```

---

## 6. Verify Installation (Optional)

```bash
python -c "import torch; print(torch.__version__)"
```

If no errors appear, the environment is ready.

#  Running the Application

## Method 1 (Recommended)

Launch the application using the startup script:

```bash
cd inference_app
./start_app.sh
```

---

## Method 2 (Manual)

Activate the virtual environment:

```bash
source venv/bin/activate
```

Then run:

```bash
python inference_app/main_gui.py
```

---
# Running the Application

## Standard Mode (Recommended)

Run the application using the default configuration:

```bash
source venv/bin/activate
python inference_app/main_gui.py
```

This mode provides the complete application with a stable 3D visualization backend.

---

## Native VTK 3D Rendering

To enable the native VTK-based interactive 3D renderer, run:

```bash
source venv/bin/activate
QT_QPA_PLATFORM=xcb BTS_3D_BACKEND=vtk python inference_app/main_gui.py
```

If your system experiences OpenGL rendering issues, use software rendering:

```bash
source venv/bin/activate
QT_QPA_PLATFORM=xcb LIBGL_ALWAYS_SOFTWARE=1 BTS_3D_BACKEND=vtk python inference_app/main_gui.py
```

---

## One-Click Launcher

The project also includes a launcher script:

```bash
cd inference_app
./start_app.sh
```

This automatically:

- Activates the virtual environment
- Configures the required environment variables
- Launches the application with the VTK 3D backend enabled

---

## Application Workflow

1. Load a BraTS2021 patient folder.
2. Load the trained model (`checkpoints/best.pth`).
3. Click **Run Prediction**.
4. Review the segmentation in the 2D viewer.
5. Generate the interactive 3D visualization.
6. Export the prediction report as a PDF.

## Application Workflow

1. Load a BraTS2021 patient folder.
2. Load the trained model (`checkpoints/best.pth`).
3. Click **Run Prediction**.
4. Review the segmentation results in the 2D viewer.
5. Generate the 3D visualization.
6. Export the prediction report as a PDF.

#  Usage

1. Launch the application.
2. Load a BraTS2021 patient folder.
3. Load the trained model (`best.pth`).
4. Run prediction.
5. View segmentation in 2D.
6. Generate a 3D visualization.
7. Export the report.

---

#  Future Improvements

- Multi-class tumor segmentation
- MONAI integration
- nnU-Net support
- SwinUNETR implementation
- Docker deployment
- Web application version
- Real-time inference optimization

---

#  Acknowledgements

- BraTS2021 Challenge
- PyTorch
- PyQt6
- Nibabel
- PyVista
- VTK

---

# Author

**Pradeep Kamalanathan**

Computer Science Engineering Student

GitHub:

https://github.com/pradeepan-pixel

---

<p align="center">

⭐ If you found this project interesting, consider giving it a star!

</p>
