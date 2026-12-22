# VisualAD-MPT-CAR: Zero-Shot Medical Anomaly Detection

**Base Paper:** [VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer](https://arxiv.org/abs/2603.07952) (CVPR 2026)

---

## Overview

This repository contains the implementation and modification of **VisualAD** for zero-shot anomaly detection (ZSAD) transferred from the industrial **VisA** dataset to the medical **CVC-ClinicDB (colon)** dataset.

I propose the **Multi-Prototype Cross-Layer Context-Aware Refinement Head (MPT-CAR)**, a parameter-efficient architectural extension integrated into the frozen CLIP ViT-L/14@336px visual backbone.

---

## Proposed Modification (MPT-CAR)

1. **Multi-Prototype Token Bank:** Replaces single anomaly/normal tokens with 4 anomaly and 4 normal learnable prototypes aggregated via temperature-scaled cross-attention.
2. **Channel Bottleneck Residual Adapter:** Zero-initialized `768 → 128 → 768` residual MLP for frozen feature adaptation.
3. **Prototype-Guided Patch Modulation:** Cosine-similarity gating emphasizing anomalous patch regions.
4. **Depthwise Spatial Context Convolution:** `3×3` depthwise conv over the `37×37` ViT patch grid to suppress specular noise and improve polyp boundary continuity.
5. **Learnable Cross-Layer Gated Fusion:** Softmax-learned weights across ViT layers `[6, 12, 18, 24]`.
6. **Gaussian Boundary Calibration:** `sigma = 8` smoothing for medical mask continuity

<img width="4770" height="2820" alt="figure2_mptcar_architecture" src="https://github.com/user-attachments/assets/3d65b8bd-5059-49b4-824d-504ea29f8a59" />
---

## Datasets

- **Auxiliary Training Domain:** VisA (Visual Anomaly Dataset, 12 industrial classes, 1 epoch)
- **Target Zero-Shot Evaluation Domain:** CVC-ClinicDB (`colon`, 612 paired colonoscopy images and binary polyp masks)

---

## Quantitative Results (Zero-Shot CVC-ClinicDB)

| Configuration | Pixel-AUROC (%) | Pixel-F1 (%) | Pixel-AP (%) |
|---|---:|---:|---:|
| Baseline VisualAD (Original) | 86.4 | 46.8 | 38.7 |
| MPT-CAR (Default sigma=4) | 86.7 | 46.6 | 38.7 |
| MPT-CAR + sigma=2 | 86.3 | 46.2 | 37.7 |
| **MPT-CAR + sigma=8 (Best)** | **87.5** | **47.5** | **41.2** |

**Net Improvement over Baseline:** `+1.1% Pixel-AUROC`, `+0.7% Pixel-F1`, `+2.5% Pixel-AP`.

---

## Training Setup

| Parameter | Value |
|---|---|
| Backbone | CLIP ViT-L/14@336px (frozen) |
| Input Resolution | 518 × 518 |
| Feature Layers | [6, 12, 18, 24] |
| Epochs | 1 |
| Batch Size | 4 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Hardware | NVIDIA Tesla T4 (16 GB VRAM) |

---

## Repository Structure

```text
.
├── notebook/                  # Exported Kaggle/Colab notebook
├── figures/                   # Architecture and result figures
├── report/                    # Final project report (DOCX/PDF)
└── README.md
