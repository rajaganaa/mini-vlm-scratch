# 🔭 Mini VLM — Vision Language Model Built from Scratch

> A lightweight Vision-Language Model (VLM) built entirely from scratch, following the **LLaVA Stage 1 pipeline** — connecting a frozen CLIP vision encoder to a custom Transformer LLM decoder via a learned projection layer.

[![HuggingFace](https://img.shields.io/badge/🤗_Model-RajGana/mini--vlm--scratch-yellow)](https://huggingface.co/RajGana/mini-vlm-scratch)
[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red?logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

---

## 🧠 What Is This?

Most VLM tutorials use pre-built architectures. This project builds one **from the ground up**:

- A **frozen CLIP encoder** extracts visual features from images
- A **linear projection layer** bridges vision (512-dim) → language (384-dim) space
- A **custom 6-layer Transformer decoder** generates captions autoregressively

This mirrors the core idea behind **LLaVA, BLIP, and Flamingo** — connecting vision and language through a projection bottleneck.

---

## 🏗️ Architecture

```
Image → CLIP ViT-B/32 (frozen) → Linear(512→384) → Custom Transformer (6L) → Caption
```

| Component | Details |
|-----------|---------|
| Vision Encoder | CLIP ViT-B/32 — **frozen** during training |
| Projection Layer | `nn.Linear(512 → 384)` — only trainable vision component |
| LLM Decoder | Custom Transformer — 6 layers, 384 dim, 6 heads |
| Dataset | COCO Captions — 20,000 samples |
| GPU | NVIDIA L4 (GCP Workbench) |

---

## 📊 Training Results

| Metric | Value |
|--------|-------|
| Epochs | 3 |
| Final Loss | **1.17** |
| Checkpoints | `vlm_epoch0.pt`, `vlm_epoch1.pt`, `vlm_epoch2.pt` |
| Pipeline | Same as LLaVA Stage 1 |

---

## 🚀 Quick Start

### Install Dependencies
```bash
git clone https://github.com/rajaganaa/mini-vlm-scratch.git
cd mini-vlm-scratch
pip install -r requirements_1.txt
```

### Train from Scratch
```bash
python train_mini_vlm.py
```

### Run Inference
```python
from train_mini_vlm import generate_caption

caption = generate_caption("your_image.jpg")
print(caption)
```

### Load from Hugging Face
```python
import torch
model_state = torch.load("vlm_epoch2.pt")
# See train_mini_vlm.py for MiniVLM class definition
```

---

## 📁 Repository Structure

```
mini-vlm-scratch/
├── train_mini_vlm.py      # Full training + model definition
├── requirements_1.txt     # Python dependencies
├── vlm_epoch0.pt          # Checkpoint after epoch 1
├── vlm_epoch1.pt          # Checkpoint after epoch 2
├── vlm_epoch2.pt          # Final checkpoint (epoch 3)
└── README.md
```

---

## 💡 Key Learnings

- How CLIP visual features can be projected into language model space
- Building a Transformer decoder with causal self-attention + cross-attention from scratch
- Why freezing the vision encoder (Stage 1) stabilises early training
- The projection layer is the critical bridge — small but powerful

---

## 🔗 Related Work

- [LLaVA Paper](https://arxiv.org/abs/2304.08485) — inspiration for the two-stage pipeline
- [CLIP](https://arxiv.org/abs/2103.00020) — vision encoder used here
- [Hugging Face Model](https://huggingface.co/RajGana/mini-vlm-scratch) — weights hosted here

---

## 👨‍💻 Author

**Rajaganapathy M**  
AI/ML Engineer | M.Tech AI | SRM Institute of Science & Technology  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/raja-ganapathy-36b00658)
[![GitHub](https://img.shields.io/badge/GitHub-rajaganaa-black?logo=github)](https://github.com/rajaganaa)
[![HuggingFace](https://img.shields.io/badge/🤗-RajGana-yellow)](https://huggingface.co/RajGana)
