# Spectral Detector API

A deep learning system for detecting **AI-generated vs. real videos**, built around a comparative study of spatial (RGB), frequency (FFT), and hybrid (RGB+FFT fusion) feature learning using **ResNet18**.

🔗 **Live demo:** [spectral-detector-site.vercel.app](https://spectral-detector-site.vercel.app/)

This repo hosts the FastAPI backend that serves the trained models. It is the practical implementation of the mini-project *"A Comparative Study of Spatial, Frequency, and Hybrid Feature Learning for AI Generated Video Detection"* (Dept. of CSE, University College of Engineering, Osmania University, 2025–26).

---

## Why FFT?

Real, camera-captured frames have a natural, smoothly decaying frequency spectrum. AI-generated frames — from GANs, diffusion models, and other generative architectures — tend to leave behind hidden **spectral fingerprints**: checkerboard artifacts from transposed convolutions, upsampling grids, or unnatural energy concentrations. These patterns are often invisible in the RGB domain but show up clearly once a frame is passed through a 2D Fast Fourier Transform.

---

## Approaches Compared

The project builds and evaluates several detection strategies, all on a **ResNet18** backbone (ImageNet-pretrained, backbone frozen except `layer4` and `fc`):

1. **Plain RGB** — raw spatial frames only. Learns visual irregularities (unnatural smoothness, inconsistent color statistics).
2. **Plain FFT** — each frame converted to a 3-channel frequency representation (grayscale FFT magnitude, green-channel FFT magnitude, grayscale FFT phase). No raw pixel values retained.
3. **RGB + FFT Blend (α = 0.5)** — a fixed 50/50 pixel-level blend of the RGB frame and its normalized FFT magnitude, fed into a single ResNet18.
4. **RGB + FFT Fusion (dual-branch)** — the strongest model. Two parallel ResNet18 backbones (feature extractors, FC layers removed) independently process the RGB frame and its FFT representation. Their 512-d feature vectors are concatenated into a 1024-d vector and passed through an MLP classifier head, letting the network *learn* how to weigh spatial vs. spectral cues rather than fixing the mix in advance.
5. **Cross-domain sanity checks** — RGB-trained weights evaluated on FFT input and vice versa, confirming that spatial and spectral filters do **not** transfer (each domain requires its own learned representation).

Per-video prediction is decided by **majority vote** across sampled frames (25 frames/video — found to be the best tradeoff between coverage and redundancy after testing 10/20/30/40).

---

## Results

**Dataset:** 200 videos (100 real, 100 AI-generated) from diverse sources, including a subset from state-of-the-art generators.

### Frame-level

| Model | Accuracy | Macro Precision | Macro Recall |
|---|---|---|---|
| Plain RGB | 83% | 84% | 83% |
| RGB+FFT Blend (α=0.5) | 88% | 88% | 88% |
| RGB+FFT Fusion | **88.79%** | **89.28%** | **88.78%** |

### Video-level (majority vote)

| Model | Accuracy | Macro Precision | Macro Recall |
|---|---|---|---|
| Plain RGB | 87% | 87% | 86.5% |
| RGB+FFT Blend (α=0.5) | 90% | 90.18% | 90% |
| RGB+FFT Fusion | 90% | 90.18% | 90% |

**Key takeaway:** frequency-domain information consistently improves detection over RGB alone, and the dual-branch fusion model — which learns to adaptively combine spatial and spectral features rather than blending them at a fixed ratio — gives the most robust results.


  ## Tech Stack

- **Backend:** FastAPI, Uvicorn
- **Deep Learning:** PyTorch, Torchvision (ResNet18, ImageNet-pretrained)
- **Video/Image Processing:** OpenCV (`opencv-python-headless`), Pillow, NumPy (FFT)
- **Deployment:** Render (API) + Vercel (frontend demo)

## Getting Started

```bash
git clone https://github.com/Karthik-yadav-22/spectral-detector-api.git
cd spectral-detector-api
pip install -r requirements.txt
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`. Interactive docs at `http://127.0.0.1:8000/docs`.

## Try It Out

The full working demo — upload a video and get a Real/AI-generated verdict from the models above — is live at:

 **https://spectral-detector-site.vercel.app/**

---

## Limitations & Future Work

- Trained on a relatively small dataset (200 videos) — limits generalization, especially against the newest, most artifact-free generators.
- Frame-level classification (ResNet18) doesn't model **temporal** inconsistencies (motion irregularities, blinking, frame-to-frame drift). Planned improvements include LSTM / 3D-CNN / transformer-based temporal modeling.
- Training was capped at 10 epochs (early stopping, patience=3) due to compute constraints — some overfitting was observed despite a frozen backbone and augmentation.
- Future directions: larger/more diverse datasets, adaptive fusion strategies beyond concatenation+MLP, stronger backbones, and real-time/deployment-oriented optimization.

## Team

Project by **Gonti Karthik Yadav**, **Komari Pujyank**, and **Mamidala Sriharshith** — Dept. of CSE, University College of Engineering, Osmania University, under the supervision of **Prof. Dr. V. B. Narsimha**.

Reference: *Beyond Deepfake Images: Detecting AI Generated Videos*
---

## Repository Structure
