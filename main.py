import os
import tempfile

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms

# Config 
IMG_SIZE = 224
NUM_CLASSES = 2
CLASS_NAMES = ["ai_videos", "real_videos"]

FFT_LOG_SCALE = True
RGB_ALPHA = 0.5  # 0 = pure RGB, 1 = pure FFT (rgb+fft blend mode)

NUM_FRAMES_SAMPLED = 16 

BACKEND_DIR = os.path.join(os.path.dirname(__file__), "backend")
CKPT_RGB = os.path.join(BACKEND_DIR, "ckpt_fft_rgb.pth")
CKPT_PUJYANK = os.path.join(BACKEND_DIR, "resnet18_rgb_best.pth")
CKPT_HARSHITH = os.path.join(BACKEND_DIR, "best_hybrid_model_v2.pth")

CLASS_NAMES_HARSHITH = ["real_videos", "ai_videos"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Deepfake Video Detection API")

_allowed_origin = os.environ.get("ALLOWED_ORIGIN", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[_allowed_origin] if _allowed_origin != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.on_event("startup")
def on_startup():
    load_models()


# Model definitions 
_models = {}


class FFTResNet18(nn.Module):

    def __init__(self, num_classes=2, pretrained=False, freeze_backbone=False):
        super().__init__()
        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_f, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def build_resnet18() -> nn.Module:
    # pretrained=False at inference time — real weights come from the checkpoint
    return FFTResNet18(num_classes=NUM_CLASSES, pretrained=False)


def build_pujyank_resnet18() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


class HybridResNet(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()
        self.rgb_branch = models.resnet18(weights=None)
        num_ftrs_rgb = self.rgb_branch.fc.in_features
        self.rgb_branch.fc = nn.Identity()

        self.fft_branch = models.resnet18(weights=None)
        num_ftrs_fft = self.fft_branch.fc.in_features
        self.fft_branch.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs_rgb + num_ftrs_fft, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, rgb, fft):
        feat_rgb = self.rgb_branch(rgb)
        feat_fft = self.fft_branch(fft)
        return self.classifier(torch.cat((feat_rgb, feat_fft), dim=1))


def build_harshith_hybrid() -> nn.Module:
    return HybridResNet(num_classes=NUM_CLASSES)


def _load_checkpoint(model: nn.Module, ckpt_path: str) -> nn.Module:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. "
            f"Copy your trained .pth file into the backend/ folder with this name."
        )
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    # Handle a bare state_dict, or a dict wrapping it under a known key
    # (your checkpoints store it under "model_state", alongside "epoch"/"val_acc")
    if isinstance(checkpoint, dict):
        for key in ("model_state", "model_state_dict", "state_dict"):
            if key in checkpoint:
                state_dict = checkpoint[key]
                break
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def load_models():
    _models["rgb"] = _load_checkpoint(build_resnet18(), CKPT_RGB)
    _models["pujyank_rgb"] = _load_checkpoint(build_pujyank_resnet18(), CKPT_PUJYANK)
    _models["harshith_hybrid"] = _load_checkpoint(build_harshith_hybrid(), CKPT_HARSHITH)
    print("All 3 models loaded successfully.")


# FFT preprocessing
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]
_normalize = transforms.Normalize(mean=_MEAN, std=_STD)


def _prep_frame_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(pil_img)


def rgb_fft_blend(img_rgb_np: np.ndarray, img_size: int = IMG_SIZE, alpha: float = RGB_ALPHA, log_scale: bool = FFT_LOG_SCALE) -> np.ndarray:
    img = img_rgb_np.astype(np.float32) / 255.0
    img = cv2.resize(img, (img_size, img_size))
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    fft = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(fft)) if log_scale else np.abs(fft)
    mag = (mag - mag.min()) / (mag.max() + 1e-8)
    mag = cv2.resize(mag, (img_size, img_size))
    blended = img.copy()
    for c in range(3):
        blended[:, :, c] = (1 - alpha) * img[:, :, c] + alpha * mag
    return np.clip(blended, 0, 1).transpose(2, 0, 1).astype(np.float32)


def rgb_fft_blend_transform(frame_bgr: np.ndarray) -> torch.Tensor:
    img_rgb = _prep_frame_rgb(frame_bgr)
    out = rgb_fft_blend(img_rgb, IMG_SIZE, alpha=RGB_ALPHA, log_scale=FFT_LOG_SCALE)
    return _normalize(torch.from_numpy(out))


def pujyank_rgb_transform(frame_bgr: np.ndarray) -> torch.Tensor:

    img_rgb = _prep_frame_rgb(frame_bgr)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return _normalize(torch.from_numpy(arr))


TRANSFORM_FOR_MODE = {
    "rgb": rgb_fft_blend_transform,
    "pujyank_rgb": pujyank_rgb_transform,
}

def harshith_fft_image_from_frame(frame_bgr: np.ndarray) -> np.ndarray:

    img_rgb = _prep_frame_rgb(frame_bgr)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = 20 * np.log(np.abs(f_shift) + 1e-8)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return np.stack([mag, mag, mag], axis=-1).astype(np.uint8)


def harshith_rgb_transform(frame_bgr: np.ndarray) -> torch.Tensor:
    img_rgb = _prep_frame_rgb(frame_bgr)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return _normalize(torch.from_numpy(arr))


def harshith_fft_transform(frame_bgr: np.ndarray) -> torch.Tensor:
    fft_rgb = harshith_fft_image_from_frame(frame_bgr)
    arr = fft_rgb.astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return _normalize(torch.from_numpy(arr))


# ----------------------------------------------------------------------
# Video frame sampling + inference
# ----------------------------------------------------------------------
def sample_frames(video_path: str, num_frames: int = NUM_FRAMES_SAMPLED):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise HTTPException(status_code=400, detail="Could not read frames from uploaded video")

    indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames)).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()

    if not frames:
        raise HTTPException(status_code=400, detail="No readable frames found in uploaded video")
    return frames


@torch.no_grad()
def run_model_on_frames(mode: str, frames) -> dict:
    model = _models[mode]
    transform_fn = TRANSFORM_FOR_MODE[mode]

    batch = torch.stack([transform_fn(f) for f in frames]).to(DEVICE)
    logits = model(batch)
    probs = torch.softmax(logits, dim=1)
    avg_probs = probs.mean(dim=0)  # average across sampled frames

    pred_idx = int(torch.argmax(avg_probs).item())
    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(float(avg_probs[pred_idx]), 4),
        "probabilities": {
            CLASS_NAMES[i]: round(float(avg_probs[i]), 4) for i in range(NUM_CLASSES)
        },
    }


@torch.no_grad()
def run_harshith_on_frames(frames) -> dict:

    model = _models["harshith_hybrid"]

    rgb_batch = torch.stack([harshith_rgb_transform(f) for f in frames]).to(DEVICE)
    fft_batch = torch.stack([harshith_fft_transform(f) for f in frames]).to(DEVICE)

    logits = model(rgb_batch, fft_batch)
    probs = torch.softmax(logits, dim=1)
    avg_probs = probs.mean(dim=0)

    pred_idx = int(torch.argmax(avg_probs).item())
    return {
        "prediction": CLASS_NAMES_HARSHITH[pred_idx],
        "confidence": round(float(avg_probs[pred_idx]), 4),
        "probabilities": {
            CLASS_NAMES_HARSHITH[i]: round(float(avg_probs[i]), 4) for i in range(NUM_CLASSES)
        },
    }


# ----------------------------------------------------------------------
# Video upload endpoint (no auth required)
# ----------------------------------------------------------------------
@app.post("/video/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(status_code=400, detail="Unsupported video format")

    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        frames = sample_frames(tmp_path)

        results = {
            "rgb_fft_blend": run_model_on_frames("rgb", frames),
            "pujyank_rgb": run_model_on_frames("pujyank_rgb", frames),
            "harshith_hybrid": run_harshith_on_frames(frames),
        }

        votes = [r["prediction"] for r in results.values()]
        overall = max(set(votes), key=votes.count)

        return {
            "filename": file.filename,
            "frames_sampled": len(frames),
            "model_results": results,
            "overall_verdict": overall,
        }
    finally:
        os.remove(tmp_path)


@app.get("/")
def root():
    return {"status": "ok", "message": "Deepfake Video Detection API is running (no auth)"}
