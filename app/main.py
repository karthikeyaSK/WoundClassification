import io
import os
import threading
from pathlib import Path
from typing import Dict, Optional

import timm
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

CLASS_NAMES = ["Nomal", "wound_main", "wound_mask"]
CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", "/app/checkpoints"))
DEFAULT_MODEL = os.getenv("MODEL_NAME", "mobilenetv3_large").strip().lower()
DEVICE = torch.device("cpu")

TIMM_MODELS: Dict[str, str] = {
    "mobilenetv3_large": "mobilenetv3_large_100",
    "mobilevit_s": "mobilevit_s",
    "tinyvit_5m": "tiny_vit_5m_224",
    "efficientformer_l1": "efficientformer_l1",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "edgenext_small": "edgenext_small",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
}
SUPPORTED_MODELS = [*TIMM_MODELS.keys(), "shufflenetv2_x1_0"]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

from app.aws_routes import router as aws_router

app = FastAPI(title="WoundVision Classifier", version="1.0.0")
app.include_router(aws_router)
model_lock = threading.RLock()
active_model: Optional[nn.Module] = None
active_model_name: Optional[str] = None
load_error: Optional[str] = None


class ModelSelection(BaseModel):
    model_name: str


def build_model(model_key: str) -> nn.Module:
    if model_key == "shufflenetv2_x1_0":
        net = models.shufflenet_v2_x1_0(weights=None)
        net.fc = nn.Linear(net.fc.in_features, len(CLASS_NAMES))
        return net
    if model_key in TIMM_MODELS:
        return timm.create_model(TIMM_MODELS[model_key], pretrained=False, num_classes=len(CLASS_NAMES))
    raise ValueError(f"Unsupported model: {model_key}")


def normalize_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a state dictionary.")
    if checkpoint and all(key.startswith("module.") for key in checkpoint):
        checkpoint = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    return checkpoint


def load_candidate(model_key: str) -> nn.Module:
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_key}'.")
    checkpoint_path = CHECKPOINT_DIR / f"{model_key}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path.name}")
    candidate = build_model(model_key)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    candidate.load_state_dict(normalize_state_dict(checkpoint))
    candidate.to(DEVICE)
    candidate.eval()
    return candidate


def try_load_default():
    global active_model, active_model_name, load_error
    try:
        candidate = load_candidate(DEFAULT_MODEL)
        with model_lock:
            active_model = candidate
            active_model_name = DEFAULT_MODEL
            load_error = None
    except Exception as exc:
        load_error = str(exc)


@app.on_event("startup")
def startup():
    try_load_default()


@app.get("/")
def root():
    return {"service": "WoundVision API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    ready = active_model is not None
    payload = {
        "status": "ok" if ready else "not_ready",
        "ready": ready,
        "active_model": active_model_name,
        "error": load_error,
    }
    return payload if ready else JSONResponse(status_code=503, content=payload)


@app.get("/models")
def list_models():
    available = []
    for key in SUPPORTED_MODELS:
        available.append({
            "key": key,
            "checkpoint_available": (CHECKPOINT_DIR / f"{key}.pth").is_file(),
            "active": key == active_model_name,
        })
    return {"models": available, "active_model": active_model_name, "classes": CLASS_NAMES}


@app.post("/select-model")
def select_model(selection: ModelSelection):
    global active_model, active_model_name, load_error
    model_key = selection.model_name.strip().lower()
    try:
        candidate = load_candidate(model_key)
        with model_lock:
            active_model = candidate
            active_model_name = model_key
            load_error = None
        return {"success": True, "active_model": model_key, "message": "Model loaded successfully."}
    except FileNotFoundError as exc:
        load_error = str(exc)
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        load_error = str(exc)
        raise HTTPException(status_code=500, detail=f"Could not load model: {exc}")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Please upload a valid JPG or PNG image.")

    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with model_lock:
        if active_model is None:
            raise HTTPException(status_code=503, detail=load_error or "No model is loaded.")
        selected_model = active_model
        selected_name = active_model_name
        with torch.inference_mode():
            logits = selected_model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).tolist()

    predicted_index = int(torch.argmax(logits, dim=1).item())
    return {
        "model": selected_name,
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(probabilities[predicted_index], 4),
        "probabilities": {
            name: round(float(prob), 4)
            for name, prob in zip(CLASS_NAMES, probabilities)
        },
    }
