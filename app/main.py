import io
import os
from typing import Dict

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms
import timm

MODEL_NAME = os.getenv("MODEL_NAME", "mobilenetv3_large").strip().lower()
WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", f"/app/checkpoints/{MODEL_NAME}.pth")
CLASS_NAMES = ["Nomal", "wound_main", "wound_mask"]

TIMM_MODELS: Dict[str, str] = {
    "mobilevit_s": "mobilevit_s",
    "tinyvit_5m": "tiny_vit_5m_224",
    "efficientformer_l1": "efficientformer_l1",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "edgenext_small": "edgenext_small",
    "mobilenetv3_large": "mobilenetv3_large_100",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
}

device = torch.device("cpu")

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(model_key: str, num_classes: int) -> nn.Module:
    if model_key == "shufflenetv2_x1_0":
        m = models.shufflenet_v2_x1_0(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_key in TIMM_MODELS:
        return timm.create_model(TIMM_MODELS[model_key], pretrained=False, num_classes=num_classes)
    raise ValueError(f"Unsupported MODEL_NAME: {model_key}")


app = FastAPI(title=f"Wound Classifier - {MODEL_NAME}")
model: nn.Module = None


@app.on_event("startup")
def load_weights():
    global model
    if not os.path.exists(WEIGHTS_PATH):
        raise RuntimeError(f"Checkpoint not found at {WEIGHTS_PATH}")
    net = build_model(MODEL_NAME, len(CLASS_NAMES))
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    net.load_state_dict(state_dict)
    net.eval()
    model = net


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "ready": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        raw_bytes = await file.read()
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    pred_idx = int(torch.argmax(logits, dim=1).item())
    return {
        "model": MODEL_NAME,
        "predicted_class": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx], 4),
        "probabilities": {
            cls_name: round(prob, 4) for cls_name, prob in zip(CLASS_NAMES, probs)
        },
    }