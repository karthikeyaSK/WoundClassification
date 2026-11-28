# WoundVision — Wound Image Classification Benchmark

A research prototype for classifying wound images into three dataset labels and comparing lightweight deep-learning architectures through a containerized inference API.

> **Research disclaimer:** This project is for academic experimentation only. It is not a medical device, has not been clinically validated, and must not be used to diagnose or make treatment decisions.

## Current backend

The FastAPI service in `app/main.py` provides:

- `GET /health` — service and model readiness information.
- `POST /predict` — accepts an image upload and returns the predicted class and probabilities.
- `/docs` — interactive API documentation when the service is running.

The current class labels are `Nomal`, `wound_main`, and `wound_mask`. The spelling `Nomal` is retained to match the existing project code/checkpoint labels.

## Model architectures

The project code includes support for these model keys:

1. MobileNetV3 Large (`mobilenetv3_large`)
2. MobileViT Small (`mobilevit_s`)
3. TinyViT 5M (`tinyvit_5m`)
4. EfficientFormer L1 (`efficientformer_l1`)
5. Swin Transformer Tiny (`swin_tiny`)
6. EdgeNeXt Small (`edgenext_small`)
7. EfficientNet-B0 (`efficientnet_b0`)
8. ConvNeXt Tiny (`convnext_tiny`)
9. ShuffleNet V2 1.0x (`shufflenetv2_x1_0`)

A model can run only when its compatible trained checkpoint is available.

## Run locally with Docker

Requirements: Docker Desktop and the project checkpoint directory.

Build the backend image:

```bash
docker build -t woundvision-backend:local .
```

Run it:

```bash
docker run --rm -p 8000:8000 -e MODEL_NAME=mobilenetv3_large woundvision-backend:local
```

Open:

- Health endpoint: http://localhost:8000/health
- API documentation: http://localhost:8000/docs

The Dockerfile copies the local `checkpoints/` directory into the image. Ensure that directory exists and contains the checkpoint for the selected model before building.

## API example

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@sample.jpg"
```

The response includes the selected model, predicted class, confidence, and per-class probabilities.

## Benchmarking notes

- Measure inference latency separately from model loading and container startup.
- Record the model name, input image, prediction, confidence, and latency for reproducibility.
- A single-image timing test is not an accuracy evaluation. Accuracy, precision, recall, and F1-score require a labelled held-out test set and a consistent evaluation protocol.
- Keep benchmark runs sequential when switching a single service between model checkpoints.

## Repository hygiene

Trained weights and datasets should remain local and should not be committed to Git. The repository's `.gitignore` excludes common checkpoint and dataset paths.

## Planned workflow

The intended end-to-end workflow is:

```text
Browser
  |
Streamlit frontend (planned)
  |
FastAPI inference backend
  |
Selected PyTorch model + local checkpoint
  |
Prediction, class probabilities, latency
```

Local Docker Compose and Minikube deployment can be added to demonstrate service integration, health probes, resource limits, and recovery without incurring cloud infrastructure costs.
