# WoundVision — Wound Image Classification

WoundVision is an academic research prototype with a FastAPI inference backend and a Streamlit interface. Upload an image, choose a model with a trained checkpoint, view the predicted class and confidence, and compare inference latency across models.

> **Important:** This is an academic prototype, not a medical device. It has not been clinically validated and must not be used for diagnosis or treatment decisions.

## Features

- Upload JPG/JPEG/PNG images through a browser interface.
- Select one of nine supported model architectures.
- Display predicted class, confidence, and probabilities for all three classes.
- Compare several models sequentially using the same image.
- Export benchmark results to CSV.
- Run locally with Docker Compose or deploy locally to Minikube.
- Switch between local inference and AWS Lambda inference from the Streamlit interface.

## Supported classes

The API returns the dataset labels `Nomal`, `wound_main`, and `wound_mask`. The spelling `Nomal` is intentionally retained for compatibility with the existing training labels/checkpoints.

## Supported architectures

| Model key | Architecture |
|---|---|
| `mobilenetv3_large` | MobileNetV3 Large |
| `mobilevit_s` | MobileViT Small |
| `tinyvit_5m` | TinyViT 5M |
| `efficientformer_l1` | EfficientFormer L1 |
| `swin_tiny` | Swin Transformer Tiny |
| `edgenext_small` | EdgeNeXt Small |
| `efficientnet_b0` | EfficientNet-B0 |
| `convnext_tiny` | ConvNeXt Tiny |
| `shufflenetv2_x1_0` | ShuffleNet V2 1.0x |

Each model requires a compatible trained checkpoint named exactly `<model_key>.pth` inside the local `checkpoints/` directory. For example, MobileNetV3 Large requires `checkpoints/mobilenetv3_large.pth`.

**The checkpoint files and dataset are not stored in GitHub.** Put your own trained checkpoints in the local `checkpoints/` folder. The Docker build copies that folder into the backend image, so the folder must exist before building.

## Run the full application with Docker Compose

Requirements: Docker Desktop with Docker Compose, Python is not required on the host.

From the repository root, make sure `checkpoints/` exists and contains at least one compatible checkpoint. Then run:

```bash
docker compose up --build
```

Open the app:

- **Frontend:** http://localhost:8501
- **Backend health:** http://localhost:8000/health
- **Interactive API docs:** http://localhost:8000/docs

Stop the application with:

```bash
docker compose down
```

If the frontend says the backend is not ready, check that a correctly named checkpoint is present and inspect backend logs:

```bash
docker compose logs backend
```

## Run the backend without Compose

```bash
docker build -t woundvision-backend:local .
docker run --rm -p 8000:8000 -e MODEL_NAME=mobilenetv3_large woundvision-backend:local
```

## API endpoints

- `GET /` — basic service information.
- `GET /health` — readiness, active model, and load error. Returns HTTP 503 when no model is loaded.
- `GET /models` — supported models and whether each checkpoint file exists.
- `POST /select-model` — load and activate a model. JSON body: `{"model_name":"mobilenetv3_large"}`.
- `POST /predict` — multipart image upload under the field name `file`.

The API loads one model at a time. Model selection loads the requested checkpoint into memory before replacing the active model. The Kubernetes backend is intentionally configured with one replica so model selection and inference use one shared active model.

## Local Kubernetes with Minikube

Build both images inside Minikube's Docker environment so Kubernetes can use the local images without a registry. In Windows CMD, run:

```cmd
minikube start
minikube -p minikube docker-env --shell cmd
```

Copy and execute the `SET ...` environment commands printed by the second command in the same CMD window. Then, from the repository root:

```cmd
docker build -t woundvision-backend:local .
docker build -t woundvision-frontend:local ./frontend
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/backend.yaml
kubectl apply -f k8s/frontend.yaml
kubectl get pods -n woundvision
minikube service woundvision-frontend -n woundvision
```

The checkpoint files are baked into the backend image during `docker build`; ensure they exist locally before building. The backend uses one replica because model selection changes the active model in that process. The frontend can be scaled independently if desired.

To remove the Kubernetes demo:

```cmd
kubectl delete namespace woundvision
```

## Benchmark interpretation

The comparison page runs the selected models one after another against the same uploaded image. It reports prediction, confidence, and the elapsed time for the prediction HTTP request. The model checkpoint is loaded before that timer starts, so model-loading time is not included.

This is an inference-latency comparison, **not an accuracy benchmark**. To measure accuracy, precision, recall, F1-score, or a confusion matrix, evaluate all models on the same labelled held-out test set using a defined evaluation script.

## Troubleshooting

- **No checkpoints detected:** place one or more compatible `.pth` files in `checkpoints/`, then rebuild/restart the backend.
- **Checkpoint load error:** verify that the checkpoint architecture, number of output classes, and state-dictionary keys match the model implementation.
- **Frontend cannot connect:** check `docker compose ps` and `docker compose logs backend frontend`.
- **Port already in use:** stop the process using port 8000 or 8501, or change the host-side port mapping in `docker-compose.yml`.

## Repository hygiene

Do not commit model weights, private datasets, virtual environments, or secrets. The repository ignores common checkpoint and dataset paths. Keep AWS resources out of the local demo; Docker Compose and Minikube run locally.

## Optional AWS Lambda inference

The application can route a prediction through AWS Lambda while keeping AWS credentials on the FastAPI backend. The browser and Streamlit frontend never receive AWS credentials.

The AWS option initially targets the deployed MobileNetV3 Large Lambda function. The nine-model local comparison remains local.

### Configure the backend

1. Deploy the Lambda container and create a function named `wound-mobilenet-classifier` in `ap-southeast-2` (or set `AWS_LAMBDA_FUNCTION_NAME` to your function name).
2. Give the identity used by the backend only `lambda:InvokeFunction` permission on that function.
3. On Windows, ensure the AWS CLI profile used by the backend is available under `%USERPROFILE%\\.aws`. Do not copy credentials into the repository or frontend.
4. From PowerShell at the repository root, start the app with the AWS Compose override:

```powershell
$env:AWS_LAMBDA_FUNCTION_NAME = "wound-mobilenet-classifier"
docker compose -f docker-compose.yml -f docker-compose.aws.yml up --build
```

The override mounts the host AWS shared configuration directory read-only into the backend container only. The backend uses boto3's standard credential chain. The base `docker-compose.yml` remains unchanged for local-only use.

In the Streamlit **Classify image** page, choose **AWS Lambda** under **Inference target**. The backend invokes Lambda synchronously and returns the prediction. The displayed request time includes backend-to-Lambda round-trip time, not just model compute time.

To run local-only mode, continue using `docker compose up --build`.

**Security and cost:** Never commit AWS credentials, access keys, session tokens, or local `.aws` files. Restrict the backend identity to invoking the one Lambda function. AWS usage may incur charges; monitor Billing and Free Tier credits. The AWS option is disabled until the Lambda function name and usable backend credentials are configured.

## Architecture

```text
Browser
   |
   v
Streamlit frontend :8501
   |
   v
FastAPI backend :8000
   |
   +--> Model selection + checkpoint
   |
   v
PyTorch CPU inference
   |
   v
Predicted class + confidence + class probabilities
```
