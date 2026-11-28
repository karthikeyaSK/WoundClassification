import os
import time

import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
MODEL_LABELS = {
    "mobilenetv3_large": "MobileNetV3 Large",
    "mobilevit_s": "MobileViT Small",
    "tinyvit_5m": "TinyViT 5M",
    "efficientformer_l1": "EfficientFormer L1",
    "swin_tiny": "Swin Transformer Tiny",
    "edgenext_small": "EdgeNeXt Small",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt Tiny",
    "shufflenetv2_x1_0": "ShuffleNet V2 1.0x",
}

st.set_page_config(page_title="WoundVision", page_icon="🩺", layout="wide")
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp {
  background: radial-gradient(circle at 12% 0%, #17324c 0, transparent 32%),
              radial-gradient(circle at 90% 12%, #123b42 0, transparent 28%),
              #0b1220;
  color: #e8eef7;
}
html, body, [class*="css"], .stMarkdown, .stText, p, label, small, li {
  color: #e5edf7 !important;
}
.block-container { max-width: 1320px; padding: 2rem 2.2rem 2.5rem; }
header[data-testid="stHeader"] { background: rgba(11,18,32,.88); }
.hero {
  padding: 2rem 2.2rem; border-radius: 22px;
  background: linear-gradient(115deg, #142b45 0%, #11636b 100%);
  border: 1px solid rgba(148,210,220,.22);
  box-shadow: 0 18px 50px rgba(0,0,0,.24);
  margin-bottom: 1.4rem;
}
.hero h1 { color: #fff !important; margin: 0; font-size: 2.55rem; font-weight: 800; letter-spacing: -.04em; }
.hero p { color: #d5e9ed !important; margin: .45rem 0 0; font-size: 1rem; }
h1,h2,h3,h4 { color: #f4f8ff !important; letter-spacing: -.02em; }
div[data-testid="stMetric"] {
  background: linear-gradient(145deg, #17263a, #111d2e);
  border: 1px solid #2a4058; padding: 1.1rem 1.25rem;
  border-radius: 16px; box-shadow: 0 8px 24px rgba(0,0,0,.16);
}
div[data-testid="stMetric"] label { color: #9fb4ca !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f4f8ff !important; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] { color: #6ee7c2 !important; }
div[data-testid="stRadio"] > label, div[data-testid="stSelectbox"] label,
div[data-testid="stMultiSelect"] label, div[data-testid="stFileUploader"] label {
  color: #cbd8e7 !important; font-weight: 650;
}
div[role="radiogroup"] { gap: .5rem; }
div[role="radiogroup"] label {
  background: #142338; border: 1px solid #2b415a;
  border-radius: 999px; padding: .45rem .9rem;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
  background: #111e30 !important; border: 1px solid #344a63 !important;
  border-radius: 10px !important; color: #f2f6fc !important;
}
div[data-baseweb="select"] *, input, textarea { color: #f2f6fc !important; }
div[data-testid="stFileUploader"] section {
  background: #111e30; border: 1px dashed #45617e; border-radius: 16px;
}
div[data-testid="stFileUploader"] section * { color: #dce8f5 !important; }
.stButton > button, .stDownloadButton > button {
  border-radius: 11px; border: 1px solid #20a89b;
  background: linear-gradient(105deg, #0d9488, #0f766e);
  color: white !important; font-weight: 750; min-height: 2.8rem;
  box-shadow: 0 8px 20px rgba(13,148,136,.2);
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #5eead4; color: white !important;
  background: linear-gradient(105deg, #0f766e, #115e59);
}
div[data-testid="stAlert"] { border-radius: 13px; }
div[data-testid="stImage"] img { border-radius: 16px; border: 1px solid #344a63; }
div[data-testid="stDataFrame"] { border: 1px solid #2b4058; border-radius: 12px; overflow: hidden; }
hr { border-color: #26394f !important; }
.small-muted { color: #91a5bb !important; font-size: .88rem; }
[data-testid="stCaptionContainer"] { color: #9eb1c6 !important; }
footer { visibility: hidden; }
</style>
<div class="hero"><h1>WoundVision</h1><p>Wound image classification · model comparison · local and AWS inference</p></div>
""", unsafe_allow_html=True)

def api_get(path, timeout=8):
    return requests.get(f"{API_URL}{path}", timeout=timeout)

def api_post(path, **kwargs):
    return requests.post(f"{API_URL}{path}", timeout=240, **kwargs)

def get_models():
    response = api_get("/models")
    response.raise_for_status()
    return response.json()

def select_model(model_key):
    response = api_post("/select-model", json={"model_name": model_key})
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(detail)
    return response.json()

def predict_aws(image_bytes, filename):
    started = time.perf_counter()
    response = api_post(
        "/aws/predict",
        files={"file": (filename, image_bytes, "application/octet-stream")},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(detail)
    return response.json(), elapsed_ms


def predict(model_key, image_bytes, filename):
    select_model(model_key)
    started = time.perf_counter()
    response = api_post("/predict", files={"file": (filename, image_bytes, "application/octet-stream")})
    elapsed_ms = (time.perf_counter() - started) * 1000
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(detail)
    return response.json(), elapsed_ms

try:
    health_response = api_get("/health")
    health_data = health_response.json()
    backend_reachable = True
    backend_online = health_response.status_code == 200 and health_data.get("ready", False)
except requests.RequestException:
    backend_reachable = False
    backend_online = False
    health_data = {}

if not backend_reachable:
    st.error("Cannot connect to the backend. Start the services and refresh this page.")
    st.code("docker compose up --build", language="bash")
    st.stop()

if not backend_online:
    st.warning("The API is running, but no model is currently loaded. Select any model with an available checkpoint below.")
    if health_data.get("error"):
        st.caption(health_data["error"])

try:
    model_data = get_models()
except requests.RequestException as exc:
    st.error(f"Could not retrieve model list: {exc}")
    st.stop()

available = [m for m in model_data["models"] if m["checkpoint_available"]]
active = model_data.get("active_model")
left, mid, right = st.columns(3)
left.metric("Supported architectures", len(model_data["models"]))
mid.metric("Checkpoints detected", len(available))
right.metric("Active model", MODEL_LABELS.get(active, active or "None"))

st.divider()
page = st.radio("Workspace", ["Classify image", "Compare models", "System status"], horizontal=True)

if page == "Classify image":
    st.subheader("Upload an image")
    st.caption("Choose a model with an available trained checkpoint, upload a wound image, and run inference.")

    inference_target = st.radio(
        "Inference target",
        ["Local Docker", "AWS Lambda"],
        horizontal=True,
        help="AWS Lambda currently runs MobileNetV3 Large. Local inference supports all available checkpoints.",
        key="inference_target",
    )
    if inference_target == "AWS Lambda":
        try:
            aws_status = api_get("/aws/status").json()
            if not aws_status.get("configured"):
                st.warning("AWS inference is not configured on the backend yet. Configure the Lambda function name and backend AWS credentials.")
            elif not aws_status.get("credentials_available"):
                st.warning("AWS Lambda is configured, but the backend cannot find AWS credentials.")
            else:
                st.success(f"AWS Lambda configured · {aws_status.get('region')} · {aws_status.get('function_name')}")
        except requests.RequestException as exc:
            st.warning(f"Could not check AWS status: {exc}")
    if not available:
        st.warning("No model checkpoints were detected. Add trained .pth files to the local checkpoints/ folder and restart the backend.")
    else:
        options = [m["key"] for m in available]
        default_index = options.index(active) if active in options else 0
        if inference_target == "AWS Lambda":
            chosen = "mobilenetv3_large"
            st.info("AWS target uses the deployed MobileNetV3 Large model.")
        else:
            chosen = st.selectbox("Model architecture", options, index=default_index, format_func=lambda x: MODEL_LABELS[x])
        upload = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
        if upload:
            image_bytes = upload.getvalue()
            col_img, col_result = st.columns([1, 1.2], gap="large")
            with col_img:
                st.image(Image.open(upload), caption=upload.name, use_container_width=True)
            with col_result:
                if st.button("Classify image", type="primary", use_container_width=True):
                    with st.spinner(f"Loading {MODEL_LABELS[chosen]} and running prediction..."):
                        try:
                            if inference_target == "AWS Lambda":
                                result, latency = predict_aws(image_bytes, upload.name)
                            else:
                                result, latency = predict(chosen, image_bytes, upload.name)
                            st.success("Prediction completed")
                            st.markdown(f"### {result['predicted_class']}")
                            st.metric("Model confidence", f"{result['confidence'] * 100:.2f}%")
                            st.metric("Inference request time", f"{latency:.1f} ms")
                            st.caption(f"Model: {MODEL_LABELS[result['model']]}")
                            probabilities = pd.DataFrame({
                                "Class": list(result["probabilities"].keys()),
                                "Probability": [v * 100 for v in result["probabilities"].values()],
                            }).set_index("Class")
                            st.markdown("**Class probabilities**")
                            st.bar_chart(probabilities)
                        except (requests.RequestException, RuntimeError) as exc:
                            st.error(str(exc))

elif page == "Compare models":
    st.subheader("Sequential model comparison")
    st.caption("Each model is loaded in turn and evaluated on the same uploaded image. This reports inference latency and predictions, not model accuracy.")
    if not available:
        st.warning("No trained checkpoints are available.")
    else:
        upload = st.file_uploader("Upload one test image", type=["jpg", "jpeg", "png"], key="benchmark_upload")
        selected = st.multiselect(
            "Models to compare",
            [m["key"] for m in available],
            default=[m["key"] for m in available],
            format_func=lambda x: MODEL_LABELS[x],
        )
        if upload and st.button("Run comparison", type="primary", disabled=not selected):
            image_bytes = upload.getvalue()
            rows = []
            progress = st.progress(0)
            status = st.empty()
            for index, key in enumerate(selected):
                status.write(f"Loading and testing {MODEL_LABELS[key]}...")
                try:
                    result, latency = predict(key, image_bytes, upload.name)
                    rows.append({
                        "Model": MODEL_LABELS[key],
                        "Predicted class": result["predicted_class"],
                        "Confidence (%)": round(result["confidence"] * 100, 2),
                        "Inference time (ms)": round(latency, 1),
                        "Status": "Success",
                    })
                except (requests.RequestException, RuntimeError) as exc:
                    rows.append({
                        "Model": MODEL_LABELS[key],
                        "Predicted class": "-",
                        "Confidence (%)": None,
                        "Inference time (ms)": None,
                        "Status": str(exc),
                    })
                progress.progress((index + 1) / len(selected))
            status.empty()
            frame = pd.DataFrame(rows)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            successful = frame.dropna(subset=["Inference time (ms)"])
            if not successful.empty:
                st.markdown("**Inference latency comparison**")
                st.bar_chart(successful.set_index("Model")[["Inference time (ms)"]])
            st.download_button(
                "Download results as CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="woundvision_benchmark.csv",
                mime="text/csv",
            )

else:
    st.subheader("System status")
    try:
        health = api_get("/health").json()
        st.json(health)
        st.markdown("**Checkpoint availability**")
        st.dataframe(pd.DataFrame([
            {"Model": MODEL_LABELS[m["key"]], "Checkpoint": "Available" if m["checkpoint_available"] else "Missing", "Active": m["active"]}
            for m in model_data["models"]
        ]), use_container_width=True, hide_index=True)
        st.markdown(f"API documentation: {API_URL}/docs")
    except requests.RequestException as exc:
        st.error(f"Backend connection failed: {exc}")

st.divider()
st.markdown('<p class="small-muted">Academic research prototype only. Not clinically validated and not intended for medical diagnosis.</p>', unsafe_allow_html=True)
