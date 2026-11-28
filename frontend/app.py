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
.stApp {background: linear-gradient(135deg,#f4f8fc 0%,#eef5f7 100%);}
.block-container {padding-top:2rem;max-width:1200px;}
.hero {padding:1.5rem 1.8rem;border-radius:18px;background:linear-gradient(110deg,#102b46,#126b72);color:white;margin-bottom:1.2rem;}
.hero h1 {color:white;margin:0;font-size:2.25rem;}
.hero p {color:#d7edf0;margin:.35rem 0 0 0;}
.metric-card {background:white;border:1px solid #e1eaf0;border-radius:14px;padding:1rem 1.2rem;}
.small-muted {color:#64748b;font-size:.9rem;}
</style>
<div class="hero"><h1>WoundVision</h1><p>Wound image classification · model comparison · local inference</p></div>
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
    if not available:
        st.warning("No model checkpoints were detected. Add trained .pth files to the local checkpoints/ folder and restart the backend.")
    else:
        options = [m["key"] for m in available]
        default_index = options.index(active) if active in options else 0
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
