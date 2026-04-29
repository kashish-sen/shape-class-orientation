import streamlit as st
import torch
import cv2
import numpy as np
from torchvision import transforms
import timm
import torch.nn as nn
import os
from utils import predict_with_confidence, rotate_image, idx_to_angle

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Orientation Corrector",
    page_icon="🔄",
    layout="wide"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -1px;
        color: #0f172a;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-top: 4px;
        margin-bottom: 2rem;
    }

    .confidence-box {
        border-radius: 12px;
        padding: 1rem 1.4rem;
        margin-top: 0.5rem;
    }

    .high-conf {
        background: #dcfce7;
        border-left: 4px solid #16a34a;
    }

    .low-conf {
        background: #fef9c3;
        border-left: 4px solid #ca8a04;
    }

    .stat-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.8rem 1.2rem;
        text-align: center;
        margin-bottom: 8px;
    }

    .stat-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stat-value {
        font-family: 'Space Mono', monospace;
        font-size: 1.3rem;
        font-weight: 700;
        color: #0f172a;
    }

    .prob-bar-label {
        font-size: 0.82rem;
        color: #475569;
        margin-bottom: 2px;
    }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #94a3b8;
        margin: 1.2rem 0 0.5rem;
    }

    div[data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }

    .stSlider [data-baseweb="slider"] {
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATHS = [
    "artifacts/model_fold_0.pth",
    "../artifacts/model_fold_0.pth",
    "artifacts/efficientnet.pth",
    "../artifacts/efficientnet.pth",
]

# ─────────────────────────────────────────────
# Model Loader
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(model_path):
    model = timm.create_model("efficientnet_b0", pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, 4)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🔄 Orientation Corrector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">EfficientNet-B0 · Classifies & corrects image rotation (0° / 90° / 180° / 270°)</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar — Settings
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0, max_value=1.0,
        value=0.70, step=0.05,
        help="Model only corrects the image if max class confidence is above this value."
    )

    st.markdown(f"""
    <div class="confidence-box {'high-conf' if threshold >= 0.6 else 'low-conf'}">
        {'🟢 <b>Strict mode</b> — only high-confidence predictions accepted.' if threshold >= 0.6 else '🟡 <b>Lenient mode</b> — lower confidence accepted.'}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📂 Model Path")

    model_path_input = st.text_input(
        "Custom model path (optional)",
        placeholder="artifacts/model_fold_0.pth"
    )

    if model_path_input:
        resolved_path = model_path_input if os.path.exists(model_path_input) else None
    else:
        resolved_path = next((p for p in MODEL_PATHS if os.path.exists(p)), None)

    if resolved_path:
        st.success(f"✅ Model found:\n`{resolved_path}`")
    else:
        st.error("❌ No model file found. Check path.")

    st.markdown("---")
    st.caption(f"Running on: **{DEVICE.upper()}**")

# ─────────────────────────────────────────────
# Main — Upload
# ─────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload an image to detect and correct its orientation",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if not resolved_path:
    st.warning("⚠️ Please provide a valid model `.pth` file path in the sidebar.")
    st.stop()

# Load model
with st.spinner("Loading model..."):
    model = load_model(resolved_path)

# ─────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────
if uploaded_file:
    bytes_data = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Failed to decode image. Please try a different file.")
        st.stop()

    pred, confidence, all_probs = predict_with_confidence(
        model, img, transform, DEVICE, threshold
    )

    # ── Layout ──
    col_orig, col_result, col_stats = st.columns([1, 1, 0.85])

    with col_orig:
        st.markdown('<div class="section-header">Original</div>', unsafe_allow_html=True)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_result:
        st.markdown('<div class="section-header">Corrected</div>', unsafe_allow_html=True)

        if pred is None:
            st.warning(f"⚠️ Confidence too low ({confidence*100:.1f}%) — below threshold of {threshold*100:.0f}%.\n\nImage unchanged.")
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            angle = idx_to_angle[pred]
            corrected = rotate_image(img, angle)
            st.image(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_stats:
        st.markdown('<div class="section-header">Prediction</div>', unsafe_allow_html=True)

        if pred is not None:
            angle = idx_to_angle[pred]
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Detected Rotation</div>
                <div class="stat-value">{angle}°</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Confidence</div>
                <div class="stat-value">{confidence*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="confidence-box high-conf" style="margin-top:0.8rem">
                ✅ <b>High confidence</b> — image corrected by rotating {angle}°.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Best Confidence</div>
                <div class="stat-value">{confidence*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="confidence-box low-conf" style="margin-top:0.8rem">
                ⚠️ <b>Low confidence</b> — model is uncertain. Image not corrected.
                <br><br>Try lowering the threshold to <b>{max(0.0, confidence - 0.05)*100:.0f}%</b> to accept this prediction.
            </div>
            """, unsafe_allow_html=True)

        # ── Class Probabilities ──
        st.markdown('<div class="section-header" style="margin-top:1.2rem">Class Probabilities</div>', unsafe_allow_html=True)

        for angle_val, prob in sorted(all_probs.items()):
            is_top = (pred is not None and idx_to_angle[pred] == angle_val)
            bar_color = "#16a34a" if is_top else "#94a3b8"
            st.markdown(f'<div class="prob-bar-label">{angle_val}° — {prob:.1f}%</div>', unsafe_allow_html=True)
            st.progress(prob / 100)

else:
    # Empty state
    st.markdown("""
    <div style="
        border: 2px dashed #cbd5e1;
        border-radius: 16px;
        padding: 3rem 2rem;
        text-align: center;
        color: #94a3b8;
        margin-top: 1rem;
    ">
        <div style="font-size: 3rem">🖼️</div>
        <div style="font-family: 'Space Mono', monospace; font-size: 1rem; margin-top: 0.5rem;">
            Upload an image to get started
        </div>
        <div style="font-size: 0.85rem; margin-top: 0.5rem;">
            Supported: JPG · PNG · BMP · WebP
        </div>
    </div>
    """, unsafe_allow_html=True)