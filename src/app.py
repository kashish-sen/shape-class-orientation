import streamlit as st
from PIL import Image
import timm
import torch
from torchvision import transforms
import torch.nn.functional as F

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Shape Classifier",
    page_icon="🔬",
    layout="centered"
)

# ─────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0d0d0d;
    color: #f0ede6;
}

h1, h2, h3 {
    font-family: 'DM Mono', monospace !important;
    letter-spacing: -0.5px;
}

.result-card {
    background: #1a1a1a;
    border: 1px solid #2e2e2e;
    border-radius: 12px;
    padding: 24px 28px;
    margin-top: 20px;
}

.class-label {
    font-family: 'DM Mono', monospace;
    font-size: 2rem;
    font-weight: 500;
    color: #e8ff6b;
    margin: 0;
}

.conf-text {
    font-family: 'DM Mono', monospace;
    font-size: 0.85rem;
    color: #888;
    margin-top: 4px;
}

.uncertain-label {
    font-family: 'DM Mono', monospace;
    font-size: 2rem;
    color: #ff6b6b;
}

.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #1f1f1f;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
}

.prob-bar-bg {
    background: #1f1f1f;
    border-radius: 4px;
    height: 6px;
    margin-top: 4px;
    overflow: hidden;
}

.threshold-info {
    background: #111;
    border-left: 3px solid #e8ff6b;
    padding: 10px 14px;
    border-radius: 4px;
    font-size: 0.82rem;
    font-family: 'DM Mono', monospace;
    color: #aaa;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS  ← fix class names here
# ─────────────────────────────────────────────
CLASS_NAMES = [
    "cylindrical_bottle",
    "rectangle_box",
    "rectangular_bottle_curved",
    "tube"
]

MODEL_PATH = "../saved_model/model.pth"   # adjust if running from src/

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

# ─────────────────────────────────────────────
# TRANSFORM
# ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
def predict(image: Image.Image, threshold: float):
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)[0]

    confidence, pred_idx = probs.max(0)
    confidence = confidence.item()
    pred_idx = pred_idx.item()

    all_probs = {CLASS_NAMES[i]: probs[i].item() for i in range(len(CLASS_NAMES))}

    if confidence < threshold:
        return "Uncertain", confidence, pred_idx, all_probs

    return CLASS_NAMES[pred_idx], confidence, pred_idx, all_probs

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.markdown("## 🔬 Shape Classifier")
st.markdown("Upload an image and set a confidence threshold. The model only commits to a class if it's confident enough.")

# Load model (with spinner)
with st.spinner("Loading model..."):
    try:
        model = load_model()
        st.success("Model loaded ✓", icon="✅")
    except Exception as e:
        st.error(f"❌ Could not load model: {e}")
        st.stop()

st.divider()

# ── Threshold slider ──
col1, col2 = st.columns([2, 1])

with col1:
    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.30,
        max_value=0.99,
        value=0.70,
        step=0.01,
        help="Model will say 'Uncertain' if max class probability is below this value."
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='threshold-info'>
        Threshold: <strong style='color:#e8ff6b'>{threshold:.0%}</strong><br>
        Only predictions above this confidence are shown.
    </div>
    """, unsafe_allow_html=True)

# ── Upload ──
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col_img, col_res = st.columns([1, 1])

    with col_img:
        st.image(image, caption="Uploaded image", use_column_width=True)

    with col_res:
        label, conf, pred_idx, all_probs = predict(image, threshold)

        is_uncertain = label == "Uncertain"

        if is_uncertain:
            st.markdown(f"""
            <div class='result-card'>
                <p class='uncertain-label'>⚠ Uncertain</p>
                <p class='conf-text'>Best guess: <b>{CLASS_NAMES[pred_idx]}</b> at {conf:.1%} — below threshold of {threshold:.0%}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-card'>
                <p class='class-label'>{label}</p>
                <p class='conf-text'>Confidence: {conf:.1%} &nbsp;·&nbsp; Threshold: {threshold:.0%}</p>
            </div>
            """, unsafe_allow_html=True)

    # ── All class probabilities ──
    st.markdown("#### Class Probabilities")
    for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        bar_color = "#e8ff6b" if cls == CLASS_NAMES[pred_idx] else "#333"
        st.markdown(f"""
        <div style='margin-bottom:10px;'>
            <div class='prob-row'>
                <span style='color:#ccc'>{cls}</span>
                <span style='color:#e8ff6b; font-weight:600'>{prob:.1%}</span>
            </div>
            <div class='prob-bar-bg'>
                <div style='width:{prob*100:.1f}%; background:{bar_color}; height:6px; border-radius:4px;'></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
else:
    st.info("⬆ Upload an image to get started.", icon="🖼️")