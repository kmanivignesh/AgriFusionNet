"""
AgriFusionNet — Paddy Leaf Disease Classification Dashboard
============================================================
Streamlit app for multimodal paddy leaf disease detection using
DenseNet201 + agronomic metadata (variety + crop age) + SE Attention.

Run:
    streamlit run app.py
"""

import os
import pickle
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="AgriFusionNet — Paddy Disease Classifier",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
MODEL_PATH        = "densenet201_metadata_final.h5"
LABEL_ENC_PATH    = "label_encoder.pkl"
AGE_SCALER_PATH   = "age_scaler.pkl"
IMG_SIZE          = 224

# Paddy varieties present in the Paddy Doctor dataset
PADDY_VARIETIES = [
    "ADT45", "AtchayaPonni", "IR20", "KarnatakaPonni",
    "Ponni", "Ponni (Navara)", "RR", "Surya",
]

DISEASE_INFO = {
    "bacterial_leaf_blight":   "Caused by *Xanthomonas oryzae*. Water-soaked lesions along leaf margins.",
    "bacterial_leaf_streak":   "Narrow, water-soaked inter-veinal streaks caused by *X. oryzae* pv. *oryzicola*.",
    "bacterial_panicle_blight":"Discoloration and sterility of spikelets due to bacterial infection.",
    "black_stem_borer":        "Larvae bore into stems causing 'deadheart' or 'whiteear' symptoms.",
    "blast":                   "Caused by *Magnaporthe oryzae*; spindle-shaped lesions on leaves.",
    "brown_spot":              "Circular to oval brown spots caused by *Helminthosporium oryzae*.",
    "downy_mildew":            "Yellowish patches on leaves caused by *Sclerophthora macrospora*.",
    "hispa":                   "Leaf-mining damage by the hispa beetle, producing white streaks.",
    "leaf_roller":             "Larvae roll leaves into tubes; feeding reduces photosynthesis.",
    "normal":                  "Healthy paddy leaf — no disease detected.",
    "tungro":                  "Viral disease transmitted by green leafhoppers; stunted yellow plants.",
    "white_stem_borer":        "Stem borer causing 'deadheart' in vegetative stage.",
    "yellow_stem_borer":       "Most damaging borer; causes 'deadheart' and 'whiteear'.",
}

# ──────────────────────────────────────────────
# Model & encoder loading
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_resources():
    """Load the trained model and preprocessing artifacts."""
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found: `{MODEL_PATH}`. Place it in the project root.")
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_ENC_PATH, "rb") as f:
        label_enc: LabelEncoder = pickle.load(f)

    with open(AGE_SCALER_PATH, "rb") as f:
        age_scaler = pickle.load(f)

    return model, label_enc, age_scaler


# ──────────────────────────────────────────────
# Preprocessing helpers
# ──────────────────────────────────────────────
def preprocess_image(uploaded_file) -> np.ndarray:
    """Decode and resize uploaded image to (IMG_SIZE, IMG_SIZE, 3) uint8."""
    raw = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img  # uint8 [0-255]


def encode_variety(variety: str, label_enc: LabelEncoder) -> int:
    """Label-encode the selected variety; unknown variety maps to 0."""
    try:
        return int(label_enc.transform([variety])[0])
    except ValueError:
        return 0


def normalize_age(age: int, age_scaler) -> float:
    """Min-Max scale crop age using the fitted scaler."""
    return float(age_scaler.transform([[age]])[0][0])


def build_model_inputs(img: np.ndarray, variety_enc: int, age_norm: float):
    """Return the three numpy arrays the model expects."""
    img_arr     = (img.astype(np.float32) / 255.0)[np.newaxis]          # (1, 224, 224, 3)
    variety_arr = np.array([[variety_enc]], dtype=np.int32)              # (1, 1)
    age_arr     = np.array([[age_norm]],   dtype=np.float32)             # (1, 1)
    return img_arr, variety_arr, age_arr


# ──────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────
def predict(model, img_arr, variety_arr, age_arr):
    """Run inference; return (pred_class_idx, confidence, full_probs)."""
    probs     = model.predict([img_arr, variety_arr, age_arr], verbose=0)[0]
    pred_idx  = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    return pred_idx, confidence, probs


# ──────────────────────────────────────────────
# GradCAM
# ──────────────────────────────────────────────
def _find_last_conv_layer(model) -> str:
    """Return the name of the last convolutional/concat layer in the model."""
    candidates = [
        layer.name for layer in model.layers
        if isinstance(layer, (
            tf.keras.layers.Conv2D,
            tf.keras.layers.Concatenate,
        ))
    ]
    if not candidates:
        # Fallback: last layer that still has 4-D output
        for layer in reversed(model.layers):
            try:
                if len(layer.output_shape) == 4:
                    return layer.name
            except Exception:
                continue
    return candidates[-1] if candidates else model.layers[-3].name


def generate_gradcam(model, img_arr, variety_arr, age_arr, pred_idx: int) -> np.ndarray:
    """Return a (H, W) heatmap array in [0, 1]."""
    layer_name = _find_last_conv_layer(model)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model([img_arr, variety_arr, age_arr])
        loss = preds[:, pred_idx]

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        return np.ones((7, 7))

    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_mean(conv_out[0] * pooled, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def overlay_heatmap(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET-coloured heatmap onto the original image."""
    h, w = img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colour  = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colour  = cv2.cvtColor(heatmap_colour, cv2.COLOR_BGR2RGB)
    blended = np.clip(heatmap_colour * alpha + img * (1 - alpha), 0, 255).astype(np.uint8)
    return blended


# ──────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────
def plot_probabilities(probs: np.ndarray, classes: list, pred_idx: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 6))
    colours = ["#ef5350" if i == pred_idx else "#90caf9" for i in range(len(classes))]
    y_pos   = np.arange(len(classes))

    bars = ax.barh(y_pos, probs, color=colours, edgecolor="white", height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.replace("_", " ").title() for c in classes], fontsize=10)
    ax.set_xlabel("Probability", fontsize=11)
    ax.set_title("Class Probability Distribution", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.grid(axis="x", alpha=0.3)

    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{p:.3f}", va="center", ha="left", fontsize=9)

    plt.tight_layout()
    return fig


def plot_gradcam(img: np.ndarray, heatmap: np.ndarray, pred_label: str) -> plt.Figure:
    overlay = overlay_heatmap(img, heatmap)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img)
    axes[0].set_title("Original Image", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("GradCAM Heatmap", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay — {pred_label.replace('_', ' ').title()}",
                      fontsize=12, fontweight="bold")
    axes[2].axis("off")

    plt.suptitle("Grad-CAM: Disease-Relevant Regions", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def plot_metadata_sensitivity(model, img_arr, variety_arr, age_arr,
                               pred_idx: int, age_scaler, num_varieties: int) -> plt.Figure:
    """Show how prediction confidence shifts as variety / age changes."""
    base_conf = float(model.predict([img_arr, variety_arr, age_arr], verbose=0)[0][pred_idx])

    # Variety sweep
    var_confs = []
    for v in range(num_varieties):
        p = model.predict([img_arr, np.array([[v]], dtype=np.int32), age_arr], verbose=0)
        var_confs.append(float(p[0][pred_idx]))

    # Age sweep (5 evenly spaced normalised values)
    age_vals  = np.linspace(0, 1, 10)
    age_confs = []
    for a in age_vals:
        p = model.predict([img_arr, variety_arr, np.array([[a]], dtype=np.float32)], verbose=0)
        age_confs.append(float(p[0][pred_idx]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Variety bar
    colours_v = ["#ef5350" if v == int(variety_arr[0, 0]) else "#81c784"
                 for v in range(num_varieties)]
    ax1.bar(range(num_varieties), var_confs, color=colours_v, edgecolor="white")
    ax1.axhline(base_conf, color="black", linestyle="--", linewidth=1.2, label="Current variety")
    ax1.set_xticks(range(num_varieties))
    ax1.set_xticklabels([f"V{i}" for i in range(num_varieties)], rotation=45)
    ax1.set_ylabel("Predicted Confidence", fontsize=11)
    ax1.set_title("Variety Sensitivity", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0, 1.05)

    # Age line
    # Convert normalised values back to real ages for the x-axis
    age_min = float(age_scaler.data_min_[0])
    age_max = float(age_scaler.data_max_[0])
    real_ages = age_vals * (age_max - age_min) + age_min

    ax2.plot(real_ages, age_confs, "o-", color="#42a5f5", linewidth=2, markersize=7)
    ax2.axhline(base_conf, color="black", linestyle="--", linewidth=1.2, label="Current age")
    ax2.set_xlabel("Crop Age (days)", fontsize=11)
    ax2.set_ylabel("Predicted Confidence", fontsize=11)
    ax2.set_title("Age Sensitivity", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.suptitle("Metadata Sensitivity Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
def render_sidebar(age_scaler):
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Paddy_Field.jpg/320px-Paddy_Field.jpg",
        use_column_width=True,
    )
    st.sidebar.title("🌾 AgriFusionNet")
    st.sidebar.markdown("Multimodal paddy leaf disease detection combining **CNN vision** + **agronomic metadata**.")
    st.sidebar.markdown("---")

    st.sidebar.header("📥 Input Parameters")
    uploaded = st.sidebar.file_uploader("Upload Paddy Leaf Image", type=["jpg", "jpeg", "png"])

    variety = st.sidebar.selectbox(
        "Paddy Variety",
        options=PADDY_VARIETIES,
        help="Select the paddy cultivar variety.",
    )

    age_min = int(age_scaler.data_min_[0])
    age_max = int(age_scaler.data_max_[0])
    age = st.sidebar.slider(
        "Crop Age (days)",
        min_value=age_min,
        max_value=age_max,
        value=(age_min + age_max) // 2,
        help="Days since transplanting.",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Model:** DenseNet201 + SE Attention + Metadata Fusion  \n"
        "**Dataset:** Paddy Doctor (5 200 images, 13 classes)  \n"
        "**Accuracy:** 89.17 %"
    )
    return uploaded, variety, age


# ──────────────────────────────────────────────
# Main app
# ──────────────────────────────────────────────
def main():
    model, label_enc, age_scaler = load_resources()
    classes = list(label_enc.classes_)

    uploaded, variety, age = render_sidebar(age_scaler)

    # ── Hero header ──
    st.markdown(
        "<h1 style='text-align:center;color:#2e7d32;'>🌾 AgriFusionNet</h1>"
        "<p style='text-align:center;color:#555;font-size:17px;'>"
        "Attention-Enhanced Multimodal Paddy Leaf Disease Detection</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── No image yet ──
    if uploaded is None:
        col1, col2, col3 = st.columns(3)
        col1.metric("🧬 Disease Classes", "13")
        col2.metric("🌱 Training Images", "5 200")
        col3.metric("🎯 Best Accuracy", "89.17 %")
        st.info("👈 Upload a paddy leaf image in the sidebar to get started.")

        with st.expander("📖 About AgriFusionNet"):
            st.markdown(
                """
                **AgriFusionNet** is a multimodal deep learning framework that combines:
                - 🖼️ **RGB paddy leaf images** processed by a DenseNet201 backbone
                - 🌱 **Agronomic metadata** — paddy variety (embedding) + crop age (Min-Max scaled)
                - 🔍 **SE Attention** for channel-wise feature recalibration

                The fused 192-dimensional representation is passed through a shared
                classification head to predict one of **13 paddy leaf disease classes**.

                > *Paper: "AgriFusionNet: An Attention-Enhanced Multi-Modal Fusion Framework
                > for Paddy Leaf Disease Detection" — Amrita Vishwa Vidyapeetham, 2024*
                """
            )

        with st.expander("📊 Supported Disease Classes"):
            rows = []
            for cls, desc in DISEASE_INFO.items():
                rows.append({"Class": cls.replace("_", " ").title(), "Description": desc})
            st.table(pd.DataFrame(rows))
        return

    # ── Process inputs ──
    img          = preprocess_image(uploaded)
    variety_enc  = encode_variety(variety, label_enc)
    age_norm     = normalize_age(age, age_scaler)
    img_arr, variety_arr, age_arr = build_model_inputs(img, variety_enc, age_norm)

    # Run prediction
    with st.spinner("Running inference…"):
        pred_idx, confidence, probs = predict(model, img_arr, variety_arr, age_arr)

    pred_label = classes[pred_idx]

    # ── Top result banner ──
    is_healthy = pred_label == "normal"
    colour     = "#2e7d32" if is_healthy else "#c62828"
    emoji      = "✅" if is_healthy else "⚠️"

    st.markdown(
        f"<div style='background:{colour}18;border-left:5px solid {colour};"
        f"padding:16px 20px;border-radius:6px;margin-bottom:20px;'>"
        f"<h3 style='color:{colour};margin:0;'>{emoji} "
        f"{pred_label.replace('_',' ').title()}</h3>"
        f"<p style='margin:4px 0 0;color:#444;font-size:15px;'>"
        f"Confidence: <b>{confidence:.1%}</b> &nbsp;|&nbsp; "
        f"Variety: <b>{variety}</b> &nbsp;|&nbsp; "
        f"Age: <b>{age} days</b></p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Disease info card
    if pred_label in DISEASE_INFO:
        st.markdown(
            f"<div style='background:#f9fbe7;padding:10px 16px;border-radius:6px;"
            f"border:1px solid #dce775;margin-bottom:20px;'>"
            f"<b>About this disease:</b> {DISEASE_INFO[pred_label]}</div>",
            unsafe_allow_html=True,
        )

    # ── Tabs ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Prediction", "🔥 Grad-CAM", "📈 Metadata Sensitivity", "ℹ️ Model Info"
    ])

    # ── Tab 1: Prediction ──
    with tab1:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(img, caption="Uploaded Image", use_column_width=True)
            st.markdown(f"**Variety:** {variety}")
            st.markdown(f"**Age:** {age} days (normalised: `{age_norm:.3f}`)")
        with c2:
            st.pyplot(plot_probabilities(probs, classes, pred_idx))

    # ── Tab 2: Grad-CAM ──
    with tab2:
        st.markdown(
            "**Grad-CAM** highlights the leaf regions that most influenced the prediction. "
            "🔴 Red = high activation &nbsp; 🔵 Blue = low activation"
        )
        with st.spinner("Generating Grad-CAM…"):
            try:
                heatmap = generate_gradcam(model, img_arr, variety_arr, age_arr, pred_idx)
                st.pyplot(plot_gradcam(img, heatmap, pred_label))
            except Exception as e:
                st.error(f"Grad-CAM failed: {e}")

    # ── Tab 3: Metadata Sensitivity ──
    with tab3:
        st.markdown(
            "Shows how model confidence in the predicted class changes as "
            "**variety** or **crop age** varies (all else held constant)."
        )
        with st.spinner("Running sensitivity analysis…"):
            try:
                num_varieties = len(label_enc.classes_)  # label_enc for variety in original app
                # Use actual number of unique encoded variety values
                # (variety_enc values go 0..N-1 for N varieties in training data)
                max_var_idx = variety_enc + 1  # safe fallback
                # Try to infer from model embedding layer
                for layer in model.layers:
                    if hasattr(layer, "input_dim"):
                        max_var_idx = layer.input_dim
                        break
                fig = plot_metadata_sensitivity(
                    model, img_arr, variety_arr, age_arr,
                    pred_idx, age_scaler, max_var_idx
                )
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Sensitivity analysis failed: {e}")

    # ── Tab 4: Model Info ──
    with tab4:
        c1, c2, c3 = st.columns(3)
        c1.metric("Parameters", "~20 M")
        c2.metric("Backbone", "DenseNet201")
        c3.metric("Attention", "SE (r=8)")

        st.markdown("### 🏷️ Disease Classes")
        cls_df = pd.DataFrame({
            "Index": range(len(classes)),
            "Class": [c.replace("_", " ").title() for c in classes],
            "Raw Label": classes,
        })
        st.dataframe(cls_df, use_container_width=True, hide_index=True)

        st.markdown("### 📐 Architecture Summary")
        st.markdown(
            """
            | Stage | Details |
            |---|---|
            | Image input | 224 × 224 × 3 RGB |
            | Backbone | DenseNet201 (ImageNet weights, top removed) |
            | Image embedding | GAP → 512 → 256 → **128** |
            | Variety embedding | Label-encoded → 8-d learnable embedding → Dense 32 |
            | Age embedding | Min-Max scaled → Dense **16** |
            | Metadata vector | concat → Dense **64** |
            | Fusion | concat(128, 64) = **192-d** |
            | Attention | SE block (reduction ratio 8) |
            | Classifier head | 256 → 128 → 64 → Softmax(13) |
            | Optimizer | Adam, lr = 1e-4 |
            | Loss | Categorical Cross-Entropy |
            """
        )

        st.markdown("### 📊 Performance")
        perf_df = pd.DataFrame({
            "Model Variant":    ["Image Only", "+ Metadata", "+ Metadata + CBAM", "+ Metadata + SE"],
            "Accuracy":         [0.69, 0.88, 0.85, 0.89],
            "Precision":        [0.72, 0.88, 0.85, 0.89],
            "Recall":           [0.69, 0.88, 0.85, 0.89],
            "F1":               [0.69, 0.88, 0.85, 0.89],
        })
        st.dataframe(perf_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
