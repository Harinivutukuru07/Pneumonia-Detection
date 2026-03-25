import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image

st.set_page_config(
    page_title="Pneumonia Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #0a0f1e !important;
    color: #c8d6f0 !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stMain"],
.main, .block-container {
    background-color: #0a0f1e !important;
}

#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: rgba(0, 229, 255, 0.04) !important;
    border: 1.5px dashed rgba(0, 229, 255, 0.45) !important;
    border-radius: 10px !important;
    padding: 1.5rem !important;
}
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzoneInstructions"] * {
    color: #c8d6f0 !important;
    font-size: 15px !important;
}
[data-testid="stFileUploader"] label {
    color: #c8d6f0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: rgba(0, 229, 255, 0.1) !important;
    border: 1.5px solid rgba(0, 229, 255, 0.6) !important;
    color: #00e5ff !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: rgba(0, 229, 255, 0.2) !important;
    box-shadow: 0 0 16px rgba(0, 229, 255, 0.3) !important;
}

/* ── Alert boxes ── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    padding: 1.2rem 1.5rem !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] * {
    font-size: 20px !important;
    font-weight: 700 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Metrics ── */
[data-testid="stMetricValue"] {
    font-size: 30px !important;
    font-weight: 800 !important;
    color: #ffffff !important;
}
[data-testid="stMetricLabel"] p {
    font-size: 14px !important;
    font-weight: 500 !important;
    color: rgba(200, 215, 255, 0.7) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] * {
    color: #00e5ff !important;
    font-size: 16px !important;
}

/* ── Caption ── */
[data-testid="stCaptionContainer"] p,
.stCaption {
    color: rgba(180, 195, 220, 0.55) !important;
    font-size: 13px !important;
}

/* ── Divider ── */
hr {
    border-color: rgba(0, 229, 255, 0.15) !important;
    margin: 2rem 0 !important;
}

/* ── Image ── */
[data-testid="stImage"] img {
    border-radius: 10px !important;
    border: 1px solid rgba(0, 229, 255, 0.15) !important;
}
</style>
""", unsafe_allow_html=True)

# ── MODEL ──
base_path  = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_path, "pneumonia_model.h5")
try:
    model = tf.keras.models.load_model(model_path)
except Exception:
    st.error("Model file not found. Place pneumonia_model.h5 in the same directory.")
    st.stop()

for k in ["prediction_made"]:
    if k not in st.session_state:
        st.session_state[k] = False

# ═══════════════════════════════
# HEADER
# ═══════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    "<h1 style='color:#ffffff;font-size:40px;font-weight:800;"
    "font-family:Inter,sans-serif;margin:0 0 6px;letter-spacing:-0.5px;'>"
    "Pneumonia Detection</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='color:rgba(180,200,240,0.7);font-size:17px;"
    "font-family:Inter,sans-serif;margin:0 0 2rem;'>"
    "Upload a chest X-ray to detect signs of pneumonia using AI analysis.</p>",
    unsafe_allow_html=True
)

st.divider()

# ═══════════════════════════════
# UPLOAD
# ═══════════════════════════════
st.markdown(
    "<p style='color:#a0b8d8;font-size:13px;font-weight:600;letter-spacing:1.5px;"
    "text-transform:uppercase;margin-bottom:10px;'>Upload X-Ray Image</p>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Drag and drop or click to browse  —  JPG, PNG, JPEG  ·  Max 50 MB",
    type=["jpg", "jpeg", "png"]
)

# ═══════════════════════════════
# MAIN FLOW
# ═══════════════════════════════
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("<br>", unsafe_allow_html=True)
    _, cb, _ = st.columns([1.5, 2, 1.5])
    with cb:
        clicked = st.button("Run Analysis", use_container_width=True, key="analyze")

    if clicked:
        st.session_state.prediction_made = False
        with st.spinner("Analyzing X-ray..."):
            arr    = np.expand_dims(
                np.array(image.resize((224, 224))) / 255.0, 0
            ).astype("float32")
            pred   = model.predict(arr, verbose=0)
            p_pneu = float(pred[0][0])
            st.session_state.update({
                "prediction_made": True,
                "pneumonia_prob":  p_pneu,
                "normal_prob":     1.0 - p_pneu,
                "processed_image": arr,
                "uploaded_image":  image,
            })

    # ═══════════════════════════════
    # RESULT
    # ═══════════════════════════════
    if st.session_state.prediction_made:
        p_pneu  = st.session_state.pneumonia_prob
        p_norm  = st.session_state.normal_prob
        is_pneu = p_pneu >= 0.5
        conf    = p_pneu if is_pneu else p_norm

        st.divider()
        st.markdown(
            "<p style='color:#a0b8d8;font-size:13px;font-weight:600;letter-spacing:1.5px;"
            "text-transform:uppercase;margin-bottom:14px;'>Analysis Result</p>",
            unsafe_allow_html=True
        )

        if is_pneu:
            st.error(f"Pneumonia Detected  —  {conf*100:.1f}% Confidence")
        else:
            st.success(f"Normal  —  No Pneumonia Detected  ({conf*100:.1f}% Confidence)")

        st.markdown("<br>", unsafe_allow_html=True)

        col_l, col_r = st.columns([3, 1])
        with col_l:
            st.markdown(
                "<p style='color:#4caf50;font-size:15px;font-weight:600;"
                "font-family:Inter,sans-serif;margin-bottom:4px;'>Normal</p>",
                unsafe_allow_html=True
            )
            st.progress(float(p_norm))
            st.markdown(
                "<p style='color:#ff6b35;font-size:15px;font-weight:600;"
                "font-family:Inter,sans-serif;margin:16px 0 4px;'>Pneumonia</p>",
                unsafe_allow_html=True
            )
            st.progress(float(p_pneu))

        with col_r:
            st.metric("Normal",    f"{p_norm*100:.1f}%")
            st.metric("Pneumonia", f"{p_pneu*100:.1f}%")

        st.caption("This result is generated by an AI model and is not a medical diagnosis. Consult a qualified radiologist.")

        # ═══════════════════════════════
        # GRAD-CAM
        # ═══════════════════════════════
        st.divider()
        st.markdown(
            "<p style='color:#a0b8d8;font-size:13px;font-weight:600;letter-spacing:1.5px;"
            "text-transform:uppercase;margin-bottom:6px;'>AI Attention Map</p>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='color:rgba(180,200,240,0.7);font-size:15px;"
            "font-family:Inter,sans-serif;margin-bottom:16px;'>"
            "The highlighted regions show which areas of the lung influenced the AI's decision most. "
            "Warmer colours (red, yellow) indicate higher importance.</p>",
            unsafe_allow_html=True
        )

        def gradcam(img_arr, mdl, layer_name="Conv_1"):
            last_conv = None
            try:
                last_conv = mdl.get_layer(layer_name)
            except Exception:
                for lyr in reversed(mdl.layers):
                    if "conv" in lyr.name.lower():
                        last_conv = lyr
                        break
            if last_conv is None:
                return np.zeros((224, 224))

            grad_model = tf.keras.models.Model(
                inputs=mdl.inputs,
                outputs=[last_conv.output, mdl.output]
            )
            img_tensor = tf.cast(img_arr, tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(img_tensor)
                conv_outputs, predictions = grad_model(img_tensor)
                tape.watch(conv_outputs)
                loss = predictions[:, 0]
            grads = tape.gradient(loss, conv_outputs)
            if grads is None:
                return np.zeros((224, 224))
            pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
            heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis]).numpy()
            heatmap = np.maximum(heatmap, 0)
            mx      = np.max(heatmap)
            return heatmap / mx if mx > 0 else heatmap

        with st.spinner("Generating attention map..."):
            hm      = gradcam(st.session_state.processed_image, model)
            img_cv  = cv2.cvtColor(np.array(st.session_state.uploaded_image), cv2.COLOR_RGB2BGR)
            hm_rsz  = np.uint8(255 * cv2.resize(hm, (img_cv.shape[1], img_cv.shape[0])))
            overlay = cv2.cvtColor(
                cv2.addWeighted(img_cv, 0.55, cv2.applyColorMap(hm_rsz, cv2.COLORMAP_JET), 0.45, 0),
                cv2.COLOR_BGR2RGB
            )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                "<p style='color:#a0b8d8;font-size:14px;font-weight:600;"
                "text-align:center;margin-bottom:8px;'>Original X-Ray</p>",
                unsafe_allow_html=True
            )
            st.image(st.session_state.uploaded_image, use_container_width=True)
        with col_b:
            st.markdown(
                "<p style='color:#a0b8d8;font-size:14px;font-weight:600;"
                "text-align:center;margin-bottom:8px;'>Attention Overlay</p>",
                unsafe_allow_html=True
            )
            st.image(overlay, use_container_width=True)

# ── Footer ──
st.markdown("<br><br>", unsafe_allow_html=True)
st.divider()
st.caption("For research and educational purposes only. Not intended for clinical or diagnostic use.")