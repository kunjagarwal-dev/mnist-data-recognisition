import streamlit as st
from streamlit_drawable_canvas import st_canvas
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps

# ---------- Page Config ----------
st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="✏️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------- Custom CSS ----------
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .title-text {
        font-size: 42px;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle-text {
        text-align: center;
        color: #9ca3af;
        font-size: 16px;
        margin-bottom: 30px;
    }
    .prediction-box {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        border-radius: 16px;
        padding: 25px;
        text-align: center;
        margin-top: 15px;
    }
    .prediction-number {
        font-size: 72px;
        font-weight: 900;
        color: white;
        margin: 0;
    }
    .confidence-text {
        color: #e0e7ff;
        font-size: 16px;
        margin-top: 5px;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #6366f1, #ec4899);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
        width: 100%;
    }
    div.stButton > button:hover {
        opacity: 0.9;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
@st.cache_resource
def get_model():
    return load_model("models/mnist_cnn.h5")

model = get_model()

# ---------- Header ----------
st.markdown('<p class="title-text">✏️ Digit Recognizer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Draw a digit (0–9) below and let the CNN guess it</p>', unsafe_allow_html=True)

# ---------- Layout ----------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("#### 🎨 Draw here")
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=10,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )
    predict_btn = st.button("🔮 Predict")
    clear_hint = st.caption("Use the canvas toolbar (top-right of canvas) to clear/undo.")

with col2:
    st.markdown("#### 📊 Result")
    result_placeholder = st.empty()
    chart_placeholder = st.empty()

    if not predict_btn:
        result_placeholder.info("Draw a digit and click **Predict** to see the result here.")

# ---------- Prediction Logic ----------
if predict_btn:
    if canvas_result.image_data is None:
        result_placeholder.warning("Please draw a digit first.")
    else:
        # Convert canvas RGBA image to grayscale 28x28
        img = Image.fromarray(canvas_result.image_data.astype("uint8"), mode="RGBA").convert("L")
        img = img.resize((28, 28))
        img_array = np.array(img).astype("float32") / 255.0

        # Canvas is already white-on-black (matches MNIST format), no inversion needed
        img_array = img_array.reshape(1, 28, 28, 1)

        # Predict
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_digit = int(np.argmax(predictions))
        confidence = float(np.max(predictions)) * 100

        # Display prediction
        result_placeholder.markdown(f"""
            <div class="prediction-box">
                <p class="prediction-number">{predicted_digit}</p>
                <p class="confidence-text">Confidence: {confidence:.1f}%</p>
            </div>
        """, unsafe_allow_html=True)

        # Confidence bar chart for all classes
        chart_placeholder.bar_chart(
            {"Confidence": predictions},
            height=250,
        )

# ---------- Footer ----------
st.markdown("---")
st.caption("Built with a CNN trained on MNIST (98.7% test accuracy) · TensorFlow + Streamlit")