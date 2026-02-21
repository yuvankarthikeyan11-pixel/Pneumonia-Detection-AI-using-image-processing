import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🫁",
    layout="wide"
)

# ---------------- THEME SELECTOR ----------------
theme = st.sidebar.selectbox(
    "🎨 Select Theme",
    ["Medical Light", "Dark Hospital", "Medical Green", "Futuristic AI"]
)

# ---------------- THEME COLORS ----------------
if theme == "Medical Light":
    bg = "#f4f8ff"
    text = "#0a3d62"
    card = "#ffffff"
elif theme == "Dark Hospital":
    bg = "#0e1117"
    text = "white"
    card = "#161b22"
elif theme == "Medical Green":
    bg = "#e8f5e9"
    text = "#1b5e20"
    card = "#ffffff"
else:
    bg = "#0f2027"
    text = "#00e5ff"
    card = "#203a43"

# ---------------- APPLY STYLE ----------------
st.markdown(f"""
<style>
.stApp {{
    background-color: {bg};
    color: {text};
}}
.info-box {{
    background-color: {card};
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 15px;
}}
.detected {{
    background-color: #ffebee;
    color: #b71c1c;
    padding: 25px;
    border-radius: 12px;
    font-size: 22px;
    text-align: center;
    font-weight: bold;
}}
.normal {{
    background-color: #e8f5e9;
    color: #1b5e20;
    padding: 25px;
    border-radius: 12px;
    font-size: 22px;
    text-align: center;
    font-weight: bold;
}}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_model.h5")

model = load_model()

# ---------------- HEADER ----------------
st.title("🫁 AI Pneumonia Detection System")
st.write("### Smart Screening Tool Using Chest X-Ray Images")

# ---------------- ABOUT ----------------
st.markdown("## 📘 About Pneumonia")
st.markdown("""
<div class="info-box">
Pneumonia is a lung infection causing inflammation of air sacs which may fill with fluid.
Symptoms include cough, fever, breathing difficulty, and chest pain.
Early detection helps prevent severe complications.
</div>
""", unsafe_allow_html=True)

st.markdown("## 🤖 About This AI System")
st.markdown("""
<div class="info-box">
This AI system analyzes chest X-ray images using deep learning to assist early pneumonia detection.

✔ Instant AI analysis  
✔ Supports doctors & rural healthcare  
✔ Fast and lightweight detection  
✔ Designed for emergency screening  
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------- UPLOAD SECTION ----------------
st.header("📤 Upload Chest X-ray")

uploaded_file = st.file_uploader(
    "Upload an X-ray image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:
    # Convert to RGB safely
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded X-ray", use_column_width=True)

    # ---------- PREPROCESSING (CLOUD SAFE) ----------
    img = image.resize((224, 224))
    img_array = np.array(img)

    # ensure 3 channels
    if img_array.shape[-1] != 3:
        img_array = np.stack((img_array,) * 3, axis=-1)

    img_array = img_array.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---------- PREDICTION ----------
    prediction = float(model.predict(img_array, verbose=0)[0][0])
    confidence = prediction * 100

    with col2:
        st.subheader("🩺 Diagnosis Result")

        if prediction > 0.5:
            st.markdown(
                f'<div class="detected">⚠ Pneumonia DETECTED<br>Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="normal">✔ Pneumonia NOT DETECTED<br>Confidence: {confidence:.2f}%<br>Stay Healthy 💚</div>',
                unsafe_allow_html=True
            )

st.markdown("---")
st.caption("AI Medical Imaging Tool • For Screening Support Only")
