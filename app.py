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

# ---------------- CUSTOM THEME ----------------
st.markdown("""
<style>
.main {
    background-color: #f0f6ff;
}

h1 {
    color: #0a3d62;
}

h2, h3 {
    color: #154360;
}

.info-box {
    background-color: #e8f4fd;
    padding: 20px;
    border-radius: 10px;
}

.detected {
    background-color: #fdecea;
    color: #b71c1c;
    padding: 20px;
    border-radius: 10px;
    font-size: 22px;
    text-align: center;
    font-weight: bold;
}

.normal {
    background-color: #e8f5e9;
    color: #1b5e20;
    padding: 20px;
    border-radius: 10px;
    font-size: 22px;
    text-align: center;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("pneumonia_model.h5")

# ---------------- HEADER ----------------
st.title("🫁 AI Pneumonia Detection System")
st.write("### Smart Screening Tool Using Chest X-Ray Images")

# ---------------- ABOUT SECTION ----------------
st.markdown("## 📘 About Pneumonia")

st.markdown("""
<div class="info-box">
<b>Pneumonia</b> is a lung infection that causes inflammation in the air sacs.  
These sacs may fill with fluid or pus, leading to:

• chest pain while breathing  
• cough with mucus  
• fever and chills  
• difficulty breathing  

Early detection is critical to prevent severe complications, especially in children, elderly, and immunocompromised patients.
</div>
""", unsafe_allow_html=True)

st.markdown("## 🤖 About This AI System")

st.markdown("""
<div class="info-box">
This AI system analyzes chest X-ray images using deep learning to assist in early pneumonia detection.

✔ Uses MobileNetV2 deep learning architecture  
✔ Provides instant diagnosis support  
✔ Designed for rural & emergency healthcare use  
✔ Helps doctors make faster decisions  
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------- UPLOAD SECTION ----------------
st.header("📤 Upload Chest X-Ray")

uploaded_file = st.file_uploader(
    "Upload an X-ray image (JPG, PNG)",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded X-ray", use_column_width=True)

    # preprocess
    img = image.resize((224,224))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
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
st.caption("AI Medical Imaging Tool • For Educational & Screening Support Only")