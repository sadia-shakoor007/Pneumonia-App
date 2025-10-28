# ------------------------- #
# 🩻 Pneumonia Detection App (Clean Version)
# ------------------------- #

import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time

# ------------------------- #
# ⚙️ Page Configuration
# ------------------------- #
st.set_page_config(page_title="🩻 Pneumonia Detection", page_icon="🧠", layout="wide")

# ------------------------- #
# 🌈 Custom Styling
# ------------------------- #
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%);
        color: #2c3e50;
        font-family: 'Inter', sans-serif;
    }

    h1 {
        font-size: 42px;
        text-align: center;
        font-weight: 800;
        color: #1a237e;
        margin-bottom: 5px;
    }

    h3 {
        text-align: center;
        font-weight: 400;
        color: #3949ab;
        margin-bottom: 30px;
    }

    .upload-box {
        border: 3px dashed #42a5f5;
        border-radius: 12px;
        background-color: #ffffff;
        padding: 35px;
        text-align: center;
        transition: 0.3s ease;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    }
    .upload-box:hover {
        background-color: #e3f2fd;
        border-color: #1565c0;
    }

    .stButton>button {
        background: linear-gradient(90deg, #42a5f5, #1e88e5);
        color: white;
        border: none;
        border-radius: 10px;
        font-size: 17px;
        padding: 10px 30px;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.1);
    }
    .stButton>button:hover {
        transform: scale(1.05);
        background: linear-gradient(90deg, #2196f3, #1976d2);
    }

    .stProgress > div > div > div > div {
        background-color: #42a5f5 !important;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------- #
# 🧠 Load TFLite Model
# ------------------------- #
@st.cache_resource
def load_tflite_model():
    model_path = "pneumonia_model.tflite"
    if not os.path.exists(model_path):
        st.error("❌ Model file not found! Place pneumonia_model.tflite in the same folder.")
        st.stop()
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_tflite_model()

# ------------------------- #
# 🩻 App Header
# ------------------------- #
st.markdown("""
<div style="text-align: center;">
    <img src="https://cdn-icons-png.flaticon.com/512/3774/3774299.png" width="100">
    <h1>🩺 Pneumonia Detection System</h1>
    <h3>AI-Powered Chest X-ray Analysis</h3>
</div>
""", unsafe_allow_html=True)

# ------------------------- #
# 📤 Upload Section
# ------------------------- #
st.markdown("""
<div class="upload-box">
    📤 <b>Upload your Chest X-ray (.jpg / .png)</b>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

# ------------------------- #
# 🔄 Preprocessing Function
# ------------------------- #
def preprocess_image(img):
    img = img.convert("L")  # grayscale
    img = img.resize((128, 128))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))  # shape (1,128,128,1)
    return img_array

# ------------------------- #
# 🔍 Prediction Logic
# ------------------------- #
if uploaded_file is not None:
    col1, col2 = st.columns([1, 1])
    image = Image.open(uploaded_file)

    with col1:
        st.image(image, caption="🩺 Uploaded X-ray", use_container_width=True)

    with col2:
        st.write("### 🔍 Analyzing the image...")
        img_array = preprocess_image(image)

        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Force correct dtype
        img_array = img_array.astype(input_details[0]['dtype'])

        # Run inference
        interpreter.set_tensor(input_details[0]['index'], img_array)
        with st.spinner("Running AI model... please wait"):
            time.sleep(1.0)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])[0][0]

            # Handle quantized output
            if output_details[0]['dtype'] in [np.uint8, np.int8]:
                scale, zero_point = output_details[0]['quantization']
                prediction = scale * (prediction - zero_point)

        # Compute probabilities
        prob_normal = float(prediction)        # label 1 = Normal
        prob_pneumonia = 1.0 - prob_normal     # label 0 = Pneumonia

        # Show progress bar
        st.progress(int(prob_pneumonia * 100))
        time.sleep(0.3)

        # Display result
        if prob_pneumonia > 0.5:
            st.error(f"🦠 **Pneumonia Detected!**  \nConfidence: {prob_pneumonia*100:.2f}%")
            st.markdown("⚠️ Please consult a medical professional for further advice.")
        else:
            st.success(f"✅ **Normal Lungs Detected**  \nConfidence: {prob_normal*100:.2f}%")
            st.markdown("💨 Everything looks good! No signs of pneumonia detected.")

# ------------------------- #
# ⚙️ Footer
# ------------------------- #
st.markdown("---")
st.markdown("""
<center>
Powered by TensorFlow Lite & Streamlit
</center>
""", unsafe_allow_html=True)
