"""Streamlit app: upload a handwritten Arabic-Indic number and read it.

Run:  streamlit run app.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from pipeline import recognize_number
from preprocessing import DIGITS_AR

st.set_page_config(page_title="Arabic-Indic Number Recognition",
                   layout="wide")
st.title("Arabic-Indic Handwritten Number Recognition")
st.write("Upload an image of a handwritten number (٠١٢٣٤٥٦٧٨٩). "
         "The system separates the digits with OpenCV and recognizes "
         "each one with the selected model.")

model_label = st.sidebar.radio(
    "Model", ["Custom CNN", "MobileNetV2 (Transfer Learning)"])
kind = "custom" if model_label.startswith("Custom") else "transfer"

uploaded = st.file_uploader("Choose an image",
                            type=["png", "jpg", "jpeg", "bmp"])
sample = Path(__file__).resolve().parent / "examples"
samples = sorted(sample.glob("composite_*.png")) if sample.exists() else []
use_sample = st.checkbox("Or use a sample image", value=not uploaded and bool(samples))

image = None
if uploaded is not None:
    image = cv2.cvtColor(np.array(Image.open(uploaded).convert("RGB")),
                         cv2.COLOR_RGB2BGR)
elif use_sample and samples:
    image = cv2.imread(str(samples[0]))

if image is not None:
    result = recognize_number(image, kind)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                 if len(image.shape) == 3 else image)
    with col2:
        st.subheader("Processed image and detected digits")
        annotated = cv2.cvtColor(result["binary"], cv2.COLOR_GRAY2BGR)
        for x, y, w, h in result["boxes"]:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 3)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

    if result["crops"]:
        st.subheader("Digit crops (left to right)")
        cols = st.columns(len(result["crops"]))
        for col, crop, digit, conf in zip(cols, result["crops"],
                                          result["digits"],
                                          result["confidences"]):
            with col:
                st.image(crop, width=90)
                st.write(f"{DIGITS_AR[digit]} ({digit})")
                st.write(f"{conf * 100:.1f}%")
        st.success(f"Final number: {result['number_arabic_indic']}  "
                   f"({result['number_western']})")
        st.caption(f"Model: {model_label} | "
                   f"recognition time: "
                   f"{result['inference_time_sec'] * 1000:.0f} ms")
    else:
        st.warning("No digits were detected. Try a clearer image with "
                   "dark writing on a light background.")
