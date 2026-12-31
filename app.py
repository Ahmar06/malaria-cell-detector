import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Malaria Cell Detector", page_icon="🔬")

CLASS_NAMES = ["Parasitized", "Uninfected"]   # training ke label order ke mutabiq

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("vgg16.keras", compile=False)

model = load_model()

try:
    h, w = model.input_shape[1:3]
except Exception:
    h, w = 224, 224

st.title("🔬 Malaria Cell Detector")
st.caption("Research/educational use only, not a diagnostic tool.")

file = st.file_uploader("Blood cell image upload karo", type=["jpg", "jpeg", "png"])

if file is not None:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", width=250)

    x = np.asarray(img.resize((w, h)), dtype=np.float32) / 255.0   # training jaisi preprocessing
    out = model(np.expand_dims(x, 0), training=False).numpy()[0]

    if out.shape[-1] == 1:                      # sigmoid output
        probs = [1 - float(out[0]), float(out[0])]
    else:                                       # softmax output
        probs = [float(p) for p in out]

    pred = int(np.argmax(probs))
    st.subheader(f"Prediction: {CLASS_NAMES[pred]}")
    for name, p in zip(CLASS_NAMES, probs):
        st.progress(p, text=f"{name}: {p*100:.1f}%")
