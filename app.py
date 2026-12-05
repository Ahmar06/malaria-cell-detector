import os, glob
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

HF_REPO = "ahmar1/malaria-vgg16"          # Hugging Face model repo that holds vgg16.keras
MODEL_FILE = "vgg16.keras"

st.set_page_config(page_title="Malaria Cell Detector", page_icon="🔬")

@st.cache_resource(show_spinner="Loading the model (the first start takes a minute)...")
def load_model():
    path = os.path.join("models", MODEL_FILE)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_REPO, filename=MODEL_FILE)
    return tf.keras.models.load_model(path, compile=False)

model = load_model()

def predict(img):
    x = np.asarray(img.convert("RGB").resize((224, 224)), dtype=np.float32)[None]
    return float(model.predict(x, verbose=0)[0, 0])

st.title("🔬 Malaria Cell Detector")
st.write("Upload a picture of a single blood cell. A VGG16 deep learning model estimates whether the cell "
         "is **parasitized** (infected) or **uninfected**.")
st.caption("For learning only. This is NOT a medical tool and must not be used for diagnosis. "
           "It only works on single-cell images like the Kaggle/NIH malaria dataset.")

img = None
tab_up, tab_ex = st.tabs(["Upload an image", "Try an example"])
with tab_up:
    up = st.file_uploader("Blood cell image", type=["png", "jpg", "jpeg"])
    if up is not None:
        img = Image.open(up)
with tab_ex:
    names = [os.path.basename(f) for f in sorted(glob.glob("examples/*"))]
    choice = st.selectbox("Example image (the file name shows the true label)", ["(none)"] + names)
    if choice != "(none)" and img is None:
        img = Image.open(os.path.join("examples", choice))

if img is not None:
    st.image(img, width=224, caption="Input image")
    p = predict(img)
    if p >= 0.5:
        st.error(f"Looks PARASITIZED (probability {p:.1%})")
    else:
        st.success(f"Looks UNINFECTED (probability {1 - p:.1%})")
    st.progress(p)
    st.caption(f"P(Parasitized) = {p:.3f}   |   P(Uninfected) = {1 - p:.3f}")
