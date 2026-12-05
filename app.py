import os, glob
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

HF_REPO = "ahmar1/malaria-vgg16"          # Hugging Face model repo that holds the .keras files

# display name -> (file name in the repo, image size the model expects)
MODELS = {
    "VGG16 (transfer learning)": ("vgg16.keras", 224),
    "VGG19 (transfer learning)": ("vgg19.keras", 224),
    "Simple CNN (from scratch)": ("cnn.keras", 128),
}

st.set_page_config(page_title="Malaria Cell Detector", page_icon="🔬")

@st.cache_data(ttl=600)
def available_files():
    # which model files exist (locally or in the Hugging Face repo)
    found = set(os.listdir("models")) if os.path.isdir("models") else set()
    try:
        from huggingface_hub import list_repo_files
        found |= set(list_repo_files(HF_REPO))
    except Exception:
        pass
    return found

@st.cache_resource(max_entries=1, show_spinner="Loading the model (the first time takes a minute)...")
def load_model(filename):
    # max_entries=1: only one model stays in memory (the free server has little RAM)
    path = os.path.join("models", filename)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_REPO, filename=filename)
    return tf.keras.models.load_model(path, compile=False)

def predict(filename, size, img):
    x = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32)[None]
    return float(load_model(filename).predict(x, verbose=0)[0, 0])

st.title("🔬 Malaria Cell Detector")
st.write("Upload a picture of a single blood cell. A deep learning model estimates whether the cell "
         "is **parasitized** (infected) or **uninfected**.")
st.caption("For learning only. This is NOT a medical tool and must not be used for diagnosis. "
           "It only works on single-cell images like the Kaggle/NIH malaria dataset.")

avail = available_files()
choices = [name for name, (f, _) in MODELS.items() if f in avail] or [list(MODELS)[0]]
choice = st.selectbox("Model", choices)
compare = st.checkbox("Compare all available models", value=False) if len(choices) > 1 else False

img = None
tab_up, tab_ex = st.tabs(["Upload an image", "Try an example"])
with tab_up:
    up = st.file_uploader("Blood cell image", type=["png", "jpg", "jpeg"])
    if up is not None:
        img = Image.open(up)
with tab_ex:
    names = [os.path.basename(f) for f in sorted(glob.glob("examples/*"))]
    example = st.selectbox("Example image (the file name shows the true label)", ["(none)"] + names)
    if example != "(none)" and img is None:
        img = Image.open(os.path.join("examples", example))

if img is not None:
    st.image(img, width=224, caption="Input image")
    fname, size = MODELS[choice]
    p = predict(fname, size, img)
    st.subheader(choice)
    if p >= 0.5:
        st.error(f"Looks PARASITIZED (probability {p:.1%})")
    else:
        st.success(f"Looks UNINFECTED (probability {1 - p:.1%})")
    st.progress(p)
    st.caption(f"P(Parasitized) = {p:.3f}   |   P(Uninfected) = {1 - p:.3f}")

    if compare:
        rows = []
        with st.spinner("Running every model..."):
            for name in choices:
                f, s = MODELS[name]
                pp = predict(f, s, img)
                rows.append({"Model": name, "P(Parasitized)": round(pp, 3),
                             "Verdict": "Parasitized" if pp >= 0.5 else "Uninfected"})
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("If the models disagree, the image is a hard case. Treat the result with extra caution.")
