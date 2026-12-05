import os, glob
import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

MODELS = {"VGG16": ("models/vgg16.keras", 224),
          "VGG19": ("models/vgg19.keras", 224),
          "Simple CNN": ("models/cnn.keras", 128)}
AVAILABLE = {k: v for k, v in MODELS.items() if os.path.exists(v[0])}
_cache = {}

def get_model(name):
    if name not in _cache:
        _cache[name] = tf.keras.models.load_model(AVAILABLE[name][0])
    return _cache[name]

def predict(img, choice):
    if img is None:
        return {"Parasitized": 0.0, "Uninfected": 0.0}
    size = AVAILABLE[choice][1]
    x = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32)[None]
    p = float(get_model(choice).predict(x, verbose=0)[0, 0])
    return {"Parasitized": p, "Uninfected": 1.0 - p}

names = list(AVAILABLE)
examples = [[p, names[0]] for p in sorted(glob.glob("examples/*"))]

demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="pil", label="Blood cell image"),
            gr.Dropdown(names, value=names[0], label="Model")],
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    examples=examples,
    title="Malaria Cell Detector",
    description=("Upload a picture of a single blood cell. The model estimates whether it is "
                 "parasitized (infected) or uninfected. For learning only: this is NOT a medical "
                 "tool and must not be used for diagnosis. It only works on single-cell images "
                 "like the Kaggle/NIH malaria dataset."),
)

if __name__ == "__main__":
    demo.launch()
