import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

CLASS_NAMES = ["Parasitized", "Uninfected"]   # training ke label order ke mutabiq
model = tf.keras.models.load_model("vgg16.keras", compile=False)
h, w = model.input_shape[1:3]

def predict(img):
    if img is None:
        return {}
    x = np.asarray(img.convert("RGB").resize((w, h)), dtype=np.float32) / 255.0
    out = model(np.expand_dims(x, 0), training=False).numpy()[0]
    probs = [1 - float(out[0]), float(out[0])] if out.shape[-1] == 1 else [float(p) for p in out]
    return {n: p for n, p in zip(CLASS_NAMES, probs)}

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Blood cell image"),
    outputs=gr.Label(num_top_classes=2),
    title="Malaria Cell Detector",
    description="Research/educational use only, not a diagnostic tool.",
).launch()
