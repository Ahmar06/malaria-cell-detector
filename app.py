import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image
import os

CLASS_NAMES = ["Parasitized", "Uninfected"]   # training ke label order ke mutabiq


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "vgg16.keras")

print("Model exists:", os.path.exists(MODEL_PATH))
print("Model path:", MODEL_PATH)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)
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


print("Model exists:", os.path.exists(MODEL_PATH))

if os.path.exists(MODEL_PATH):
    print("File size:", os.path.getsize(MODEL_PATH))
    with open(MODEL_PATH, "rb") as f:
        print("File header:", f.read(100))
