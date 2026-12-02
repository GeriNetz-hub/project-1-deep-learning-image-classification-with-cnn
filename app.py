"""The web app: pick a model, upload pictures, and see the class it finds, with probabilities."""
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from project_tools import CLASS_NAMES

MODELS = Path(__file__).parent / "models"
CHOICES = {
    "EfficientNetB0 (my best model, 95.90 % test accuracy)": "efficientnet_cifar10.keras",
    "My own CNN (88.53 % test accuracy)": "cnn_cifar10.keras",
}


@st.cache_resource
def get_model(file_name):
    """Load a trained model once and keep it in memory."""
    return keras.models.load_model(MODELS / file_name, compile=False)


def prepare_picture(uploaded_file, divide_by_255):
    """Turn an uploaded picture into the 32 x 32 format the models were trained on."""
    picture = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    small = ImageOps.fit(picture, (32, 32))
    pixels = np.asarray(small).astype("float32")
    if divide_by_255:
        pixels = pixels / 255
    cnn_view = small.resize((160, 160), Image.Resampling.NEAREST)
    return picture, cnn_view, pixels.reshape(1, 32, 32, 3)


st.title("CIFAR-10 picture classifier")
st.write("Upload one or more pictures. The model says which of the 10 classes it sees, "
         "with the probability for every class.")
st.caption("Classes: " + ", ".join(CLASS_NAMES))

choice = st.radio("Model", list(CHOICES))
model = get_model(CHOICES[choice])
divide_by_255 = CHOICES[choice] == "cnn_cifar10.keras"

uploaded_files = st.file_uploader("Choose pictures", type=["png", "jpg", "jpeg"],
                                  accept_multiple_files=True)

for uploaded_file in uploaded_files:
    picture, cnn_view, pixels = prepare_picture(uploaded_file, divide_by_255)
    probabilities = model.predict(pixels, verbose=0)[0]
    best = int(np.argmax(probabilities))
    best_percent = round(float(probabilities[best]) * 100, 1)

    table = pd.DataFrame({"class": CLASS_NAMES,
                          "probability (%)": (probabilities * 100).round(1)})
    table = table.sort_values("probability (%)", ascending=False)

    left, middle, right = st.columns([1, 1, 2])
    with left:
        st.image(picture, caption=uploaded_file.name, width=160)
    with middle:
        st.image(cnn_view, caption="What the model sees (32 x 32)", width=160)
    with right:
        st.subheader(f"{CLASS_NAMES[best]} ({best_percent} %)")
        st.dataframe(table, hide_index=True)
    st.divider()