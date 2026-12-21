import os
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Skin Cancer Detection (CNN)", page_icon="🩺", layout="centered")

MODEL_PATH = "skin_cancer_cnn.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Benign", "Malignant"]  # alphabetical order used in training; sigmoid output = P(malignant)


@st.cache_resource(show_spinner="Loading CNN model...")
def load_model():
    from tensorflow import keras  # imported here so the page loads quickly
    full = keras.models.load_model(MODEL_PATH)

    # Rebuild from the rescaling layer onward, so training-time random augmentation is skipped
    start = [layer.name for layer in full.layers].index("rescaling")
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = inputs
    for layer in full.layers[start:]:
        x = layer(x)
    return keras.Model(inputs, x)


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize to 224x224 RGB. Rescaling (1/255) is done inside the model, so we pass raw 0-255 pixels."""
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.asarray(image, dtype="float32"), axis=0)


st.title("🩺 Skin Cancer Detection using CNN")
st.write("Upload a photo of a skin lesion and a **Convolutional Neural Network (CNN)** will estimate whether it looks "
         "**benign** or **malignant**.")
st.warning("⚠️ **Educational project only.** This is not a medical device and does not give a diagnosis. "
           "If you are worried about a skin lesion, please see a qualified doctor or dermatologist.")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file `{MODEL_PATH}` was not found. Upload it to the same GitHub folder as app.py.")
    st.stop()

model = load_model()

st.sidebar.header("Settings")
threshold = st.sidebar.slider("Malignant decision threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Lower values catch more malignant cases (higher sensitivity) but give more false alarms.")
st.sidebar.markdown("**Model:** custom 4-block CNN  \n**Input:** 224 x 224 RGB image  \n**Output:** probability of malignant")

tab1, tab2 = st.tabs(["📷 Predict", "ℹ️ About"])

with tab1:
    source = st.radio("Image source", ["Upload a file", "Use camera"], horizontal=True)
    file = st.file_uploader("Choose a skin lesion image", type=["jpg", "jpeg", "png"]) if source == "Upload a file" \
        else st.camera_input("Take a photo")

    if file is not None:
        image = Image.open(file)
        st.image(image, caption="Input image", use_container_width=True)
        if st.button("Analyze image", type="primary"):
            with st.spinner("Analyzing..."):
                p_malignant = float(model.predict(preprocess(image), verbose=0)[0][0])
            label = CLASS_NAMES[int(p_malignant >= threshold)]
            confidence = p_malignant if label == "Malignant" else 1 - p_malignant
            if label == "Malignant":
                st.error(f"Prediction: **{label}** (confidence {confidence:.1%})")
            else:
                st.success(f"Prediction: **{label}** (confidence {confidence:.1%})")
            c1, c2 = st.columns(2)
            c1.metric("Probability benign", f"{1 - p_malignant:.1%}")
            c2.metric("Probability malignant", f"{p_malignant:.1%}")
            st.progress(min(max(p_malignant, 0.0), 1.0), text="Malignant probability")
            st.caption("This result is a statistical estimate from a small student model and can be wrong. "
                       "Always consult a medical professional.")

with tab2:
    st.markdown("""
**Problem:** Early detection of skin cancer improves treatment outcomes. This project trains a deep learning model to classify skin-lesion images.

**Model:** A CNN built with TensorFlow/Keras: data augmentation, four Conv-BatchNorm-ReLU-MaxPool blocks, global average pooling, a dense layer with dropout, and a sigmoid output.

**Dataset:** *Skin Cancer: Malignant vs. Benign* (Kaggle), about 3,300 labelled images.

**Limitations:** small dataset from one source, no clinical information, limited skin-tone diversity, and no external validation. Not for medical use.
""")
