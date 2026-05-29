import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Brain Tumor MRI Classifier",
    page_icon="🧠",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_tumor_model.keras")

model = load_model()

class_names = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

st.title("🧠 Brain Tumor MRI Classification")

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    if st.button("Predict Tumor Type"):

        with st.spinner("Analyzing MRI image..."):

            img = image.resize((224, 224))

            img_array = np.array(img)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(
                img_array,
                verbose=0
            )

            predicted_index = np.argmax(prediction)

            confidence = float(
                np.max(prediction) * 100
            )

            predicted_class = class_names[
                predicted_index
            ]

        st.success(
            f"Predicted Tumor Type: {predicted_class}"
        )

        st.info(
            f"Confidence Score: {confidence:.2f}%"
        )

