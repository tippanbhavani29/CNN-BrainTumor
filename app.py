import streamlit as st
import numpy as np
import cv2
import joblib

from PIL import Image
from tensorflow.keras.models import load_model


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)


# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_assets():

    model = load_model(
        "models/brain_tumor_cnn.keras"
    )

    class_names = joblib.load(
        "models/class_names.pkl"
    )

    return model, class_names


model, class_names = load_assets()


# =====================================
# IMAGE PREPROCESSING
# =====================================

IMG_SIZE = 128


def preprocess_image(image):

    image = np.array(image)

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image.astype("float32") / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    return image


# =====================================
# UI
# =====================================

st.title("🧠 Brain Tumor Detection")

st.write(
    """
    Upload an MRI image and the CNN model will predict
    whether a brain tumor is present.
    """
)

st.divider()


uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# DISPLAY IMAGE
# =====================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    st.divider()

    if st.button("Predict"):

        with st.spinner("Analyzing MRI..."):

            processed_image = preprocess_image(
                image
            )

            prediction = model.predict(
                processed_image,
                verbose=0
            )

            probability = float(
                prediction[0][0]
            )

        st.subheader("Prediction Result")

        # =====================================
        # CLASSIFICATION
        # =====================================

        if probability > 0.5:

            predicted_class = "Tumor"

            confidence = probability

            st.error(
                "🔴 Tumor Detected"
            )

        else:

            predicted_class = "No Tumor"

            confidence = 1 - probability

            st.success(
                "🟢 No Tumor Detected"
            )

        # =====================================
        # METRICS
        # =====================================

        st.metric(
            "Prediction",
            predicted_class
        )

        st.metric(
            "Confidence",
            f"{confidence:.2%}"
        )

        st.progress(
            float(confidence)
        )

        # =====================================
        # RAW OUTPUT
        # =====================================

        with st.expander(
            "Model Output"
        ):

            st.write(
                f"Raw Sigmoid Output: {probability:.4f}"
            )

            st.write(
                """
                Values close to 1 indicate Tumor.
                Values close to 0 indicate No Tumor.
                """
            )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Built using TensorFlow, OpenCV and Streamlit"
)