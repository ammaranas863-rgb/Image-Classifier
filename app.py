import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(
    page_title="AI Image Classifier",
    page_icon="🖼️",
    layout="centered"
)

st.title("AI Image Classifier")
st.write("Upload an image and let AI identify what it contains.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

@st.cache_resource
def load_classifier():
    return pipeline(
        task="image-classification",
        model="google/vit-base-patch16-224"
    )

classifier = load_classifier()

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )
    

        with st.spinner("Analysing the image..."):
            predictions = classifier(image, top_k=3)

        st.subheader("Top Predictions")

        for prediction in predictions:
            label = prediction["label"]
            confidence = prediction["score"] * 100

            st.write(f"**{label}**")
            st.progress(float(prediction["score"]))
            st.caption(f"Confidence: {confidence:.2f}%")

    except Exception as error:
        st.error("The image could not be classified.")
        st.exception(error)

else:
    st.info("Upload a JPG or PNG image to begin.")