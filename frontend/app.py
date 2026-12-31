"""
Web page where the user uploads an image, or picks an example, and sees if it shows a cat or a dog.

Example:
    streamlit run app.py
"""
import os
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, ImageOps

# Address of the backend. In the cloud, it is set with an environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Example images, for users who don't have a photo to upload
DOCS_FOLDER = Path(__file__).parent.parent / "docs"
EXAMPLES = {
    "Cat": "cat.jpg",
    "Dog": "dog1.jpeg",
    "Poster": "dog_poster.jpeg",
    "Wild": "wild_dog.jpg",
    "Horse": "horse.jpeg",
    "Tree": "tree.jpeg",
    "Hot dog": "hotdog.jpg",
}

st.title("Is it a Dog or a Cat?")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

# Streamlit runs the whole script again after every action, so file is None until the user uploads an image
image = file.getvalue() if file is not None else None

st.write("No photo? Try one of these:")
with st.container(horizontal=True):
    for name, file_name in EXAMPLES.items():
        path = DOCS_FOLDER / file_name
        with st.container(width=77):
            st.image(ImageOps.fit(Image.open(path), (200, 200)))   # square, so that all the buttons are aligned
            # button() is True only right after the click
            if st.button(name, width="stretch"):
                image = path.read_bytes()

if image is not None:
    try:
        # The timeout is long, because the backend may need some time to start in the cloud
        with st.spinner("Please wait, the server may need some seconds to wake up...", show_time=True):
            response = requests.post(f"{BACKEND_URL}/predict", files={"file": image}, timeout=60)
        result = response.json()
    except requests.RequestException:
        st.error("The backend is not available. Please try again later.")
        st.stop()

    if response.ok:
        if result["prediction"] == "Outlier":
            st.warning("This doesn't look like a dog or a cat.")
        else:
            st.success(f"It's a {result['prediction']}! (confidence: {result['confidence']:.1%})")
        st.image(image)
    else:
        # The backend explains what is wrong with the image
        st.error(result["detail"])
