"""
Web page where the user uploads an image and sees if it shows a cat or a dog.

Example:
    streamlit run app.py
"""
import os

import requests
import streamlit as st

# Address of the backend. In the cloud, it is set with an environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("Is it a Dog or a Cat?")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

# Streamlit runs the whole script again after every action, so file is None until the user uploads an image
if file is not None:
    try:
        # The timeout is long, because the backend may need some time to start in the cloud
        response = requests.post(f"{BACKEND_URL}/predict", files={"file": file.getvalue()}, timeout=60)
        result = response.json()
    except requests.RequestException:
        st.error("The backend is not available. Please try again later.")
        st.stop()

    if response.ok:
        st.image(file)
        if result["prediction"] == "Outlier":
            st.warning("This doesn't look like a dog or a cat.")
        else:
            st.success(f"It's a {result['prediction']}! (confidence: {result['confidence']:.1%})")
    else:
        # The backend explains what is wrong with the image
        st.error(result["detail"])
