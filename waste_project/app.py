import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("waste_model.h5")

# Class labels
classes = ["Organic", "Recyclable", "Hazardous"]

st.title("♻️ AI-Based Waste Segregation System")
st.write("Upload a waste image to classify its type")

uploaded_file = st.file_uploader("Choose an image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224,224))
    img = np.array(img) / 255.0
    img = np.reshape(img, (1,224,224,3))

    if st.button("Predict Waste Type"):
        prediction = model.predict(img)
        result = classes[np.argmax(prediction)]
        st.success(f"Predicted Waste Type: **{result}**")
