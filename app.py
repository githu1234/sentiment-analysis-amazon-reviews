from pathlib import Path

import joblib
import streamlit as st

from modeling import sentiment_category


st.title("Sentiment Analysis on Amazon Reviews")
review = st.text_area("Enter a review")


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("rating_model.joblib")
    return joblib.load(model_path)


if st.button("Predict", disabled=not review.strip()):
    rating = int(load_model().predict([review])[0])
    st.write(f"Predicted rating: {rating}/5")
    st.write(f"Predicted sentiment category: {sentiment_category(rating)}")
