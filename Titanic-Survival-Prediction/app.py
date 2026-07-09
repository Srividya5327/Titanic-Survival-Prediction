"""Streamlit web application for Titanic Survival Prediction."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from predict import predict_survival

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="ship",
    layout="centered",
)

st.title("Titanic Survival Prediction")
st.markdown("Enter passenger details below to predict survival probability.")
st.divider()

with st.form("passenger_form"):
    col1, col2 = st.columns(2)

    with col1:
        pclass   = st.selectbox("Passenger Class", options=[1, 2, 3],
                                format_func=lambda x: f"Class {x}")
        sex      = st.selectbox("Sex", options=["male", "female"])
        age      = st.slider("Age", min_value=1, max_value=80, value=29)
        sibsp    = st.number_input("Siblings / Spouses Aboard", min_value=0, max_value=8, value=0)

    with col2:
        parch    = st.number_input("Parents / Children Aboard", min_value=0, max_value=6, value=0)
        fare     = st.number_input("Fare Paid", min_value=0.0, max_value=600.0,
                                   value=32.5, step=0.5)
        embarked = st.selectbox(
            "Port of Embarkation",
            options=["S", "C", "Q"],
            format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
        )

    submitted = st.form_submit_button("Predict Survival", use_container_width=True)

if submitted:
    try:
        result = predict_survival(pclass, sex, age, sibsp, parch, fare, embarked)

        st.divider()
        if result["survived"]:
            st.success("## Survived")
        else:
            st.error("## Did Not Survive")

        col_a, col_b = st.columns(2)
        col_a.metric("Confidence", f"{result['confidence']}%")
        col_b.metric("Model Used", result["model_used"])

        st.progress(int(result["confidence"]))

    except FileNotFoundError as e:
        st.warning(str(e))
        st.info("Run `python src/train_model.py` first to train and save the model.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Built with Streamlit | Scikit-learn | Titanic Dataset")
