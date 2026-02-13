import streamlit as st
import joblib
import torch
import re
import numpy as np

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

# =========================
# PAGE CONFIG (MUST BE FIRST)
# =========================
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analysis")
st.write("Predict **Positive / Neutral / Negative** sentiment using multiple models")

# =========================
# TEXT CLEANING (FOR LR & SVM)
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

# =========================
# LOAD LR, SVM, VECTORIZER
# =========================
@st.cache_resource
def load_ml_models():
    lr = joblib.load("lr_model.pkl")
    svm = joblib.load("svm_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return lr, svm, vectorizer

lr_model, svm_model, vectorizer = load_ml_models()

# =========================
# LOAD DISTILBERT
# =========================
@st.cache_resource
def load_bert():
    tokenizer = DistilBertTokenizerFast.from_pretrained("final_model")
    model = DistilBertForSequenceClassification.from_pretrained("final_model")
    model.eval()
    return tokenizer, model

bert_tokenizer, bert_model = load_bert()

# =========================
# LABEL MAP (ONLY FOR BERT)
# =========================
bert_label_map = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# =========================
# MODEL SELECTION
# =========================
model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["Logistic Regression", "SVM", "DistilBERT"]
)

# =========================
# USER INPUT
# =========================
user_input = st.text_area(
    "Enter your review:",
    height=150,
    placeholder="Type your review here..."
)

# =========================
# PREDICTION
# =========================
if st.button("🔍 Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:

        # ---------- LOGISTIC REGRESSION / SVM ----------
        if model_choice in ["Logistic Regression", "SVM"]:
            cleaned_text = clean_text(user_input)
            text_vec = vectorizer.transform([cleaned_text])

            if model_choice == "Logistic Regression":
                sentiment = lr_model.predict(text_vec)[0]
            else:
                sentiment = svm_model.predict(text_vec)[0]

            # Ensure proper capitalization
            sentiment = sentiment.capitalize()

        # ---------- DISTILBERT ----------
        else:
            inputs = bert_tokenizer(
                user_input,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            with torch.no_grad():
                outputs = bert_model(**inputs)
                pred = torch.argmax(outputs.logits, dim=1).item()

            sentiment = bert_label_map[pred]

        # =========================
        # DISPLAY RESULT
        # =========================
        if sentiment == "Positive":
            st.success(f"😊 Sentiment: **{sentiment}**")
        elif sentiment == "Neutral":
            st.info(f"😐 Sentiment: **{sentiment}**")
        else:
            st.error(f"😠 Sentiment: **{sentiment}**")
