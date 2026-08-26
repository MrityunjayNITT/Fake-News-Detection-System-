import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from dotenv import load_dotenv
from lime.lime_text import LimeTextExplainer

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from news_fetcher import fetch_live_news


# ============================================================
# Configuration
# ============================================================

load_dotenv()

BERT_PATH = "models/bert_fakenews"

TFIDF_WEIGHT = 0.4
BERT_WEIGHT = 0.6

BATCH_SIZE = 16


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide"
)


# ============================================================
# Device
# ============================================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ============================================================
# Load models
# ============================================================

@st.cache_resource
def load_models():

    vectorizer, lr_model = joblib.load(
        "models/tfidf_lr.pkl"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_PATH
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        BERT_PATH
    )

    bert_model.to(DEVICE)
    bert_model.eval()

    return (
        vectorizer,
        lr_model,
        tokenizer,
        bert_model
    )


vectorizer, lr_model, tokenizer, bert_model = load_models()


# ============================================================
# Model prediction
# ============================================================

def predict_bert(texts):

    probabilities = []

    for start in range(
        0,
        len(texts),
        BATCH_SIZE
    ):

        batch = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=256,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = bert_model(**inputs)

            probs = torch.softmax(
                outputs.logits,
                dim=1
            )

        probabilities.extend(
            probs[:, 1]
            .cpu()
            .numpy()
            .tolist()
        )

    return np.array(probabilities)


def predict_ensemble(texts):

    # ----------------------------------------
    # TF-IDF + Logistic Regression
    # ----------------------------------------

    X = vectorizer.transform(texts)

    tfidf_prob = lr_model.predict_proba(X)[:, 1]

    # ----------------------------------------
    # BERT
    # ----------------------------------------

    bert_prob = predict_bert(texts)

    # ----------------------------------------
    # Weighted ensemble
    # ----------------------------------------

    ensemble_prob = (
        TFIDF_WEIGHT * tfidf_prob
        + BERT_WEIGHT * bert_prob
    )

    return tfidf_prob, bert_prob, ensemble_prob


# ============================================================
# Label + confidence
# ============================================================

def get_prediction(probability):

    # Fake
    if probability >= 0.70:

        return "Fake", probability

    # Real
    elif probability <= 0.30:

        return "Real", 1 - probability

    # Uncertain
    else:

        return "Uncertain", 1 - abs(probability - 0.5) * 2


# ============================================================
# LIME
# ============================================================

lime_explainer = LimeTextExplainer(
    class_names=["Real", "Fake"]
)


def lime_predict(texts):

    """
    LIME calls this function with many perturbed
    versions of the original article.
    """

    _, _, ensemble_prob = predict_ensemble(texts)

    real_prob = 1 - ensemble_prob

    return np.column_stack(
        (real_prob, ensemble_prob)
    )


def explain_prediction(text):

    explanation = lime_explainer.explain_instance(
        text,
        lime_predict,
        labels=[0, 1],
        num_features=10,
        num_samples=100
    )

    predicted_probability = predict_ensemble([text])[2][0]

    predicted_class = 1 if predicted_probability >= 0.5 else 0

    return explanation.as_list(
        label=predicted_class
    )


# ============================================================
# UI
# ============================================================

st.title("📰 Fake News Detector")

st.markdown(
    """
Detect potentially fake news using a hybrid NLP system
combining **TF-IDF + Logistic Regression** and
**DistilBERT**.
"""
)

st.caption(
    f"Running inference on: {DEVICE}"
)


# ============================================================
# Tabs
# ============================================================

tab1, tab2 = st.tabs(
    [
        "📝 Analyze Article",
        "🌐 Live News"
    ]
)


# ============================================================
# Tab 1 — Manual article
# ============================================================

with tab1:

    st.subheader("Enter a news article")

    article_text = st.text_area(
        "News content",
        height=250,
        placeholder="Paste the title and article text here..."
    )

    analyze_button = st.button(
        "Analyze Article",
        type="primary"
    )

    if analyze_button:

        if not article_text.strip():

            st.warning(
                "Please enter some news text first."
            )

        else:

            with st.spinner(
                "Analyzing article..."
            ):

                tfidf_prob, bert_prob, ensemble_prob = (
                    predict_ensemble([article_text])
                )

                tfidf_prob = float(tfidf_prob[0])
                bert_prob = float(bert_prob[0])
                ensemble_prob = float(ensemble_prob[0])

            label, confidence = get_prediction(
                ensemble_prob
            )

            st.divider()

            # ----------------------------------------
            # Main prediction
            # ----------------------------------------

            if label == "Fake":

                st.error(
                    f"🔴 {label} News"
                )

            elif label == "Real":

                st.success(
                    f"🟢 {label} News"
                )

            else:

                st.warning(
                    f"🟡 {label}"
                )

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

            # ----------------------------------------
            # Model probabilities
            # ----------------------------------------

            st.subheader("Model Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "TF-IDF + LR",
                    f"{tfidf_prob * 100:.2f}% Fake"
                )

            with col2:

                st.metric(
                    "DistilBERT",
                    f"{bert_prob * 100:.2f}% Fake"
                )

            with col3:

                st.metric(
                    "Ensemble",
                    f"{ensemble_prob * 100:.2f}% Fake"
                )

            # ----------------------------------------
            # Explanation
            # ----------------------------------------

            st.subheader(
                "🔍 Why did the model make this prediction?"
            )

            with st.spinner(
                "Generating explanation..."
            ):

                explanation = explain_prediction(
                    article_text
                )

            explanation_df = pd.DataFrame(
                explanation,
                columns=[
                    "Word",
                    "Influence"
                ]
            )

            st.dataframe(
                explanation_df,
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# Tab 2 — Live news
# ============================================================

with tab2:

    st.subheader("Fetch Live News")

    query = st.text_input(
        "Search topic",
        placeholder="e.g. India, technology, elections..."
    )

    article_count = st.slider(
        "Number of articles",
        min_value=1,
        max_value=10,
        value=5
    )

    fetch_button = st.button(
        "Fetch Latest News",
        type="primary"
    )

    if fetch_button:

        if not query.strip():

            st.warning(
                "Enter a topic to search."
            )

        else:

            api_key = os.getenv(
                "NEWS_API_KEY"
            )

            if not api_key:

                st.error(
                    "NEWS_API_KEY is not configured."
                )

            else:

                with st.spinner(
                    "Fetching latest news..."
                ):

                    try:

                        articles = fetch_live_news(
                            query=query,
                            page_size=article_count
                        )

                    except Exception as error:

                        st.error(
                            f"Unable to fetch news: {error}"
                        )

                        articles = []

                if not articles:

                    st.info(
                        "No articles were returned."
                    )

                else:

                    st.success(
                        f"Fetched {len(articles)} articles."
                    )

                    for index, article in enumerate(
                        articles,
                        start=1
                    ):

                        text = article["text"]

                        tfidf_prob, bert_prob, ensemble_prob = (
                            predict_ensemble([text])
                        )

                        ensemble_prob = float(
                            ensemble_prob[0]
                        )

                        label, confidence = get_prediction(
                            ensemble_prob
                        )

                        with st.expander(
                            f"{index}. {article['source']}"
                        ):

                            st.write(text)

                            col1, col2, col3 = st.columns(3)

                            with col1:

                                st.metric(
                                    "Prediction",
                                    label
                                )

                            with col2:

                                st.metric(
                                    "Confidence",
                                    f"{confidence * 100:.2f}%"
                                )

                            with col3:

                                st.metric(
                                    "Fake Probability",
                                    f"{ensemble_prob * 100:.2f}%"
                                )