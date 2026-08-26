import pandas as pd
import numpy as np
import torch
import joblib

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# Configuration
# ============================================================

TEST_PATH = "data/test.csv"
BERT_PATH = "models/bert_fakenews"

TFIDF_WEIGHT = 0.4
BERT_WEIGHT = 0.6

BATCH_SIZE = 16


# ============================================================
# Device
# ============================================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# ============================================================
# Load test data
# ============================================================

test_df = pd.read_csv(TEST_PATH)

texts = test_df["content"].astype(str).tolist()
y_true = test_df["labels"].to_numpy()

print("Test samples:", len(test_df))


# ============================================================
# 1. TF-IDF + Logistic Regression
# ============================================================

vectorizer, lr_model = joblib.load(
    "models/tfidf_lr.pkl"
)

X_test_tfidf = vectorizer.transform(texts)

tfidf_probabilities = lr_model.predict_proba(
    X_test_tfidf
)

tfidf_fake_prob = tfidf_probabilities[:, 1]

tfidf_predictions = (
    tfidf_fake_prob >= 0.5
).astype(int)


# ============================================================
# 2. DistilBERT
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    BERT_PATH
)

bert_model = AutoModelForSequenceClassification.from_pretrained(
    BERT_PATH
)

bert_model.to(device)
bert_model.eval()


bert_fake_probabilities = []


for start in range(0, len(texts), BATCH_SIZE):

    batch_texts = texts[start:start + BATCH_SIZE]

    inputs = tokenizer(
        batch_texts,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = bert_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    bert_fake_probabilities.extend(
        probabilities[:, 1]
        .cpu()
        .numpy()
        .tolist()
    )


bert_fake_prob = np.array(
    bert_fake_probabilities
)

bert_predictions = (
    bert_fake_prob >= 0.5
).astype(int)


# ============================================================
# 3. Weighted Ensemble
# ============================================================

ensemble_fake_prob = (
    TFIDF_WEIGHT * tfidf_fake_prob
    + BERT_WEIGHT * bert_fake_prob
)

ensemble_predictions = (
    ensemble_fake_prob >= 0.5
).astype(int)


# ============================================================
# Evaluation function
# ============================================================

def evaluate_model(name, predictions, probabilities):

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        pos_label=1
    )

    recall = recall_score(
        y_true,
        predictions,
        pos_label=1
    )

    f1 = f1_score(
        y_true,
        predictions,
        pos_label=1
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            target_names=["Real", "Fake"]
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            predictions
        )
    )

    return {
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }


# ============================================================
# Evaluate all models
# ============================================================

results = []

results.append(
    evaluate_model(
        "TF-IDF + Logistic Regression",
        tfidf_predictions,
        tfidf_fake_prob
    )
)

results.append(
    evaluate_model(
        "DistilBERT",
        bert_predictions,
        bert_fake_prob
    )
)

results.append(
    evaluate_model(
        "Weighted Ensemble",
        ensemble_predictions,
        ensemble_fake_prob
    )
)


# ============================================================
# Final comparison
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]
    ].to_string(index=False)
)