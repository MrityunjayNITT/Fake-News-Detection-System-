import pandas as pd
import torch
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


MODEL_PATH = "models/bert_fakenews"


# --------------------------------------------------
# 1. Select device
# --------------------------------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# 2. Load test data
# --------------------------------------------------

test_df = pd.read_csv("data/test.csv")

texts = test_df["content"].astype(str).tolist()
labels = test_df["labels"].to_numpy()

print("Test samples:", len(texts))


# --------------------------------------------------
# 3. Load tokenizer and trained BERT
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()


# --------------------------------------------------
# 4. Generate predictions
# --------------------------------------------------

batch_size = 16

all_probabilities = []
all_predictions = []


for i in range(0, len(texts), batch_size):

    batch_texts = texts[i:i + batch_size]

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

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

    all_probabilities.extend(
        probabilities.cpu().numpy()
    )

    all_predictions.extend(
        predictions.cpu().numpy()
    )


all_probabilities = np.array(all_probabilities)
all_predictions = np.array(all_predictions)


# --------------------------------------------------
# 5. Evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(
    labels,
    all_predictions
)

precision = precision_score(
    labels,
    all_predictions,
    pos_label=1
)

recall = recall_score(
    labels,
    all_predictions,
    pos_label=1
)

f1 = f1_score(
    labels,
    all_predictions,
    pos_label=1
)

roc_auc = roc_auc_score(
    labels,
    all_probabilities[:, 1]
)


# --------------------------------------------------
# 6. Print results
# --------------------------------------------------

print("\n" + "=" * 50)
print("DISTILBERT EVALUATION")
print("=" * 50)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        labels,
        all_predictions,
        target_names=["Real", "Fake"]
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        labels,
        all_predictions
    )
)