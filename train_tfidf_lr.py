import pandas as pd
from sklearn.metrics import classification_report, f1_score
from models.tfidf_lr import TfidfLRModel

# Load the fixed train/test split
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

X_train = train_df["content"].astype(str)
y_train = train_df["labels"]

X_test = test_df["content"].astype(str)
y_test = test_df["labels"]

# Train model
model = TfidfLRModel()
model.fit(X_train, y_train)

# Predict
probs = model.predict_proba(X_test)
preds = probs.argmax(axis=1)

# Evaluate
f1 = float(f1_score(y_test, preds))

print("TF-IDF + Logistic Regression")
print("----------------------------")
print(f"F1-score: {f1:.4f}")
print()
print(classification_report(y_test, preds))

# Save newly trained model
model.save()

print("TF-IDF + Logistic Regression model saved successfully.")