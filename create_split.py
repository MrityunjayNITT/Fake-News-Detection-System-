import pandas as pd
from sklearn.model_selection import train_test_split

# Load the prepared dataset
df = pd.read_csv("data/news.csv")

# Features and labels
X = df["content"].astype(str)
y = df["labels"]

# Create one fixed split for the entire project
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save the split
train_df = pd.DataFrame({
    "content": X_train,
    "labels": y_train
})

test_df = pd.DataFrame({
    "content": X_test,
    "labels": y_test
})

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("Dataset split created successfully.")
print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))
print("\nTraining label distribution:")
print(train_df["labels"].value_counts())
print("\nTesting label distribution:")
print(test_df["labels"].value_counts())