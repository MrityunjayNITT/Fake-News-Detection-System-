import pandas as pd

# Load original datasets
real = pd.read_csv("data/True.csv")
fake = pd.read_csv("data/Fake.csv")

# Assign labels
real["labels"] = 0
fake["labels"] = 1

# Combine title + article text
real["content"] = (
    real["title"].fillna("").astype(str)
    + " "
    + real["text"].fillna("").astype(str)
)

fake["content"] = (
    fake["title"].fillna("").astype(str)
    + " "
    + fake["text"].fillna("").astype(str)
)

# Keep only required columns
real = real[["content", "labels"]]
fake = fake[["content", "labels"]]

# Combine
df = pd.concat([real, fake], ignore_index=True)

# Remove exact duplicate articles
before = len(df)

df = df.drop_duplicates(
    subset=["content"],
    keep="first"
).reset_index(drop=True)

after = len(df)

# Shuffle
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save
df.to_csv("data/news.csv", index=False)

print("Dataset prepared successfully.")
print("Before deduplication:", before)
print("After deduplication :", after)
print("Duplicates removed  :", before - after)
print("Final dataset size  :", len(df))

print("\nLabel distribution:")
print(df["labels"].value_counts())