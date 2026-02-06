import pandas as pd

real=pd.read_csv("data/True.csv")
fake=pd.read_csv("data/Fake.csv")

real['labels']=0
fake['labels']=1

real["content"] = real["title"].astype(str) + " " + real["text"].astype(str)
fake["content"] = fake["title"].astype(str) + " " + fake["text"].astype(str)


df = pd.concat([real, fake], axis=0)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Keep only required columns
df = df[["content", "labels"]]

# Save final dataset
df.to_csv("data/news.csv", index=False)

print("Dataset prepared:", df.shape)