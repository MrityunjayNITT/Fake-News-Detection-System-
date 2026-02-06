import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from models.tfidf_lr import TfidfLRModel

df = pd.read_csv("data/news.csv")

X=df["content"].astype(str)
y=df["labels"]

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

model=TfidfLRModel()
model.fit(X_train, y_train)

probs=model.predict_proba(X_test)
preds = probs.argmax(axis=1)

f1 = float(f1_score(y_test, preds))
print("F1-score:", round(f1, 4))

print(classification_report(y_test, preds))

model.save()

print("TF-IDF + Logistic Regression model saved successfully.")