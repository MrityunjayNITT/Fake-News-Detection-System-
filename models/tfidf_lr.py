import pandas as pd 
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

class TfidfLRModel:
    def __init__(self):
        self.vectorizer=TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            ngram_range=(1,2)
            )
        
        self.model=LogisticRegression(max_iter=1000)

    def fit(self,texts,labels):
        X=self.vectorizer.fit_transform(texts)
        self.model.fit(X,labels)

    def predict_proba(self, texts):
        X = self.vectorizer.transform(texts)
        return self.model.predict_proba(X)

    def save(self, path="models/tfidf_lr.pkl"):
        joblib.dump((self.vectorizer, self.model), path)

    def load(self, path="models/tfidf_lr.pkl"):
        self.vectorizer, self.model = joblib.load(path)


    