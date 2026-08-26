from lime.lime_text import LimeTextExplainer
from models.tfidf_lr import TfidfLRModel


class FakeNewsExplainer:

    def __init__(self):
        self.model = TfidfLRModel()
        self.model.load()

        self.explainer = LimeTextExplainer(
            class_names=["Real", "Fake"]
        )

    def predict_probability(self, texts):
        return self.model.predict_proba(texts)

    def explain(self, text):
        explanation = self.explainer.explain_instance(
            text,
            self.predict_probability,
            num_features=10
        )

        return explanation