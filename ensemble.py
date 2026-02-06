from models.tfidf_lr import TfidfLRModel
from models.bert import BertFakeNewsModel

class FakeNewsEnsemble:
    def __init__(
            self,
            tfidf_weight=0.4,
            bert_weight=0.6
    ):
        self.tfidf_weight=tfidf_weight
        self.bert_weight=bert_weight

        self.tfidf_model=TfidfLRModel()
        self.tfidf_model.load()

        self.bert_model = BertFakeNewsModel(
            model_name="models/bert_fakenews"
        )

    def predict(self,text):
        tfidf_prob=self.tfidf_model.predict_proba([text])[0][1]
        bert_prob=self.bert_model.predict_proba([text])[0][1]
        final_prob = (
            self.tfidf_weight * tfidf_prob +
            self.bert_weight * bert_prob
        )

        label = "Fake" if final_prob >= 0.5 else "Real"
        confidence = round(float(final_prob) * 100, 2)

        return {
            "label": label,
            "confidence": confidence,
            "tfidf_prob": round(float(tfidf_prob), 3),
            "bert_prob": round(float(bert_prob), 2)
        }
