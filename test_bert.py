from models.bert import BertFakeNewsModel

bert = BertFakeNewsModel(model_name="models/bert_fakenews")

text="Breaking: shocking claims revealed by anonymous sources"

probs=bert.predict_proba([text])
fake_prob = probs[0][1]

print("BERT Fake Probability:", round(float(fake_prob), 3))