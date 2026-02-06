import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class BertFakeNewsModel:
    def __init__(self,model_name="distilbert-base-uncased"):
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer= AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        ).to(self.device)


    def tokenize(self,texts):
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
    
    def predict_proba(self,texts):
        self.model.eval()
        inputs = self.tokenize(texts)

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)

        return probs.cpu().numpy()

