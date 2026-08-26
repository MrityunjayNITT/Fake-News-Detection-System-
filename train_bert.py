import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "distilbert-base-uncased"

# --------------------------------------------------
# 1. Select device
# --------------------------------------------------

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Using device: {device}")


# --------------------------------------------------
# 2. Load the SAME train/test split used by TF-IDF
# --------------------------------------------------

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print(f"Training samples: {len(train_df)}")
print(f"Testing samples: {len(test_df)}")


# --------------------------------------------------
# 3. Convert pandas → Hugging Face Dataset
# --------------------------------------------------

train_dataset = Dataset.from_pandas(
    train_df[["content", "labels"]],
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    test_df[["content", "labels"]],
    preserve_index=False
)


# --------------------------------------------------
# 4. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# --------------------------------------------------
# 5. Tokenization
# --------------------------------------------------

def tokenize_function(batch):
    return tokenizer(
        batch["content"],
        truncation=True,
        padding="max_length",
        max_length=256
    )


train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)


# --------------------------------------------------
# 6. Load pretrained DistilBERT
# --------------------------------------------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)


# --------------------------------------------------
# 7. Training configuration
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir="bert_output",
    num_train_epochs=2,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_steps=100,
    save_strategy="epoch",
    report_to="none",
    
)

# --------------------------------------------------
# 8. Trainer
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    processing_class=tokenizer
)


# --------------------------------------------------
# 9. Train
# --------------------------------------------------

trainer.train()


# --------------------------------------------------
# 10. Save model + tokenizer
# --------------------------------------------------

trainer.save_model("models/bert_fakenews")
tokenizer.save_pretrained("models/bert_fakenews")

print("\nBERT training completed successfully.")
print("Model saved to: models/bert_fakenews")