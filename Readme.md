# Fake News Detection System

An end-to-end NLP system for detecting potentially fake news using a hybrid machine-learning pipeline combining **TF-IDF + Logistic Regression** and **DistilBERT**, with weighted ensemble predictions, confidence scoring, LIME-based explainability, real-time news ingestion through NewsAPI, and a Streamlit web application.

## Features

* **TF-IDF + Logistic Regression** baseline for fast lexical classification
* **DistilBERT** fine-tuned for contextual fake-news classification
* **Weighted ensemble** combining TF-IDF and DistilBERT probabilities
* **Confidence-aware predictions**
* **Uncertain** category for borderline predictions
* **LIME explainability** for prediction-level word importance
* **Live news ingestion** using NewsAPI
* **Streamlit web application** for interactive inference
* Separate training and evaluation pipelines
* Deduplication and fixed train/test splitting to reduce evaluation leakage

## Architecture

```text
                         ┌──────────────────┐
                         │    NewsAPI       │
                         └────────┬─────────┘
                                  │
                                  ▼
                           News Article Text
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
                    ▼                           ▼
          TF-IDF + Logistic Regression      DistilBERT
                    │                           │
                    ▼                           ▼
               P(Fake)                     P(Fake)
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                         Weighted Ensemble
                                  │
                                  ▼
                        Final Probability
                                  │
                         ┌────────┴────────┐
                         ▼                 ▼
                    Fake / Real       Confidence
                                          │
                                          ▼
                                  LIME Explanation
                                          │
                                          ▼
                                  Streamlit UI
```

## Dataset

The project uses the **Fake and Real News Dataset**, containing separate real and fake news files.

The preprocessing pipeline:

1. Load `True.csv` and `Fake.csv`
2. Assign labels:

   * `0` → Real
   * `1` → Fake
3. Combine article title and body into a single `content` field
4. Remove exact duplicate articles
5. Shuffle the data deterministically
6. Create a fixed stratified train/test split

The dataset itself is intentionally **not included in the Git repository**.

## Machine Learning Models

### TF-IDF + Logistic Regression

TF-IDF converts article text into numerical lexical features using unigram and bigram representations. Logistic Regression then learns the relationship between those features and the real/fake labels.

This model provides:

* Fast training and inference
* Strong performance on sparse text features
* Interpretable lexical signals
* Probabilistic output for ensemble prediction

### DistilBERT

A pretrained `distilbert-base-uncased` model is fine-tuned on the labeled fake-news dataset.

DistilBERT provides contextual understanding that is difficult to capture using traditional bag-of-words approaches.

## Ensemble

The system combines the fake-news probabilities of both models:

```text
Final P(Fake)
=
0.4 × TF-IDF Probability
+
0.6 × DistilBERT Probability
```

The weights are configurable and can be optimized further using a validation set.

## Confidence

The application does not force every prediction into a binary decision.

Current decision logic:

```text
P(Fake) >= 0.70   → Fake
P(Fake) <= 0.30   → Real
Otherwise        → Uncertain
```

This reduces the risk of presenting borderline predictions as definitive conclusions.

## Explainability

LIME is used to provide local explanations for individual predictions.

The application identifies words that influenced a prediction and presents their relative influence to the user.

This helps answer:

> "Why did the model classify this article this way?"

## Real-Time News

The Streamlit application can fetch current news articles through **NewsAPI**.

The live pipeline is:

```text
NewsAPI
   ↓
Article
   ↓
TF-IDF + LR
   +
DistilBERT
   ↓
Ensemble
   ↓
Prediction + Confidence
```

API credentials are stored in environment variables and are not committed to Git.

## Evaluation

The models are evaluated using a common held-out test set containing no exact duplicate articles across train and test partitions.

Metrics include:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

The evaluation scripts compare:

1. TF-IDF + Logistic Regression
2. DistilBERT
3. Weighted Ensemble

### Important limitation

Very high performance on a benchmark dataset does **not** imply equivalent performance on arbitrary real-world news.

The benchmark dataset can contain source-, topic-, stylistic-, and temporal-specific patterns that may make classification easier than genuine fact verification. Therefore, benchmark performance should not be interpreted as a guarantee that the system can determine whether any real-world claim is factually true.

## Project Structure

```text
Fake_news/
│
├── app.py
├── news_fetcher.py
├── prepare_dataset.py
├── create_split.py
├── train_tfidf_lr.py
├── train_bert.py
├── evaluate_bert.py
├── evaluate_all.py
├── ensemble.py
├── explainability.py
│
├── models/
│   ├── bert.py
│   └── tfidf_lr.py
│
├── test_bert.py
├── test_explainability.py
├── test_news_fetcher.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Large local artifacts are excluded from Git:

```text
.env
data/
models/bert_fakenews/
models/*.pkl
bert_output/
```

## Installation

Create and activate a Python virtual environment, then install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Environment Variables

Create a local `.env` file:

```env
NEWS_API_KEY=your_newsapi_key
```

Never commit `.env` to GitHub.

## Prepare the Dataset

Place the original dataset files in:

```text
data/
├── True.csv
└── Fake.csv
```

Then run:

```bash
python3 prepare_dataset.py
python3 create_split.py
```

## Train TF-IDF + Logistic Regression

```bash
python3 train_tfidf_lr.py
```

## Train DistilBERT

```bash
python3 train_bert.py
```

The fine-tuned model is saved locally under:

```text
models/bert_fakenews/
```

## Evaluate Models

Evaluate DistilBERT:

```bash
python3 evaluate_bert.py
```

Evaluate all models and the ensemble:

```bash
python3 evaluate_all.py
```

## Run the Web Application

```bash
python3 -m streamlit run app.py
```

The application supports:

* Manual article analysis
* Live news search
* TF-IDF model probability
* DistilBERT probability
* Ensemble prediction
* Confidence score
* LIME explanation

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* Accelerate
* LIME
* NewsAPI
* python-dotenv
* Streamlit

## Future Improvements

* Temporal / out-of-distribution evaluation
* Near-duplicate detection
* Confidence calibration
* Optimized ensemble weights using validation data
* Source-aware evaluation
* Model hosting through Hugging Face Hub
* Production API layer using FastAPI
* Monitoring and model-drift analysis

## Disclaimer

This system is a machine-learning classification prototype, not a definitive fact-checking service.

A prediction of "Fake" or "Real" represents the model's learned classification of the article and should not be treated as proof that an underlying claim is objectively true or false.
