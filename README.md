# Movie Sentiment Classifier — Fine-tuned DistilBERT

A sentiment analysis system that classifies movie reviews as 
positive or negative using a fine-tuned DistilBERT transformer model.

## Results
| Model | Accuracy |
|-------|----------|
| TF-IDF + Logistic Regression (baseline) | 83.7% |
| Fine-tuned DistilBERT | 87.1% |
| Improvement | +3.4% |

## Why transformers beat classical NLP
TF-IDF counts word frequencies — it has no concept of context or 
meaning. DistilBERT understands language structure.

Example: "Not bad actually, I was surprised by how much I enjoyed it"
- TF-IDF sees "bad" → likely predicts Negative
- DistilBERT understands the full context → Positive (77.6% confidence)

This contextual understanding is what drives the accuracy improvement.

## What I built
- **Baseline**: TF-IDF vectorizer (10k features) + Logistic Regression
- **Model**: DistilBERT (66M parameters) fine-tuned on IMDB dataset
- **Training**: 3000 samples, 2 epochs, T4 GPU, ~103 seconds
- **Evaluation**: Compared against baseline on 1000 test samples

## Tech Stack
Python, PyTorch, HuggingFace Transformers, HuggingFace Datasets, 
scikit-learn, Google Colab (T4 GPU)

## Dataset
IMDB Movie Reviews (stanfordnlp/imdb via HuggingFace)
50,000 reviews — 25k train, 25k test, balanced positive/negative

## How to run
Open `distilbert_sentiment.ipynb` in Google Colab.
Runtime → Change runtime type → T4 GPU → Run all cells.

## Future work
- Deploy as real-time REST API using FastAPI so any application 
  can call it and get sentiment predictions instantly
- Train on full 25k dataset instead of 3k subset for higher accuracy
- Add confidence threshold — flag low-confidence predictions for 
  human review