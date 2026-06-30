"""
Sentiment Classification API
Serves a fine-tuned DistilBERT model for movie review sentiment prediction.

Run locally:
    uvicorn main:app --reload

Test:
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"text": "This movie was great"}'
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "keshavpal06/distilbert-imdb-sentiment"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(
    title="Movie Sentiment Classifier API",
    description="Fine-tuned DistilBERT sentiment prediction service",
    version="1.0.0",
)

tokenizer = None
model = None


@app.on_event("startup")
def load_model():
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Movie review text")


class PredictResponse(BaseModel):
    label: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    inputs = tokenizer(
        req.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze()

    pred_idx = int(torch.argmax(probs).item())
    confidence = float(probs[pred_idx].item())
    label = "Positive" if pred_idx == 1 else "Negative"

    return PredictResponse(label=label, confidence=round(confidence, 4))