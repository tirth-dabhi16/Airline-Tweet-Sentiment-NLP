from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import re
import string
import __main__
from pathlib import Path
import joblib

app = FastAPI(
    title="Airline Tweet Sentiment API",
    description="Predict sentiment of airline-related tweets using NLP.",
    version="1.0.0"
)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Register function for pickle
__main__.clean_text = clean_text

# Load Model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "tweet_sentiment_model.pkl"

def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    raise RuntimeError(f"Unable to load model: {e}") from e

# Input 
class TweetInput(BaseModel):
    tweet: str

# Home Route
@app.get("/")
def home():
    return {
        "message": "Welcome to Airline Tweet Sentiment Analysis API",
        "status": "API is running"
    }

# Health Check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "loaded"
    }

# Sentiment Prediction
@app.post("/predict")
def predict_sentiment(data: TweetInput):
    tweet = data.tweet.strip()
    if not tweet:
        raise HTTPException(
            status_code=400,
            detail="Tweet cannot be empty"
        )
    try:
        # Prediction
        prediction = model.predict([tweet])[0]

        # Prediction Probability
        probabilities = model.predict_proba([tweet])[0]

        confidence = max(probabilities) * 100

        return {
            "tweet": tweet,
            "sentiment": str(prediction),
            "prediction confidence": f"{confidence:.2f}%"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
