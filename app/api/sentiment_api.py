from fastapi import APIRouter
from pydantic import BaseModel

from app.services.sentiment_service import predict_sentiment

router = APIRouter(
    prefix="/sentiment",
    tags=["Sentiment Analysis"]
)

class Review(BaseModel):
    text: str

@router.post("/predict")
def predict(review: Review):

    return predict_sentiment(review.text)