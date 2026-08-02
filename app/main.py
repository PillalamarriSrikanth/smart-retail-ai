from app.api.sentiment_api import router as sentiment_router

from fastapi import FastAPI
from app.api.chatbot_api import router as chatbot_router
from app.api.product_api import router as product_router
from app.api.face_api import router as face_router

app = FastAPI(
    title="Smart Retail AI",
    description="AI Powered Smart Retail Platform",
    version="1.0.0"
)

app.include_router(product_router)
app.include_router(face_router)
app.include_router(sentiment_router)
app.include_router(chatbot_router)
@app.get("/")
def home():
    return {
        "message": "Smart Retail AI Backend Running"
    }