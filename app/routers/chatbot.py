from fastapi import APIRouter

router = APIRouter(prefix="/chatbot", tags=["chatbot"])

@router.get("/health")
def chatbot_health():
    return {"status": "chatbot router ready"}
