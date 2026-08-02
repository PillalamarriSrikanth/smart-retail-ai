from fastapi import APIRouter

router = APIRouter(prefix="/nlp", tags=["nlp"])

@router.get("/health")
def nlp_health():
    return {"status": "nlp router ready"}
