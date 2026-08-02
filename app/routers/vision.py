from fastapi import APIRouter

router = APIRouter(prefix="/vision", tags=["vision"])

@router.get("/health")
def vision_health():
    return {"status": "vision router ready"}
