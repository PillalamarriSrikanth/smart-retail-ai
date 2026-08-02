from fastapi import APIRouter

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

@router.get("/health")
def dashboard_health():
    return {"status": "dashboard router ready"}
