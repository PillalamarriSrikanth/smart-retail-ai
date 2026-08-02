from fastapi import APIRouter, UploadFile, File
from PIL import Image

from app.services.face_service import predict_face

router = APIRouter(
    prefix="/face",
    tags=["Face Recognition"]
)

@router.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(file.file)

    return predict_face(image)