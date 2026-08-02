from fastapi import APIRouter, UploadFile, File
from PIL import Image

from app.services.product_service import predict_product

router = APIRouter(
    prefix="/product",
    tags=["Product Classification"]
)


@router.post("/predict")
async def predict(file: UploadFile = File(...)):

    image = Image.open(file.file)

    result = predict_product(image)

    return result