from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Import the same model class you used during training
from training.computer_vision.model import create_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "product_classifier.pt"
)

# Fashion-MNIST class names
CLASS_NAMES = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

device = torch.device("cpu")

model = create_model()

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)
model.eval()


def predict_product(image: Image.Image):

    image = image.convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    return {
        "prediction": CLASS_NAMES[prediction.item()],
        "confidence": round(confidence.item(), 4)
    }