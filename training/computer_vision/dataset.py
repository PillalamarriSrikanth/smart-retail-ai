from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),      # MobileNetV2 expects 224x224 images
    transforms.Grayscale(num_output_channels=3),  # Convert 1 channel -> 3 channels
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Training dataset
train_dataset = datasets.FashionMNIST(
    root="../../data/products",
    train=True,
    download=True,
    transform=transform
)

# Test dataset
test_dataset = datasets.FashionMNIST(
    root="../../data/products",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

classes = train_dataset.classes