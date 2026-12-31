from pathlib import Path

import torch
from PIL import Image, ImageOps
from safetensors import SafetensorError, safe_open
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

CACHE = Path.home() / ".cache" / "cats-vs-dogs"
DEFAULT_WEIGHTS = CACHE / "resnet18.safetensors"
LABELS = ("cat", "dog")

_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
)


def preprocess(image: Image.Image) -> torch.Tensor:
    return _transform(ImageOps.exif_transpose(image).convert("RGB"))


def build_model(*, pretrained: bool = False) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def load_model(path: Path = DEFAULT_WEIGHTS) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(
            f"No weights at {path}. Run python -m classifier.train first."
        )
    try:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            if (checkpoint.metadata() or {}).get("labels") != ",".join(LABELS):
                raise ValueError("Expected a cat,dog classifier in that order.")
            state = checkpoint.get_tensors()
        model = build_model()
        model.load_state_dict(state)
    except (SafetensorError, RuntimeError) as error:
        raise ValueError(
            "Expected a complete ResNet-18 safetensors checkpoint."
        ) from error
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("The checkpoint contains non-finite values.")
    return model.eval()
