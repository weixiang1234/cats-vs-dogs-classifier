import argparse
import json
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from .model import DEFAULT_WEIGHTS, LABELS, load_model, preprocess

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000


class InvalidImage(ValueError):
    """A photo the classifier cannot accept."""


def decode(data: bytes) -> torch.Tensor:
    if len(data) > MAX_BYTES:
        raise InvalidImage("Choose an image up to 10 MB.")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage("Choose an image up to 24 megapixels.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Choose a still image instead of an animation.")
            return preprocess(image)
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImage("Choose a readable JPEG, PNG or WebP image.") from error


@torch.inference_mode()
def predict(model: nn.Module, data: bytes) -> dict:
    logit = model(decode(data).unsqueeze(0))
    dog = logit.sigmoid().item()
    return {"label": LABELS[int(dog >= 0.5)], "scores": {"cat": 1 - dog, "dog": dog}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one pet photo.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        model = load_model(args.weights)
        with args.photo.open("rb") as photo:
            print(json.dumps(predict(model, photo.read(MAX_BYTES + 1))))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
