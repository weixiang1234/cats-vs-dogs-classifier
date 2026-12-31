"""Public pet photos and split checks."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Subset, random_split
from torchvision.datasets import OxfordIIITPet

from .model import LABELS, preprocess


def pets(root: Path, split: str, transform=preprocess) -> OxfordIIITPet:
    dataset = OxfordIIITPet(
        root,
        split=split,
        target_types="binary-category",
        transform=transform,
        download=True,
    )
    if tuple(name.lower() for name in dataset.bin_classes) != LABELS:
        raise ValueError("Unexpected species order in Oxford-IIIT Pet.")
    return dataset


def difference_hash(image: Image.Image) -> int:
    # Horizontal intensity changes survive small differences in JPEG encoding.
    gray = ImageOps.exif_transpose(image).convert("L").resize((17, 16))
    values = np.asarray(gray)
    return int.from_bytes(np.packbits(values[:, 1:] > values[:, :-1]), "big")


def distinct_indices(candidates, reference) -> list[int]:
    """Keep photos more than eight bits from every reference hash."""
    known = [bits for bits, _ in reference]
    return [
        i
        for i, (bits, _) in enumerate(candidates)
        if all((bits ^ other).bit_count() > 8 for other in known)
    ]


def training_split(root: Path, seed: int) -> tuple[Subset, Subset]:
    train, validation = random_split(
        pets(root, "trainval"),
        [0.8, 0.2],
        generator=torch.Generator().manual_seed(seed),
    )
    hashes = pets(root, "trainval", difference_hash)
    keep = distinct_indices(
        Subset(hashes, validation.indices), Subset(hashes, train.indices)
    )
    return train, Subset(validation, keep)
