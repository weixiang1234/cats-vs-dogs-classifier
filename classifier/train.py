"""Fit the binary head, then fine-tune the final residual stage."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data import difference_hash, distinct_indices, pets, training_split
from .model import CACHE, DEFAULT_WEIGHTS, LABELS, build_model, load_model

SEED = 42
BATCH_SIZE = 32
EPOCHS = 3


def configure_stage(model: nn.Module, fine_tune: bool) -> AdamW:
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    groups = [{"params": model.fc.parameters(), "lr": 1e-4 if fine_tune else 1e-3}]
    if fine_tune:
        model.layer4.requires_grad_(True)
        groups.append({"params": model.layer4.parameters(), "lr": 1e-5})
    return AdamW(groups, weight_decay=1e-4)


def run_epoch(model, loader, device, optimizer=None) -> tuple[float, torch.Tensor]:
    # Frozen batch normalization must keep its running statistics.
    model.eval()
    if optimizer is not None:
        model.fc.train()
        model.layer4.train(next(model.layer4.parameters()).requires_grad)

    criterion = nn.BCEWithLogitsLoss()
    total_loss, correct = 0.0, []
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images).squeeze(1)
            loss = criterion(logits, labels.float())
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct.append((logits >= 0) == labels)
    return total_loss / len(loader.dataset), torch.cat(correct).cpu()


def train(root: Path, weights: Path, device: torch.device) -> None:
    torch.manual_seed(SEED)
    print("Preparing Oxford-IIIT Pet and checking the validation split…", flush=True)
    training, validation = training_split(root, SEED)
    print(
        f"Training on {len(training)} photos, validating on {len(validation)} ({device})"
    )
    val_loader = DataLoader(validation, batch_size=BATCH_SIZE)
    model = build_model(pretrained=True).to(device)

    for fine_tune in (False, True):
        stage = "layer4 + head" if fine_tune else "head"
        optimizer = configure_stage(model, fine_tune)
        train_loader = DataLoader(
            training,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(SEED),
        )
        best_loss, best_state = float("inf"), None
        for epoch in range(1, EPOCHS + 1):
            train_loss, _ = run_epoch(model, train_loader, device, optimizer)
            val_loss, correct = run_epoch(model, val_loader, device)
            print(
                f"{stage} {epoch}/{EPOCHS}  train loss {train_loss:.4f}  "
                f"val loss {val_loss:.4f}  val accuracy {correct.float().mean():.2%}",
                flush=True,
            )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = deepcopy(model.state_dict())
        if best_state is None:
            raise RuntimeError("No finite validation loss. Check the training inputs.")
        model.load_state_dict(best_state)

    weights.parent.mkdir(parents=True, exist_ok=True)
    save_file(model.cpu().state_dict(), weights, metadata={"labels": ",".join(LABELS)})
    print(f"Saved {weights}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or evaluate on Oxford-IIIT Pet."
    )
    parser.add_argument("--data", type=Path, default=CACHE / "data")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Score saved weights on the public test split.",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.evaluate:
        model = load_model(args.weights).to(device)
        dataset = pets(args.data, "test")
        loss, correct = run_epoch(
            model, DataLoader(dataset, batch_size=BATCH_SIZE), device
        )
        print(
            f"Oxford-IIIT Pet test  {correct.sum()}/{len(dataset)}  "
            f"accuracy {correct.float().mean():.2%}  loss {loss:.4f}",
            flush=True,
        )
        keep = distinct_indices(
            pets(args.data, "test", difference_hash),
            pets(args.data, "trainval", difference_hash),
        )
        print(
            f"Excluding near matches  {correct[keep].sum()}/{len(keep)}  "
            f"accuracy {correct[keep].float().mean():.2%}"
        )
    else:
        train(args.data, args.weights, device)


if __name__ == "__main__":
    main()
