"""
Entraînement par transfert d'apprentissage (MobileNetV2 ou EfficientNet-B0).

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)

  Phase 1 : backbone gelé, seule la tête de classification apprend (Adam, lr = 1e-3).
  Phase 2 : dégel des derniers blocs (lr = 1e-5), early stopping sur la perte de validation.

À lancer sur GPU (Google Colab ou Kaggle) avec les poids ImageNet :
    python -m training.train --arch mobilenet_v2
    python -m training.train --arch efficientnet_b0

Test rapide sur CPU (vérifie que tout fonctionne, sans viser la performance) :
    python -m training.train --arch mobilenet_v2 --limit-per-class 20 --epochs-head 1 --epochs-finetune 1 --no-pretrained

Sorties dans models/ :
    <arch>_v1.0.pt            architecture + poids + classes (fichier chargé par l'API)
    <arch>_v1.0_history.json  pertes et précisions par époque
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from datetime import date
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.models import ARCHITECTURES, build_model, head_parameters, last_blocks_parameters
from core.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from training.dataset import PlantDataset, eval_transform, read_split, train_transform

ROOT = Path(__file__).resolve().parents[1]
FILE_NAMES = {"mobilenet_v2": "mobilenetv2", "efficientnet_b0": "efficientnetb0"}


def set_seed(seed: int):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(rows, classes) -> torch.Tensor:
    """Poids inversement proportionnels à l'effectif : compense le déséquilibre des classes."""
    counts = Counter(label for _, label in rows)
    total = sum(counts.values())
    w = [total / (len(classes) * counts[c]) for c in classes]
    return torch.tensor(w, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def set_trainable(model, params):
    for p in model.parameters():
        p.requires_grad = False
    params = list(params)
    for p in params:
        p.requires_grad = True
    return params


def train_phase(name, model, params, lr, epochs, loaders, criterion, device, patience, history):
    optimizer = torch.optim.Adam(params, lr=lr)
    best_loss, best_state, bad_epochs = math.inf, None, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        history.append({"phase": name, "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": round(time.time() - t0, 1)})
        print(f"[{name}] époque {epoch}/{epochs}  train loss {tr_loss:.4f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.4f} acc {va_acc:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if va_loss < best_loss - 1e-4:
            best_loss, bad_epochs = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{name}] early stopping : pas d'amélioration depuis {patience} époques")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_loss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=ARCHITECTURES, default="mobilenet_v2")
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--epochs-head", type=int, default=8)
    ap.add_argument("--epochs-finetune", type=int, default=10)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-finetune", type=float, default=1e-5)
    ap.add_argument("--unfreeze-blocks", type=int, default=3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-per-class", type=int, default=None, help="pour un test rapide")
    ap.add_argument("--no-pretrained", action="store_true", help="sans poids ImageNet (test hors ligne)")
    ap.add_argument("--no-class-weights", action="store_true")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil : {device}")

    rows = {s: read_split(args.splits_dir / f"{s}.csv", args.limit_per_class) for s in ("train", "val")}
    classes = sorted({label for _, label in rows["train"]})
    print(f"{len(classes)} classes, {len(rows['train'])} images train, {len(rows['val'])} images val")

    pin = device.type == "cuda"
    loaders = {
        "train": DataLoader(PlantDataset(rows["train"], classes, train_transform()), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers, pin_memory=pin),
        "val": DataLoader(PlantDataset(rows["val"], classes, eval_transform()), batch_size=args.batch_size,
                          shuffle=False, num_workers=args.workers, pin_memory=pin),
    }

    model = build_model(args.arch, len(classes), pretrained=not args.no_pretrained).to(device)
    weights = None if args.no_class_weights else class_weights(rows["train"], classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    history = []
    t0 = time.time()

    params = set_trainable(model, head_parameters(model, args.arch))
    train_phase("phase 1 - tête", model, params, args.lr_head, args.epochs_head, loaders, criterion, device,
                args.patience, history)
    params = set_trainable(model, last_blocks_parameters(model, args.arch, args.unfreeze_blocks))
    best_val_loss = train_phase("phase 2 - fine-tuning", model, params, args.lr_finetune, args.epochs_finetune,
                                loaders, criterion, device, args.patience, history)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{FILE_NAMES[args.arch]}_v{args.version}"
    version = f"{FILE_NAMES[args.arch]}-v{args.version}"
    ckpt = {
        "arch": args.arch,
        "version": version,
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "date": date.today().isoformat(),
        "pretrained_imagenet": not args.no_pretrained,
        "best_val_loss": best_val_loss,
    }
    out = args.out_dir / f"{stem}.pt"
    torch.save(ckpt, out)
    (args.out_dir / f"{stem}_history.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "history": history,
                    "train_minutes": round((time.time() - t0) / 60, 1)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    size_mb = out.stat().st_size / 1e6
    print(f"Modèle enregistré : {out} ({size_mb:.1f} Mo), durée {(time.time() - t0) / 60:.1f} min")
    return out


if __name__ == "__main__":
    main()
