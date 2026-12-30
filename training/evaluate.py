"""
Évaluation d'un modèle entraîné + calibration du seuil d'incertitude + model card.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)

Utilisation :
    python -m training.evaluate --model models/mobilenetv2_v1.0.pt
    python -m training.evaluate --model models/mobilenetv2_v1.0.pt \
        --real-dir data/real_photos --ood-dir data/hors_sujet --write-card

  --real-dir : vraies photos de l'équipe, rangées dans un sous-dossier par classe
               (même nom que les classes PlantVillage, ex. data/real_photos/Tomato___Late_blight/)
  --ood-dir  : images hors sujet (chat, mur, main...) qui doivent être signalées « incertaines »

Sorties dans reports/ : metrics_<version>.json, confusion_<version>.png, f1_par_classe_<version>.png
Avec --write-card : models/model_card.json (lu par l'API pour afficher les métriques).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from core.predictor import TorchPredictor
from training.dataset import PlantDataset, eval_transform, read_split

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def predict_all(predictor: TorchPredictor, rows, device, batch_size=64, workers=2):
    model = predictor.model.to(device)
    ds = PlantDataset(rows, predictor.classes, eval_transform(predictor.image_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    probs, ys = [], []
    with torch.inference_mode():
        for x, y in loader:
            probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
            ys.append(y.numpy())
    model.to("cpu")
    return np.concatenate(probs), np.concatenate(ys)


def folder_rows(folder: Path, classes=None):
    rows = []
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in IMAGE_EXT:
            label = f.parent.name if classes and f.parent.name in classes else (classes[0] if classes else "")
            rows.append((str(f.resolve()), label))
    return rows


def uncertain_mask(probs, threshold, margin):
    s = np.sort(probs, axis=1)[:, ::-1]
    return (s[:, 0] < threshold) | ((s[:, 0] - s[:, 1]) < margin)


def calibrate_threshold(probs, y, margin=0.15, max_correct_flagged=0.05):
    """Plus grand seuil qui signale au plus 5 % des bonnes réponses du jeu de validation.

    Plus le seuil est haut, plus on rattrape d'erreurs, mais plus on dérange l'utilisateur
    pour rien. On choisit donc le seuil le plus prudent qui reste supportable.
    """
    pred = probs.argmax(1)
    correct = pred == y
    best = {"threshold": 0.6}  # valeur du cahier des charges si aucun seuil ne convient
    for t in np.round(np.arange(0.30, 0.96, 0.01), 2):
        flagged = uncertain_mask(probs, t, margin)
        correct_flagged = flagged[correct].mean() if correct.any() else 0.0
        errors_caught = flagged[~correct].mean() if (~correct).any() else 1.0
        if correct_flagged <= max_correct_flagged:
            best = {"threshold": float(t), "correct_flagged": float(correct_flagged),
                    "errors_caught": float(errors_caught)}
    return best


def inference_time_ms(predictor: TorchPredictor, n=30):
    x = np.random.default_rng(0).standard_normal((1, 3, predictor.image_size, predictor.image_size)).astype(np.float32)
    predictor.predict_proba(x)  # échauffement
    t0 = time.perf_counter()
    for _ in range(n):
        predictor.predict_proba(x)
    return (time.perf_counter() - t0) / n * 1000


def plot_confusion(cm, classes, path: Path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = [c.replace("Corn_(maize)", "Corn").replace("___", " · ").replace("_", " ")[:34] for c in classes]
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)), short, fontsize=8)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if cm_norm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_f1(per_class, path: Path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = sorted(per_class.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh([k.replace("Corn_(maize)", "Corn").replace("___", " · ").replace("_", " ") for k, _ in items],
            [v for _, v in items], color="#2E8B57")
    ax.axvline(0.95, color="#C0392B", linestyle="--", linewidth=1, label="objectif 0,95")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    ap.add_argument("--real-dir", type=Path, default=None)
    ap.add_argument("--ood-dir", type=Path, default=None)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--write-card", action="store_true", help="écrire models/model_card.json")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = TorchPredictor(args.model)
    classes = predictor.classes
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    v = predictor.version

    # 1. Calibration du seuil sur la validation
    val_rows = read_split(args.splits_dir / "val.csv", args.limit_per_class)
    p_val, y_val = predict_all(predictor, val_rows, device, workers=args.workers)
    calib = calibrate_threshold(p_val, y_val, args.margin)
    threshold = calib["threshold"]
    print(f"Seuil d'incertitude conseillé : {threshold} "
          f"(bonnes réponses signalées : {calib.get('correct_flagged', 0):.1%}, "
          f"erreurs rattrapées : {calib.get('errors_caught', 0):.1%})")

    # 2. Évaluation sur le test (jamais vu pendant l'entraînement ni la calibration)
    test_rows = read_split(args.splits_dir / "test.csv", args.limit_per_class)
    p_test, y_test = predict_all(predictor, test_rows, device, workers=args.workers)
    y_pred = p_test.argmax(1)
    labels = list(range(len(classes)))
    f1_macro = f1_score(y_test, y_pred, average="macro", labels=labels, zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    per_class = dict(zip(classes, f1_score(y_test, y_pred, average=None, labels=labels, zero_division=0).round(4).tolist()))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print(classification_report(y_test, y_pred, labels=labels, target_names=classes, digits=3, zero_division=0))
    print(f"F1 macro (test) : {f1_macro:.4f}   accuracy : {acc:.4f}")
    plot_confusion(cm, classes, args.reports_dir / f"confusion_{v}.png", f"Matrice de confusion (test) - {v}")
    plot_f1(per_class, args.reports_dir / f"f1_par_classe_{v}.png", f"F1 par classe (test) - {v}")

    metrics = {
        "model_version": v,
        "arch": predictor.arch,
        "date": date.today().isoformat(),
        "test": {"n": int(len(y_test)), "f1_macro": round(float(f1_macro), 4), "accuracy": round(float(acc), 4),
                 "f1_par_classe": per_class,
                 "uncertain_rate": round(float(uncertain_mask(p_test, threshold, args.margin).mean()), 4)},
        "uncertainty": {"threshold": threshold, "margin": args.margin, **calib},
        "inference_ms_cpu": round(inference_time_ms(predictor), 1),
        "model_size_mb": round(args.model.stat().st_size / 1e6, 1),
    }

    # 3. Vraies photos de l'équipe (baisse de performance hors laboratoire)
    if args.real_dir and args.real_dir.is_dir():
        rows = [r for r in folder_rows(args.real_dir, classes) if Path(r[0]).parent.name in classes]
        if rows:
            p_r, y_r = predict_all(predictor, rows, device, workers=0)
            metrics["photos_reelles"] = {
                "n": len(rows),
                "accuracy": round(float(accuracy_score(y_r, p_r.argmax(1))), 4),
                "uncertain_rate": round(float(uncertain_mask(p_r, threshold, args.margin).mean()), 4),
            }
            print(f"Photos réelles : {metrics['photos_reelles']}")

    # 4. Images hors sujet : doivent être signalées incertaines
    if args.ood_dir and args.ood_dir.is_dir():
        rows = folder_rows(args.ood_dir, classes)
        if rows:
            p_o, _ = predict_all(predictor, rows, device, workers=0)
            metrics["hors_sujet"] = {"n": len(rows),
                                     "signalees_incertaines": round(float(uncertain_mask(p_o, threshold, args.margin).mean()), 4)}
            print(f"Images hors sujet : {metrics['hors_sujet']}")

    out = args.reports_dir / f"metrics_{v}.json"
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rapport : {out}")

    if args.write_card:
        card = {
            "model_version": v,
            "file": args.model.name,
            "arch": predictor.arch,
            "date": metrics["date"],
            "data": "PlantVillage (CC BY-SA 4.0) - 4 espèces, 21 classes, découpage stratifié 70/15/15 (graine 42)",
            "classes": classes,
            "metrics": {"f1_macro_test": metrics["test"]["f1_macro"], "accuracy_test": metrics["test"]["accuracy"],
                        "inference_ms_cpu": metrics["inference_ms_cpu"]},
            "uncertainty_threshold": threshold,
            "uncertainty_margin": args.margin,
            "limites": "Photos de laboratoire sur fond uni : performances plus faibles sur des photos prises au champ.",
        }
        for key in ("photos_reelles", "hors_sujet"):
            if key in metrics:
                card["metrics"][key] = metrics[key]
        card_path = args.model.parent / "model_card.json"
        card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Model card : {card_path}  ->  mettez UNCERTAINTY_THRESHOLD={threshold} dans .env")
    return metrics


if __name__ == "__main__":
    main()
