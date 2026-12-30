"""
Tests de la préparation des données et des architectures (sans entraînement long).

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)
"""

import csv
import json

import pytest
from PIL import Image

from training.prepare_data import main as prepare


def make_fake_dataset(root, n_per_class=20):
    for k, cls in enumerate(["Tomato___healthy", "Tomato___Late_blight", "Potato___Early_blight"]):
        d = root / cls
        d.mkdir(parents=True)
        for i in range(n_per_class):
            Image.new("RGB", (32, 32), (k * 60, i * 10, 100)).save(d / f"img{i}.jpg")
    # doublon dans la même classe et doublon contradictoire entre deux classes
    (root / "Tomato___healthy" / "copie.jpg").write_bytes((root / "Tomato___healthy" / "img0.jpg").read_bytes())
    conflict = (root / "Potato___Early_blight" / "img1.jpg").read_bytes()
    (root / "Tomato___Late_blight" / "conflit.jpg").write_bytes(conflict)


def test_prepare_data_dedup_and_stratified_split(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "splits"
    make_fake_dataset(raw)
    report = prepare(["--raw-dir", str(raw), "--out-dir", str(out)])
    assert report["doublons_meme_classe"] == 1
    assert report["doublons_conflits"] == 2  # les deux exemplaires sont retirés
    assert report["images_gardees"] == 62 - 1 - 2  # 60 images + 2 copies, moins 1 doublon et 2 conflits
    rows = {s: list(csv.DictReader(open(out / f"{s}.csv"))) for s in ("train", "val", "test")}
    paths = [r["path"] for s in rows.values() for r in s]
    assert len(paths) == len(set(paths)) == report["images_gardees"]  # aucune image dans deux splits
    for cls, n in report["effectifs"]["train"].items():
        assert n >= 12  # environ 70 % de chaque classe dans le train
    assert json.loads((out / "split_report.json").read_text())["seed"] == 42


@pytest.mark.parametrize("arch", ["mobilenet_v2", "efficientnet_b0"])
def test_build_model_heads(arch):
    import torch

    from core.models import build_model, head_parameters, last_blocks_parameters

    model = build_model(arch, 21)
    out = model(torch.zeros(1, 3, 224, 224))
    assert out.shape == (1, 21)
    assert len(list(head_parameters(model, arch))) > 0
    assert len(last_blocks_parameters(model, arch)) > len(list(head_parameters(model, arch)))
