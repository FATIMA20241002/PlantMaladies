"""
Tests unitaires du prétraitement, de la règle d'incertitude, des prédicteurs et des fiches.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
"""

import io
import json

import numpy as np
import pytest
from PIL import Image

from core.disease_info import DiseaseInfoRepository, readable_name
from core.predictor import DummyPredictor, TorchPredictor, load_predictor, read_model_card, softmax
from core.preprocessing import ImagePreprocessor, InvalidImageError, UnsupportedFormatError
from core.uncertainty import UncertaintyPolicy
from tests.conftest import FICHES, image_bytes


# ------------------------------------------------------------------ prétraitement
def test_preprocess_shape_and_dtype():
    arr = ImagePreprocessor()(image_bytes(size=(640, 480)))
    assert arr.shape == (1, 3, 224, 224)
    assert arr.dtype == np.float32


def test_preprocess_normalisation():
    # un pixel égal à la moyenne ImageNet donne 0 après normalisation
    color = tuple(round(m * 255) for m in (0.485, 0.456, 0.406))
    arr = ImagePreprocessor()(image_bytes(color=color, fmt="PNG"))
    assert np.abs(arr).max() < 0.02


def test_preprocess_grayscale_and_rgba_converted():
    pre = ImagePreprocessor()
    for mode in ("L", "RGBA", "P"):
        buf = io.BytesIO()
        Image.new(mode, (100, 100)).save(buf, "PNG")
        assert pre(buf.getvalue()).shape == (1, 3, 224, 224)


def test_preprocess_exif_rotation():
    img = Image.new("RGB", (200, 100), (0, 150, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # orientation : rotation de 90°
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    assert ImagePreprocessor().load(buf.getvalue()).size == (100, 200)


@pytest.mark.parametrize("data", [b"", b"pas une image", b"\x89PNG\r\n\x1a\n tronque"])
def test_preprocess_invalid(data):
    with pytest.raises(InvalidImageError):
        ImagePreprocessor().load(data)


def test_preprocess_too_small():
    with pytest.raises(InvalidImageError, match="petite"):
        ImagePreprocessor().load(image_bytes(size=(20, 20)))


def test_preprocess_unsupported_format():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "BMP")
    with pytest.raises(UnsupportedFormatError):
        ImagePreprocessor().load(buf.getvalue())


# ------------------------------------------------------------------ incertitude
@pytest.mark.parametrize(
    "probs, expected",
    [
        ([0.93, 0.05], False),   # sûr
        ([0.55, 0.10], True),    # sous le seuil 0,6
        ([0.62, 0.50], True),    # écart trop faible
        ([0.60, 0.44], False),   # pile au seuil, écart 0,16 suffisant
        ([1.0], False),          # une seule classe
        ([], True),
    ],
)
def test_uncertainty_policy(probs, expected):
    assert UncertaintyPolicy(0.6, 0.15).is_uncertain(probs) is expected


def test_uncertainty_invalid_threshold():
    with pytest.raises(ValueError):
        UncertaintyPolicy(threshold=1.5)
    with pytest.raises(ValueError):
        UncertaintyPolicy(min_margin=-0.1)


# ------------------------------------------------------------------ prédicteurs
def test_softmax_sums_to_one():
    p = softmax(np.array([1.0, 2.0, 3.0]))
    assert abs(p.sum() - 1) < 1e-6 and p.argmax() == 2


def test_dummy_predictor_sorted_and_complete():
    classes = ["a___x", "b___y", "c___healthy"]
    pred = DummyPredictor(classes)
    batch = ImagePreprocessor()(image_bytes((60, 160, 50)))
    ranked = pred.predict(batch)
    assert {c for c, _ in ranked} == set(classes)
    assert [p for _, p in ranked] == sorted((p for _, p in ranked), reverse=True)
    assert abs(sum(p for _, p in ranked) - 1) < 1e-6
    assert len(pred.predict(batch, k=2)) == 2


def test_dummy_predictor_needs_classes():
    with pytest.raises(ValueError):
        DummyPredictor([])


def test_load_predictor_dummy():
    assert isinstance(load_predictor("dummy", ["a___b"]), DummyPredictor)


def test_torch_predictor(tiny_checkpoint):
    pred = TorchPredictor(tiny_checkpoint)
    assert pred.version == "tiny-v0" and len(pred.classes) == 3
    probs = pred.predict_proba(ImagePreprocessor()(image_bytes()))
    assert probs.shape == (3,) and abs(probs.sum() - 1) < 1e-5


def test_torch_predictor_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        TorchPredictor(tmp_path / "absent.pt")


def test_build_model_unknown_arch():
    from core.models import build_model

    with pytest.raises(ValueError):
        build_model("resnet999", 3)


def test_read_model_card(tmp_path):
    assert read_model_card(tmp_path / "absent.json") == {}
    p = tmp_path / "card.json"
    p.write_text(json.dumps({"model_version": "v1"}))
    assert read_model_card(p)["model_version"] == "v1"


# ------------------------------------------------------------------ fiches maladies
def test_all_21_fiches_valid():
    repo = DiseaseInfoRepository(FICHES)
    assert len(repo) == 21
    for cls in repo.classes():
        fiche = repo.get(cls)
        assert fiche["sain"] == cls.endswith("healthy")
        assert fiche["source"].startswith("https://")


def test_fiche_name_fallback(tmp_path):
    repo = DiseaseInfoRepository(tmp_path)  # dossier vide
    assert repo.name("Tomato___Late_blight") == "Tomato - Late blight"
    assert readable_name("Corn_(maize)___Common_rust_") == "Corn (maize) - Common rust"


def test_incomplete_fiche_rejected(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"classe": "x"}))
    with pytest.raises(ValueError, match="incomplète"):
        DiseaseInfoRepository(tmp_path)
