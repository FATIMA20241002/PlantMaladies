"""
Fixtures communes aux tests.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
"""

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import Settings
from api.main import create_app

ROOT = Path(__file__).resolve().parents[1]
FICHES = str(ROOT / "data" / "fiches")


def image_bytes(color=(60, 160, 50), size=(300, 300), fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()


@pytest.fixture
def leaf_jpeg():
    """Image verte : le modèle factice répond avec 90 % de confiance."""
    return image_bytes((60, 160, 50))


@pytest.fixture
def gray_png():
    """Image grise (hors sujet) : le modèle factice répond « incertain »."""
    return image_bytes((128, 128, 128), fmt="PNG")


def make_client(**overrides) -> TestClient:
    params = {"model_path": "dummy", "fiches_dir": FICHES, "max_upload_mb": 5}
    params.update(overrides)
    return TestClient(create_app(Settings(_env_file=None, **params)))


@pytest.fixture
def client():
    with make_client() as c:
        yield c


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """Vrai fichier .pt (MobileNetV2 non entraîné, 3 classes) pour tester TorchPredictor."""
    import torch

    from core.models import build_model

    classes = ["Tomato___Late_blight", "Tomato___healthy", "Potato___Early_blight"]
    model = build_model("mobilenet_v2", len(classes))
    path = tmp_path_factory.mktemp("models") / "tiny_v0.pt"
    torch.save({"arch": "mobilenet_v2", "version": "tiny-v0", "classes": classes, "image_size": 224,
                "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                "state_dict": model.state_dict()}, path)
    return path
