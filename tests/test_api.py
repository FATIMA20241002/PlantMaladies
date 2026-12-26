"""
Tests de l'API : cas normal, fichiers invalides, cas limites, image incertaine.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
"""

import io

import numpy as np
from PIL import Image

from tests.conftest import image_bytes, make_client


def post(client, data, name="feuille.jpg", mime="image/jpeg"):
    return client.post("/plants/diagnose", files={"file": (name, data, mime)})


# ------------------------------------------------------------------ cas normaux
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["model_version"] == "dummy-0.0"
    assert body["num_classes"] == 21


def test_classes(client):
    r = client.get("/plants/classes")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 21
    names = {c["class"] for c in body["classes"]}
    assert "Tomato___Late_blight" in names
    tomato = next(c for c in body["classes"] if c["class"] == "Tomato___healthy")
    assert tomato["healthy"] is True and tomato["plante"] == "Tomate"


def test_info_ok(client):
    r = client.get("/plants/info/Tomato___Late_blight")
    assert r.status_code == 200
    body = r.json()
    assert body["class"] == "Tomato___Late_blight"
    assert body["nom"] == "Tomate - Mildiou"
    assert body["source"].startswith("https://")
    assert body["sain"] is False


def test_info_class_with_space_and_parentheses(client):
    r = client.get("/plants/info/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")
    assert r.status_code == 200


def test_info_unknown_404(client):
    r = client.get("/plants/info/Banana___Black_sigatoka")
    assert r.status_code == 404
    assert "inconnue" in r.json()["detail"]


def test_diagnose_leaf_jpeg(client, leaf_jpeg):
    r = post(client, leaf_jpeg)
    assert r.status_code == 200
    body = r.json()
    assert body["uncertain"] is False
    assert body["confidence"] == 0.9
    assert len(body["top3"]) == 3
    assert body["top3"][0]["class"] == body["prediction"]
    confidences = [c["confidence"] for c in body["top3"]]
    assert confidences == sorted(confidences, reverse=True)
    assert body["model_version"] == "dummy-0.0"
    assert isinstance(body["inference_ms"], int)
    assert body["label"] and body["message"]


def test_diagnose_png_accepted(client):
    r = post(client, image_bytes(fmt="PNG"), "feuille.png", "image/png")
    assert r.status_code == 200


def test_diagnose_uncertain_out_of_scope(client, gray_png):
    r = post(client, gray_png, "mur.png", "image/png")
    assert r.status_code == 200
    body = r.json()
    assert body["uncertain"] is True
    assert "incertain" in body["message"].lower()


def test_diagnose_healthy_message():
    from core.predictor import DummyPredictor

    with make_client() as c:
        c.app.state.predictor = DummyPredictor(["Tomato___healthy"])
        body = post(c, image_bytes()).json()
    assert body["healthy"] is True
    assert "saine" in body["message"]


# ------------------------------------------------------------------ fichiers invalides
def test_pdf_rejected_400(client):
    r = post(client, b"%PDF-1.4 faux document", "doc.pdf", "application/pdf")
    assert r.status_code == 400


def test_empty_file_400(client):
    r = post(client, b"", "vide.jpg")
    assert r.status_code == 400
    assert "vide" in r.json()["detail"]


def test_corrupted_image_422(client):
    r = post(client, b"\xff\xd8\xff\xe0 ceci n'est pas une image", "casse.jpg")
    assert r.status_code == 422


def test_truncated_jpeg_422(client, leaf_jpeg):
    r = post(client, leaf_jpeg[: len(leaf_jpeg) // 3], "tronque.jpg")
    assert r.status_code == 422


def test_gif_disguised_as_jpeg_400(client):
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), (0, 200, 0)).save(buf, "GIF")
    r = post(client, buf.getvalue(), "faux.jpg", "image/jpeg")
    assert r.status_code == 400


# ------------------------------------------------------------------ cas limites
def test_one_pixel_image_422(client):
    r = post(client, image_bytes(size=(1, 1)), "pixel.jpg")
    assert r.status_code == 422
    assert "petite" in r.json()["detail"]


def test_file_too_large_413():
    with make_client(max_upload_mb=0.01) as c:  # limite à environ 10 Ko pour le test
        noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(noise).save(buf, "PNG")  # bruit : ne se compresse pas, environ 270 Ko
        big = buf.getvalue()
        r = post(c, big, "gros.png", "image/png")
    assert r.status_code == 413


def test_six_mb_file_413(client):
    r = post(client, b"\xff\xd8" + b"0" * (6 * 1024 * 1024), "6mo.jpg")
    assert r.status_code == 413


# ------------------------------------------------------------------ modèle absent
def test_model_missing_503(tmp_path):
    with make_client(model_path=str(tmp_path / "absent.pt")) as c:
        assert c.get("/health").status_code == 503
        assert c.get("/health").json()["model_loaded"] is False
        assert post(c, image_bytes()).status_code == 503
        assert c.get("/plants/classes").status_code == 503


# ------------------------------------------------------------------ vrai modèle PyTorch
def test_real_torch_model(tiny_checkpoint, leaf_jpeg):
    with make_client(model_path=str(tiny_checkpoint)) as c:
        health = c.get("/health").json()
        assert health["model_version"] == "tiny-v0"
        assert health["num_classes"] == 3
        body = post(c, leaf_jpeg).json()
        assert body["prediction"] in {"Tomato___Late_blight", "Tomato___healthy", "Potato___Early_blight"}
        assert abs(sum(x["confidence"] for x in body["top3"]) - 1.0) < 1e-3


def test_swagger_docs(client):
    assert client.get("/docs").status_code == 200
    assert "/plants/diagnose" in client.get("/openapi.json").json()["paths"]
