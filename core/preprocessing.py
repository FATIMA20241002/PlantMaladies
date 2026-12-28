"""
Prétraitement des images : lecture sûre des octets reçus, conversion RGB,
redimensionnement 224 x 224 et normalisation ImageNet.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)

Le même prétraitement est utilisé à l'entraînement (training/) et dans l'API,
pour que le modèle voie les images exactement de la même façon.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_SIDE = 32  # en dessous, l'image ne contient pas assez d'information
MAX_PIXELS = 40_000_000  # protection contre les images « bombes » de décompression


class InvalidImageError(ValueError):
    """Le fichier n'est pas une image exploitable (illisible, trop petite...)."""


class UnsupportedFormatError(ValueError):
    """Le fichier est lisible mais n'est ni un JPEG ni un PNG."""


class ImagePreprocessor:
    def __init__(self, size: int = IMAGE_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.size = size
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def load(self, data: bytes) -> Image.Image:
        """Octets -> image PIL RGB, avec contrôles. Lève une erreur claire sinon."""
        if not data:
            raise InvalidImageError("Le fichier est vide.")
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        try:
            img = Image.open(io.BytesIO(data))
            fmt = img.format
            img.load()  # décode vraiment l'image (détecte les fichiers tronqués)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
            raise InvalidImageError("Image illisible ou corrompue.") from exc
        if fmt not in ALLOWED_FORMATS:
            raise UnsupportedFormatError(f"Format {fmt} non supporté : envoyez un JPEG ou un PNG.")
        if min(img.size) < MIN_SIDE:
            raise InvalidImageError(
                f"Image trop petite ({img.size[0]} x {img.size[1]} pixels, minimum {MIN_SIDE})."
            )
        img = ImageOps.exif_transpose(img)  # photo de téléphone : remet dans le bon sens
        return img.convert("RGB")

    def to_array(self, img: Image.Image) -> np.ndarray:
        """Image PIL -> tableau float32 de forme (1, 3, 224, 224), normalisé."""
        img = img.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - self.mean) / self.std
        return arr[np.newaxis, ...]

    def __call__(self, data: bytes) -> np.ndarray:
        return self.to_array(self.load(data))
