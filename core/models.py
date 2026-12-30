"""
Architectures de modèles, partagées par l'entraînement (training/) et l'API (core/predictor.py).

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)
"""

from __future__ import annotations

ARCHITECTURES = ("mobilenet_v2", "efficientnet_b0")


def build_model(arch: str, num_classes: int, pretrained: bool = False):
    """Crée le réseau avec une tête de classification à `num_classes` sorties.

    pretrained=True télécharge les poids ImageNet (entraînement sur Colab).
    L'API utilise pretrained=False puis charge les poids entraînés du fichier .pt.
    """
    import torch.nn as nn
    from torchvision import models

    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Architecture inconnue : {arch}. Choix : {', '.join(ARCHITECTURES)}")
    return model


def head_parameters(model, arch: str):
    """Paramètres de la tête de classification (entraînés seuls pendant la phase 1)."""
    return model.classifier.parameters()


def last_blocks_parameters(model, arch: str, n_blocks: int = 3):
    """Paramètres des derniers blocs du backbone + tête (dégelés pendant la phase 2)."""
    blocks = list(model.features.children())[-n_blocks:]
    params = [p for b in blocks for p in b.parameters()]
    return params + list(model.classifier.parameters())
