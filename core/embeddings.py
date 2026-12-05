"""Extractores de características con CNN preentrenadas en ImageNet (torchvision)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TRANSFORM_FLIP = transforms.Compose([transforms.RandomHorizontalFlip(p=1.0), TRANSFORM])


def load_backbone(name: str) -> torch.nn.Module:
    fn, weights = BACKBONES[name]
    m = fn(weights=weights)
    if name.startswith("resnet"):
        m.fc = torch.nn.Identity()
    else:
        m.classifier = torch.nn.Identity()
    m.eval()
    return m


@torch.inference_mode()
def embed_images(model: torch.nn.Module, images: list[Image.Image], batch_size: int = 32,
                 tta: bool = True) -> np.ndarray:
    """Embedding promedio de la imagen original y su reflejo horizontal."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = [im.convert("RGB") for im in images[i:i + batch_size]]
        x = torch.stack([TRANSFORM(im) for im in batch])
        f = model(x)
        if tta:
            xf = torch.stack([TRANSFORM_FLIP(im) for im in batch])
            f = (f + model(xf)) / 2
        out.append(f.numpy())
    return np.concatenate(out).astype(np.float32)
