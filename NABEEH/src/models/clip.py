"""CLIP (pretrained, via transformers): images and English text in one vector space (text search)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")   # privacy: no usage pings to Hugging Face

import cv2
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from src.models.reid import normalise


def pad_square(image: np.ndarray, value: int = 127) -> np.ndarray:
    """Pad a tall person crop to a square. CLIP centre-crops to a square, which would otherwise
    cut off the head and feet (hair, shoes are part of descriptions)."""
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(value, value, value))


class CLIP:
    def __init__(self, model_name: str, batch_size: int = 32):
        self.model = CLIPModel.from_pretrained(model_name).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.batch_size = batch_size

    @torch.no_grad()
    def embed_images(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """One normalised vector per person crop, shape (N, D)."""
        out = []
        for i in range(0, len(crops_bgr), self.batch_size):
            rgb = [cv2.cvtColor(pad_square(c), cv2.COLOR_BGR2RGB) for c in crops_bgr[i:i + self.batch_size]]
            inputs = self.processor(images=rgb, return_tensors="pt")
            out.append(_features(self.model.get_image_features(**inputs)))
        return normalise(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """One normalised vector per English text, shape (N, D)."""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        return normalise(_features(self.model.get_text_features(**inputs)))

    @property
    def dim(self) -> int:
        return self.model.config.projection_dim


def _features(out) -> np.ndarray:
    """get_*_features returns a tensor (older transformers) or an output object (newer)."""
    t = out if isinstance(out, torch.Tensor) else out.pooler_output
    return t.float().numpy()
