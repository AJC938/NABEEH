"""OSNet appearance vectors (body + clothing, no faces) via torchreid."""
import contextlib
import io
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

DIM = 512


class ReID:
    """Turns person crops into L2-normalised 512-d appearance vectors."""

    def __init__(self, model_name: str, weights: str, batch_size: int = 32):
        # Without a weights file torchreid would silently use ImageNet weights (not trained for ReID).
        if not Path(weights).is_file():
            raise SystemExit(f"ReID weights not found: {weights}\n"
                             f"Download them with: python -m src.models.download_weights")
        warnings.filterwarnings("ignore", message="Cython evaluation")  # only affects torchreid benchmarks
        from torchreid.reid.utils import FeatureExtractor
        # Trained OSNet weights produce denormal floats, which are ~5x slower on CPU. Rounding them
        # to zero does not change the results in any meaningful way.
        torch.set_flush_denormal(True)
        with contextlib.redirect_stdout(io.StringIO()):  # hide torchreid's loading messages
            self.extractor = FeatureExtractor(model_name=model_name, model_path=weights,
                                              device="cpu", verbose=False)
        self.batch_size = batch_size

    def embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """One normalised vector per crop, shape (N, 512)."""
        out = []
        for i in range(0, len(crops_bgr), self.batch_size):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr[i:i + self.batch_size]]
            out.append(self.extractor(rgb).numpy())
        if not out:
            return np.zeros((0, DIM), np.float32)
        return normalise(np.concatenate(out).astype(np.float32))


def normalise(v: np.ndarray) -> np.ndarray:
    """L2-normalise vectors along the last axis."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def mean_vector(vectors: list[np.ndarray]) -> np.ndarray | None:
    """Normalised average of several crop vectors (None if there are none)."""
    return normalise(np.mean(vectors, axis=0)) if vectors else None
