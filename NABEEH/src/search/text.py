"""Arabic text search: description -> English -> CLIP text vector -> compare with each person's
CLIP image vector (`tracks.clip_vector`). Expected to be the weakest search (small, blurry crops).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:   # heavy (transformers); only needed for type hints, keeps the dashboard quick to open
    from src.models.clip import CLIP
    from src.models.translate import Translator


def to_prompt(english: str, template: str) -> str:
    """Put the translated description into the CLIP prompt template, e.g. 'a photo of {}'."""
    text = english.strip().rstrip(".")
    return template.format(text[:1].lower() + text[1:])


def english_vector(clip: CLIP, english: str, template: str) -> np.ndarray:
    return clip.embed_texts([to_prompt(english, template)])[0]


def query(translator: Translator, clip: CLIP, arabic: str, template: str) -> tuple[str, np.ndarray]:
    """Arabic description -> (English translation shown to the operator, CLIP text vector)."""
    english = translator([arabic])[0]
    return english, english_vector(clip, english, template)
