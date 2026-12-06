"""Voice search: spoken Arabic -> Whisper transcript (shown to the operator, who can correct it)
-> the same Arabic text search. Audio is not stored, only the transcript.
"""
from __future__ import annotations

import io
import wave
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import resample_poly

if TYPE_CHECKING:   # heavy (transformers); only needed for type hints, keeps the dashboard quick to open
    from src.models.whisper import Whisper

SAMPLE_RATE = 16000   # what Whisper expects (same as src.models.whisper.SAMPLE_RATE)


def read_wav(data: bytes) -> np.ndarray:
    """WAV bytes (PCM 8/16/32-bit, any rate, mono or stereo) -> mono float32 at 16 kHz."""
    with wave.open(io.BytesIO(data)) as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if width == 1:
        audio = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width in (2, 4):
        dtype = np.int16 if width == 2 else np.int32
        audio = np.frombuffer(raw, dtype).astype(np.float32) / np.iinfo(dtype).max
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        g = np.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return audio


def transcribe(whisper: Whisper, wav_bytes: bytes) -> str:
    """Spoken Arabic (WAV) -> Arabic text."""
    return whisper.transcribe(read_wav(wav_bytes))
