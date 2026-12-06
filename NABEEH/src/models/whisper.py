"""Speech -> Arabic text (pretrained Whisper, via transformers)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")   # privacy: no usage pings to Hugging Face

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

SAMPLE_RATE = 16000   # Whisper listens at 16 kHz; it hears at most 30 s at a time


class Whisper:
    def __init__(self, model_name: str, language: str = "arabic", min_rms: float = 0.005):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).eval()
        self.model.generation_config.max_length = 200   # plenty for a description; stops runaway output
        self.language = language
        self.min_rms = min_rms

    @torch.no_grad()
    def transcribe(self, audio: np.ndarray) -> str:
        """Mono float32 audio at 16 kHz -> Arabic text (in Arabic, not translated).

        Near-silent audio returns "": on silence Whisper invents text (e.g. one word repeated).
        """
        if audio.size == 0 or float(np.sqrt(np.mean(audio ** 2))) < self.min_rms:
            return ""
        features = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        ids = self.model.generate(features, language=self.language, task="transcribe")
        return self.processor.batch_decode(ids, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()
