"""Arabic -> English translation (pretrained MarianMT, Helsinki-NLP opus-mt-ar-en)."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")   # privacy: no usage pings to Hugging Face

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Translator:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> list[str]:
        """Translate a batch of Arabic texts."""
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        out = self.model.generate(**batch, num_beams=4)   # the model's own length limit (512) is plenty
        return [t.strip() for t in self.tokenizer.batch_decode(out, skip_special_tokens=True)]
