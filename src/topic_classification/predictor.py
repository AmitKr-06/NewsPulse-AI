from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification)


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "topic"


class TopicPredictor:
    """Predict news topics using the selected NB05 DistilBERT model."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None) -> None:

        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)

        config_path = self.model_dir / "topic_config.json"

        if not config_path.is_file():
            raise FileNotFoundError(f"Topic configuration not found: {config_path}")

        self.config = json.loads(config_path.read_text(encoding="utf-8"))

        self.labels = self.config["topics"]
        self.max_len = int(self.config["max_len"])

        if not self.labels:
            raise ValueError("Topic labels cannot be empty.")

        if len(self.labels) != len(set(self.labels)):
            raise ValueError("Duplicate topic labels detected.")

        selected_name = self.config["best_model"]

        # BEST_TOPIC in NB05 is expected to look like:
        # "B3 distilbert_sqrtweights".
        if selected_name.startswith("B3 "):
            selected_name = selected_name[3:]

        self.checkpoint_dir = self.model_dir / selected_name

        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"Selected topic checkpoint not found: "
                f"{self.checkpoint_dir}"
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir, local_files_only=True)

        self.model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint_dir, local_files_only=True)

        if self.model.config.num_labels != len(self.labels):
            raise ValueError("Model output classes do not match topic_config.json.")

        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, texts: str | Sequence[str]) -> dict | list[dict]:

        single = isinstance(texts, str)

        if single:
            items = [texts]
        elif isinstance(texts, Sequence):
            items = list(texts)
        else:
            raise TypeError("texts must be a string or sequence of strings.")

        if not items:
            return []

        if not all(isinstance(item, str) and item.strip() for item in items):
            raise ValueError("Every input must be a non-empty string.")

        encoded = self.tokenizer(items, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        logits = self.model(**encoded).logits

        probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        results = []

        for probs in probabilities:
            predicted_index = int(np.argmax(probs))
            top_indices = np.argsort(probs)[::-1][:2]

            results.append({
                "topic": self.labels[predicted_index],
                "confidence": round(
                    float(probs[predicted_index]), 4
                ),
                "probs": {
                    label: round(float(prob), 4)
                    for label, prob in zip(self.labels, probs)
                },
                "top_2": [
                    {
                        "topic": self.labels[int(index)],
                        "confidence": round(
                            float(probs[index]), 4
                        ),
                    }
                    for index in top_indices
                ],
            })

        return results[0] if single else results
