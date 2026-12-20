
"""Production financial sentiment inference using the NB04 FinBERT model."""

import json, torch
from collections.abc import Sequence
from pathlib import Path
from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

from src.preprocessing.text_cleaner import clean_text

ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_DIR = (ROOT_DIR / "models" / "sentiment" / "best_model")


class SentimentPredictor:
    """
    Predict article-level financial sentiment.

    Supported labels:
        negative
        neutral
        positive

    Uses:
        - Fine-tuned FinBERT from NB04
        - NB02 text cleaning
        - NB04 temperature scaling
    """

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str | None = None, batch_size: int = 32) -> None:

        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Sentiment model directory not found: " f"{self.model_dir}")

        config_path = self.model_dir / "inference_config.json"

        if not config_path.exists():
            raise FileNotFoundError(f"Missing inference configuration: {config_path}")
        with config_path.open("r", encoding="utf-8") as file:
            self.config = json.load(file)

        if self.config.get("kind") != "transformer":
            raise ValueError("This predictor currently supports transformer models only.")

        self.labels = self.config["labels"]
        self.max_length = int(self.config["max_len"])
        self.temperature = float(self.config["temperature"])

        if len(self.labels) != 3:
            raise ValueError(f"Expected three sentiment labels, got: {self.labels}")

        if self.temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        if self.max_length <= 0:
            raise ValueError("Maximum sequence length must be positive.")

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.batch_size = batch_size

        # Automatically select GPU when available.
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available.")

        # Load the locally saved tokenizer.
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)

        # Load the locally saved fine-tuned FinBERT model.
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)

        self.model.to(self.device)
        self.model.eval()

        if self.model.config.num_labels != len(self.labels):
            raise ValueError("Model output classes do not match inference configuration.")

    def _prepare_texts(self, texts: Sequence[str]) -> list[str]:
        """Apply the same text cleaning used during NB04 inference."""

        cleaned = []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"Input at index {index} must be a string.")

            if not text.strip():
                raise ValueError(f"Input at index {index} is empty.")

            # Reuse NB02 cleaning rather than duplicate its logic.
            cleaned_text = clean_text(text)

            if not cleaned_text:
                raise ValueError(f"Input at index {index} became empty after cleaning.")
            cleaned.append(cleaned_text)
        return cleaned

    def _predict_batch(self, texts: list[str]) -> list[dict]:
        """Run calibrated sentiment inference for one batch."""

        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            outputs = self.model(**encoded)

            # NB04 temperature scaling.
            probabilities = torch.softmax(outputs.logits / self.temperature, dim=-1)
        probabilities = probabilities.cpu().numpy()
        results = []

        for row in probabilities:
            predicted_index = int(row.argmax())
            result = {
                "label": self.labels[predicted_index],
                "confidence": round(
                    float(row[predicted_index]), 4
                ),
                "probs": {
                    label: round(float(row[index]), 4)
                    for index, label in enumerate(self.labels)
                },
            }

            results.append(result)

        return results

    def predict(self, texts: str | Sequence[str]) -> dict | list[dict]:
        """
        Predict sentiment for one article or multiple articles.

        Single input:
            predict("Company revenue increased.")

        Batch input:
            predict(["Article one.", "Article two."])

        Returns:
            A dictionary for single input.
            A list of dictionaries for batch input.
        """

        single_input = isinstance(texts, str)

        if single_input:
            input_texts = [texts]
        else:
            try:
                input_texts = list(texts)
            except TypeError as exc:
                raise TypeError("Input must be a string or a sequence of strings.") from exc

        if not input_texts:
            return []
        cleaned_texts = self._prepare_texts(input_texts)
        results = []

        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]

            results.extend(self._predict_batch(batch))
        return results[0] if single_input else results
