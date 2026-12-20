from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from src.entity_sentiment.model import TargetClassifier


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "target_sentiment"
DEFAULT_BASE_MODEL_DIR = ROOT_DIR / "models" / "sentiment" / "best_model"


class TargetSentimentPredictor:
    """Predict sentiment toward a specific entity in financial news."""

    def __init__(self, model_dir: str | Path | None = None, base_model_dir: str | Path | None = None, device: str | None = None) -> None:

        self.model_dir = Path(model_dir or DEFAULT_MODEL_DIR)
        self.base_model_dir = Path(base_model_dir or DEFAULT_BASE_MODEL_DIR)

        config_path = self.model_dir / "target_config.json"

        if not config_path.is_file():
            raise FileNotFoundError(f"Target configuration not found: {config_path}")

        self.config = json.loads(config_path.read_text(encoding="utf-8"))

        self.labels = self.config["classes"]
        self.max_len = int(self.config["max_len"])
        self.marker = self.config["marker"]

        if self.labels != ["negative", "neutral", "positive"]:
            raise ValueError(f"Unexpected target sentiment labels: {self.labels}")

        if self.max_len != 160:
            raise ValueError(f"Expected max_len=160, received {self.max_len}")

        if self.marker != "[[ entity ]]":
            raise ValueError(f"Unexpected target marker: {self.marker}")

        if not self.base_model_dir.is_dir():
            raise FileNotFoundError(f"NB04 base model not found: {self.base_model_dir}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_dir, local_files_only=True)

        # Notebook stores the selected seed-42 checkpoint as
        # the first token of BEST_NAME followed by .pt.
        checkpoint_name = (self.config["best_target_model"].split()[0] + ".pt")

        self.checkpoint_path = self.model_dir / checkpoint_name

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Target checkpoint not found: {self.checkpoint_path}")

        self.model = TargetClassifier(ckpt=str(self.base_model_dir), pool="cls+span", n=len(self.labels), drop=0.1)

        try:
            state_dict = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(self.checkpoint_path, map_location="cpu")

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def _prepare_item(self, item: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:

        text = item.get("text")
        entity = item.get("entity")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        if not isinstance(entity, str) or not entity.strip():
            raise ValueError("entity must be a non-empty string.")

        start = item.get("start")
        end = item.get("end")

        if start is None or end is None:
            start = text.lower().find(entity.lower())

            if start < 0:
                raise ValueError(f"Entity {entity!r} not found in the supplied text.")

            end = start + len(entity)

        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
        ):
            raise ValueError("start and end must be integer offsets.")

        if not (0 <= start < end <= len(text)):
            raise ValueError("Invalid entity span.")

        actual_entity = text[start:end]

        if actual_entity.lower() != entity.lower():
            raise ValueError("Entity does not match the supplied text offsets.")

        # Insert the notebook's target markers around the entity.
        marked_text = (text[:start] + "[[ " + text[start:end] + " ]]" + text[end:])

        marked_start = start + 3
        marked_end = end + 3

        encoded = self.tokenizer(
            marked_text,
            truncation=True,
            max_length=self.max_len,
            return_offsets_mapping=True,
        )

        offsets = encoded.pop("offset_mapping")

        span_mask = [
            int(
                token_end > token_start
                and token_start < marked_end
                and token_end > marked_start
            )
            for token_start, token_end in offsets
        ]

        if not any(span_mask):
            raise ValueError("Target entity was truncated or could not be aligned.")

        return (
            torch.tensor(encoded["input_ids"], dtype=torch.long),
            torch.tensor(span_mask, dtype=torch.long),
        )

    @torch.inference_mode()
    def predict(self, text: str | Sequence[dict[str, Any]], entity: str | None = None, start: int | None = None, end: int | None = None) -> dict[str, Any] | list[dict[str, Any]]:

        if isinstance(text, str):
            if entity is None:
                raise ValueError("entity is required for single-text prediction.")

            items = [{
                "text": text,
                "entity": entity,
                "start": start,
                "end": end,
            }]

            single = True

        elif isinstance(text, Sequence):
            items = list(text)
            single = False

            if not all(isinstance(item, dict) for item in items):
                raise TypeError("Every batch item must be a dictionary.")

        else:
            raise TypeError("text must be a string or sequence of dictionaries.")

        if not items:
            return []

        prepared = [self._prepare_item(item) for item in items]

        ids = pad_sequence(
            [item[0] for item in prepared],
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )

        spans = pad_sequence(
            [item[1] for item in prepared],
            batch_first=True,
            padding_value=0,
        )

        attention = (ids != self.tokenizer.pad_token_id).long()

        ids = ids.to(self.device)
        spans = spans.to(self.device)
        attention = attention.to(self.device)

        logits = self.model(ids=ids, att=attention, sp=spans)

        probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        results = []

        for item, probs in zip(items, probabilities):
            predicted_index = int(np.argmax(probs))

            results.append({
                "entity": item["entity"],
                "label": self.labels[predicted_index],
                "confidence": round(
                    float(probs[predicted_index]), 4
                ),
                "probs": {
                    label: round(float(prob), 4)
                    for label, prob in zip(self.labels, probs)
                },
            })

        return results[0] if single else results
