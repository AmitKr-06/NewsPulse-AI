"""Fine-tuned Hugging Face NER model loader."""

import torch
from transformers import pipeline

def load_ner_pipeline(model_path, device=None):
    """Load the saved fine-tuned organization NER model."""

    if device is None:
        device = 0 if torch.cuda.is_available() else -1

    model_path = str(model_path)

    return pipeline(
        "token-classification",
        model=model_path,
        tokenizer=model_path,
        aggregation_strategy="simple",
        device=device,
    )