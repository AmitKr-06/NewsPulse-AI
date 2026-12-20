"""Expected dataset structures for NewsPulse-AI."""

DATASET_SCHEMAS = {
    "nosible": {
        "required_columns": ["text", "label", "netloc"],
        "text_column": "text",
        "label_column": "label",
    },

    "news": {
        "required_columns": ["title", "topic"],
        "text_column": "title",
        "label_column": "topic",
    },

    "finentity": {
        "required_columns": ["content", "annotations"],
        "text_column": "content",
        "label_column": "annotations",
    },
}

VALID_SPLITS = {"train", "val", "test"}