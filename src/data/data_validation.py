"""Input and dataset validation utilities."""
import pandas as pd
from src.data.schemas import DATASET_SCHEMAS, VALID_SPLITS

def validate_text(text) -> bool:
    """Check whether an input contains usable text."""
    return isinstance(text, str) and bool(text.strip())

def validate_dataframe(df: pd.DataFrame, dataset: str, require_split: bool = False) -> dict:
    """
    Validate a dataset before preprocessing or model execution.

    Returns a validation report.
    Raises ValueError when required data is invalid.
    """
    if dataset not in DATASET_SCHEMAS:
        raise ValueError(f"Unknown dataset: {dataset}. " f"Expected one of {list(DATASET_SCHEMAS)}")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset is empty")

    schema = DATASET_SCHEMAS[dataset]
    required = list(schema["required_columns"])

    if require_split:
        required.append("split")

    missing_columns = [
        column for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"{dataset}: missing required columns: {missing_columns}")

    text_column = schema["text_column"]
    invalid_text = ~df[text_column].map(validate_text)

    if invalid_text.any():
        raise ValueError(
            f"{dataset}: {int(invalid_text.sum())} rows "
            f"contain missing or empty text"
        )

    if require_split:
        invalid_splits = (set(df["split"].dropna().unique()) - VALID_SPLITS)

        if df["split"].isna().any() or invalid_splits:
            raise ValueError(f"{dataset}: invalid split values: {invalid_splits}")

    return {
        "dataset": dataset,
        "valid": True,
        "rows": len(df),
        "text_column": text_column,
        "missing_values": int(df[required].isna().sum().sum()),
        "columns": list(df.columns),
    }