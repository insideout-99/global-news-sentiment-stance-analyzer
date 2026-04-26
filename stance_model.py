from typing import Iterable, List, Tuple
from functools import lru_cache

import pandas as pd
from transformers import pipeline


MODEL_NAME = "facebook/bart-large-mnli"
STANCE_LABELS = ["supportive", "neutral", "oppositional"]


def build_input_text(df: pd.DataFrame) -> List[str]:
    """Build short classification text from headline + description."""
    headline = (
        df["Headline"].fillna("").astype(str)
        if "Headline" in df.columns
        else pd.Series([""] * len(df))
    )
    description = (
        df["Description"].fillna("").astype(str)
        if "Description" in df.columns
        else pd.Series([""] * len(df))
    )
    texts = (headline + " " + description).str.strip().tolist()
    return [text if text else "No text provided" for text in texts]


def _chunks(items: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


@lru_cache(maxsize=1)
def get_stance_classifier():
    """
    Load and cache the zero-shot classifier once per process.
    """
    return pipeline("zero-shot-classification", model=MODEL_NAME, device=-1)


def predict_stance(
    texts: List[str], labels: List[str] | None = None, batch_size: int = 32
) -> Tuple[List[str], List[float]]:
    """
    Run zero-shot stance classification for a list of texts.
    Returns (predicted_label, confidence_score) for each text.
    """
    if labels is None:
        labels = STANCE_LABELS

    classifier = get_stance_classifier()

    predicted_labels: List[str] = []
    predicted_scores: List[float] = []

    for batch in _chunks(texts, batch_size):
        results = classifier(
            batch, candidate_labels=labels, multi_label=False, truncation=True
        )
        if isinstance(results, dict):
            results = [results]

        for result in results:
            predicted_labels.append(result["labels"][0])
            predicted_scores.append(float(result["scores"][0]))

    return predicted_labels, predicted_scores
