"""Shared paths, model locations, cross-validation and metrics for the analysis scripts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"

TEXT_VARIANTS = ("text_raw", "text_ner", "text_ner_outcome")
SEEDS = (0, 1, 2)
N_FOLDS = 5
# Temporal split: train on the older series, test on the newer ones.
TEMPORAL_CUTOFF = 2011  # train: year <= 2011, test: year >= 2012

# Models: the course lab computers have local copies under /courses/TDDE16/models.
LIU_MODELS = Path("/courses/TDDE16/models")
EMBEDDING_MODEL = "google/embeddinggemma-2"
BERT_MODEL = "google-bert/bert-base-uncased"
LLM_MODEL = "google/gemma-4-12B-it"
LLM_MODEL_LIU = "gemma-4-12B-it-bnb-nf4"
LLM_MODEL_SMALL = "google/gemma-4-E2B-it"


def model_path(name: str, liu_name: str | None = None) -> str:
    """Prefer the copy on the LiU lab computers, else download from the Hugging Face hub."""
    for cand in (LIU_MODELS / (liu_name or name), LIU_MODELS / name.split("/")[-1]):
        if cand.exists():
            return str(cand)
    return name


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def folds(df: pd.DataFrame, y: np.ndarray, seed: int, n_folds: int = N_FOLDS):
    """Stratified folds grouped by series: no series is split between train and test."""
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(df, y, groups=df.series_id))


def temporal_split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train = np.flatnonzero(df.year.to_numpy() <= TEMPORAL_CUTOFF)
    test = np.flatnonzero(df.year.to_numpy() > TEMPORAL_CUTOFF)
    return train, test


def metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    """Binary metrics from P(y = 1)."""
    y = np.asarray(y).astype(int)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    pred = (prob >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "log_loss": log_loss(y, prob, labels=[0, 1]),
        "n": len(y),
    }
    out["auc"] = roc_auc_score(y, prob) if len(set(y)) == 2 else np.nan
    return out


def summarize(cv: pd.DataFrame, by: list[str], cols=("macro_f1", "auc", "accuracy", "log_loss")) -> pd.DataFrame:
    g = cv.groupby(by)[list(cols)]
    s = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    return s.reset_index()


def subset(df: pd.DataFrame, n: int | None, seed: int = 0) -> pd.DataFrame:
    """Random sample of whole series (keeps grouping intact) with roughly n documents."""
    if not n or n >= len(df):
        return df
    series = df.series_id.drop_duplicates().sample(frac=1, random_state=seed)
    sizes = df.groupby("series_id").size().loc[series].cumsum()
    keep = sizes.index[: max(6, int((sizes <= n).sum()) + 1)]
    return df[df.series_id.isin(keep)].reset_index(drop=True)
