"""RQ1: classify the outcome of the game just played from a post-game interview (labs L1, L2, L4).

Models (all evaluated with stratified 5-fold CV grouped by series, repeated over 3 seeds, and
with a temporal split):
    majority     DummyClassifier (most frequent class)
    count_nb     CountVectorizer + MultinomialNB                       (L2)
    tfidf_lr     TfidfVectorizer (1-2 grams) + LogisticRegression      (L1, L2)
    emb_lr       EmbeddingGemma2 document vectors + LogisticRegression (L1, L4)
Fine-tuned BERT and the zero-shot LLM are in bert_classify.py and llm_classify.py.

Each model is run on the three text versions (raw / NER-masked / NER+outcome-masked), which
answers the second half of RQ1: how much signal is left once explicit outcome words are gone.

Output: results/rq1_cv.csv           per fold, seed, model, text version, role subset
        results/rq1_summary.csv      mean ± std
        results/rq1_temporal.csv     train <= 2011, test >= 2012
        results/rq1_oof.parquet      out-of-fold probabilities (error analysis)
        results/rq1_top_features.csv strongest TF-IDF+LR features per text version

Usage:
    uv run python src/classify.py [--limit N] [--texts text_ner ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from common import PROCESSED, RESULTS, SEEDS, TEXT_VARIANTS, folds, metrics, subset, summarize, temporal_split

ROLE_SUBSETS = {"all": None, "players": "player", "coaches": "coach"}


def text_models(seed: int) -> dict:
    return {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "count_nb": lambda: make_pipeline(CountVectorizer(min_df=2), MultinomialNB()),
        "tfidf_lr": lambda: make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True),
            LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=seed),
        ),
    }


def emb_model(seed: int):
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed)


def load_embeddings(name: str, n: int) -> np.ndarray | None:
    path = PROCESSED / f"emb_rq1_{name}.npy"
    if not path.exists():
        return None
    e = np.load(path)
    return e if len(e) == n else None


def run_cv(docs: pd.DataFrame, texts: list[str], emb_ok: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = docs.won_game.to_numpy().astype(int)
    rows, oof_rows = [], []
    for text in texts:
        X = docs[text].to_numpy()
        E = load_embeddings(text, len(docs)) if emb_ok else None
        for seed in SEEDS:
            models = text_models(seed)
            names = list(models) + (["emb_lr"] if E is not None else [])
            oof = {m: np.zeros(len(docs)) for m in names}
            fold_id = np.zeros(len(docs), dtype=int)
            for f, (tr, te) in enumerate(folds(docs, y, seed)):
                fold_id[te] = f
                for m in names:
                    if m == "emb_lr":
                        clf = emb_model(seed).fit(E[tr], y[tr])
                        p = clf.predict_proba(E[te])[:, 1]
                    else:
                        clf = models[m]().fit(X[tr], y[tr])
                        p = clf.predict_proba(X[te])[:, 1]
                    oof[m][te] = p
                    for subset_name, role in ROLE_SUBSETS.items():
                        mask = np.ones(len(te), bool) if role is None else (docs.role.to_numpy()[te] == role)
                        if mask.sum() < 5:
                            continue
                        rows.append({"model": m, "text": text, "seed": seed, "fold": f, "subset": subset_name,
                                     **metrics(y[te][mask], p[mask])})
            for m in names:
                oof_rows.append(pd.DataFrame({"interview_id": docs.interview_id, "model": m, "text": text,
                                              "seed": seed, "fold": fold_id, "y": y, "prob": oof[m]}))
            print(f"  {text} seed {seed} done")
    return pd.DataFrame(rows), pd.concat(oof_rows, ignore_index=True)


def run_temporal(docs: pd.DataFrame, texts: list[str], emb_ok: bool) -> pd.DataFrame:
    y = docs.won_game.to_numpy().astype(int)
    tr, te = temporal_split(docs)
    rows = []
    for text in texts:
        X = docs[text].to_numpy()
        E = load_embeddings(text, len(docs)) if emb_ok else None
        for m, make in text_models(0).items():
            p = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            rows.append({"model": m, "text": text, **metrics(y[te], p)})
        if E is not None:
            p = emb_model(0).fit(E[tr], y[tr]).predict_proba(E[te])[:, 1]
            rows.append({"model": "emb_lr", "text": text, **metrics(y[te], p)})
    return pd.DataFrame(rows)


def top_features(docs: pd.DataFrame, texts: list[str], k: int = 40) -> pd.DataFrame:
    """Strongest TF-IDF+LR weights when fitted on all documents (interpretation, RQ3)."""
    y = docs.won_game.to_numpy().astype(int)
    rows = []
    for text in texts:
        pipe = text_models(0)["tfidf_lr"]().fit(docs[text], y)
        vocab = pipe[0].get_feature_names_out()
        w = pipe[1].coef_[0]
        for direction, idx in (("win", np.argsort(-w)[:k]), ("loss", np.argsort(w)[:k])):
            for rank, i in enumerate(idx, 1):
                rows.append({"text": text, "direction": direction, "rank": rank, "feature": vocab[i], "weight": w[i]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="approx. number of documents (whole series)")
    ap.add_argument("--texts", nargs="+", default=list(TEXT_VARIANTS))
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    docs = pd.read_parquet(PROCESSED / "rq1_docs.parquet")
    docs = subset(docs, args.limit)
    emb_ok = args.limit is None
    tag = f"_limit{args.limit}" if args.limit else ""
    print(f"RQ1: {len(docs)} documents, {docs.series_id.nunique()} series, win share {docs.won_game.mean():.3f}")

    cv, oof = run_cv(docs, args.texts, emb_ok)
    cv.to_csv(RESULTS / f"rq1_cv{tag}.csv", index=False)
    oof.to_parquet(RESULTS / f"rq1_oof{tag}.parquet", index=False)
    summary = summarize(cv, ["subset", "text", "model"])
    summary.to_csv(RESULTS / f"rq1_summary{tag}.csv", index=False)
    temporal = run_temporal(docs, args.texts, emb_ok)
    temporal.to_csv(RESULTS / f"rq1_temporal{tag}.csv", index=False)
    top_features(docs, args.texts).to_csv(RESULTS / f"rq1_top_features{tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary[summary.subset == "all"].to_string(index=False))
    print("temporal split:")
    print(temporal.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
