"""Dense document embeddings with EmbeddingGemma2 (labs L1, L4).

Sparse representations (counts, TF-IDF) are fitted inside each cross-validation fold in
classify.py / predict_future.py to avoid leakage; only the (unsupervised, pre-trained)
dense embeddings are computed once here and cached.

Long documents are split into chunks of ~CHUNK_WORDS words; the document vector is the
mean of its (normalized) chunk vectors.

Output: data/processed/emb_{rq1,rq2}_{text_raw,text_ner,text_ner_outcome}.npy
        (rows aligned with rq1_docs.parquet / rq2_docs.parquet)

Usage:
    uv run python src/represent.py [--docs rq1 rq2] [--texts text_ner ...] [--limit N]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common import EMBEDDING_MODEL, PROCESSED, TEXT_VARIANTS, device, model_path

CHUNK_WORDS = 300


def chunks(text: str, size: int = CHUNK_WORDS) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, max(len(words), 1), size)] or [""]


def load_model():
    from sentence_transformers import SentenceTransformer

    name = model_path(EMBEDDING_MODEL)
    print(f"Loading embedding model: {name} on {device()}")
    return SentenceTransformer(
        name, device=device(), config_kwargs={"vision_config": None, "audio_config": None}
    )


def embed_docs(model, texts: list[str], batch_size: int = 16) -> np.ndarray:
    pieces, owner = [], []
    for i, t in enumerate(texts):
        for c in chunks(t):
            pieces.append(c)
            owner.append(i)
    prompt = "Classification" if "Classification" in (model.prompts or {}) else None
    vecs = model.encode(pieces, batch_size=batch_size, prompt_name=prompt, normalize_embeddings=True,
                        show_progress_bar=True, convert_to_numpy=True)
    owner = np.asarray(owner)
    out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
    np.add.at(out, owner, vecs)
    out /= np.bincount(owner, minlength=len(texts))[:, None]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="+", default=["rq1", "rq2"])
    ap.add_argument("--texts", nargs="+", default=list(TEXT_VARIANTS))
    ap.add_argument("--limit", type=int, default=None, help="embed only the first N documents (testing)")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    model = load_model()
    for d in args.docs:
        docs = pd.read_parquet(PROCESSED / f"{d}_docs.parquet")
        if args.limit:
            docs = docs.head(args.limit)
        for t in args.texts:
            out = PROCESSED / f"emb_{d}_{t}.npy"
            t0 = time.time()
            emb = embed_docs(model, docs[t].tolist(), args.batch_size)
            if args.limit:
                out = out.with_name(out.stem + f"_limit{args.limit}.npy")
            np.save(out, emb)
            print(f"{out.name}: {emb.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
