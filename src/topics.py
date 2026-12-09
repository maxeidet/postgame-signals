"""RQ3: what distinguishes winners' and losers' language, and how does it evolve over a series?

Lab techniques:
    L4  gensim LDA on spaCy-preprocessed post-game interviews (lowercase, no stop words,
        alphabetic tokens of >= 3 characters, as in the lab); number of topics chosen by
        held-out perplexity; topic shares compared between wins and losses and over game
        numbers (series phases).
    L1  distinctive TF-IDF keywords: mean TF-IDF of winners minus losers, overall and per
        series phase.
    L4  k-means clusters and a t-SNE map of the EmbeddingGemma2 document vectors (if computed),
        with the win share and top TF-IDF terms of each cluster.

Input:  data/processed/rq1_docs.parquet (+ emb_rq1_text_ner.npy if present)
Output: results/lda_perplexity.csv, lda_topics.csv, lda_doc_topics.parquet,
        lda_by_outcome.csv (topic share wins vs losses with bootstrap CI over series),
        lda_by_phase.csv, keywords_win_loss.csv, clusters.csv, tsne_rq1.parquet

Usage:
    uv run python src/topics.py [--k 10] [--limit N]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import spacy
from gensim.corpora.dictionary import Dictionary
from gensim.models import LdaModel
from sklearn.feature_extraction.text import TfidfVectorizer

from common import PROCESSED, RESULTS, subset

TEXT = "text_ner"  # outcome words are kept here: RQ3 asks *what* differs, explicit words included
K_GRID = (5, 8, 10, 12, 15, 20)
# Interview filler that dominates every topic otherwise.
DOMAIN_STOP = {
    "yeah", "think", "know", "guys", "game", "games", "going", "got", "get", "gets", "getting", "just", "like",
    "really", "lot", "obviously", "thing", "things", "way", "little", "bit", "want", "good", "right", "sure",
    "kind", "pretty", "mean", "time", "come", "came", "team", "play", "played", "playing", "person", "place",
    "org", "name", "outcome", "score", "tonight", "today", "said", "says", "say", "look", "night",
}


def phase(game_no: int) -> str:
    return "early (1-2)" if game_no <= 2 else ("middle (3-4)" if game_no <= 4 else "late (5-7)")


def preprocess(texts: list[str]) -> list[list[str]]:
    nlp = spacy.load("en_core_web_md", disable=["parser", "ner", "lemmatizer"])
    nlp.max_length = 2_000_000
    docs = []
    for doc in nlp.pipe(texts, batch_size=64):
        docs.append([t.lower_ for t in doc if t.is_alpha and not t.is_stop and len(t) >= 3
                     and t.lower_ not in DOMAIN_STOP])
    return docs


def train_lda(corpus, dictionary, k: int, passes: int, seed: int = 0) -> LdaModel:
    return LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, passes=passes, alpha="auto",
                    eta="auto", random_state=seed, eval_every=None)


def choose_k(corpus, dictionary, passes: int, rng) -> tuple[int, pd.DataFrame]:
    idx = rng.permutation(len(corpus))
    cut = int(0.8 * len(corpus))
    train = [corpus[i] for i in idx[:cut]]
    held = [corpus[i] for i in idx[cut:]]
    rows = []
    for k in K_GRID:
        m = train_lda(train, dictionary, k, passes)
        bound = m.log_perplexity(held)  # per-word likelihood bound
        rows.append({"k": k, "log_perplexity_bound": bound, "perplexity": float(np.exp2(-bound))})
        print(f"  k={k}: held-out perplexity {rows[-1]['perplexity']:.1f}")
    df = pd.DataFrame(rows)
    # smallest k within 2% of the best perplexity: favours interpretable, compact models
    best = df.perplexity.min()
    return int(df[df.perplexity <= best * 1.02].k.min()), df


def bootstrap_diff(values: np.ndarray, won: np.ndarray, series: np.ndarray, rng, n=1000):
    """Mean(win) - mean(loss) with a 95% bootstrap CI that resamples whole series."""
    uniq = np.unique(series)
    groups = {s: np.flatnonzero(series == s) for s in uniq}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([groups[s] for s in rng.choice(uniq, len(uniq))])
        w = won[idx]
        if w.all() or (~w).all():
            continue
        diffs.append(values[idx][w].mean() - values[idx][~w].mean())
    return values[won].mean() - values[~won].mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def keywords(docs: pd.DataFrame, k: int = 30) -> pd.DataFrame:
    vec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.8, sublinear_tf=True, token_pattern=r"(?u)\b[a-z][a-z']{2,}\b")
    X = vec.fit_transform(docs[TEXT].str.lower())
    vocab = vec.get_feature_names_out()
    rows = []
    groups = {"all": np.ones(len(docs), bool)}
    for ph in ("early (1-2)", "middle (3-4)", "late (5-7)"):
        groups[ph] = (docs.phase == ph).to_numpy()
    won = docs.won_game.to_numpy()
    for name, g in groups.items():
        diff = np.asarray(X[g & won].mean(0)).ravel() - np.asarray(X[g & ~won].mean(0)).ravel()
        for direction, order in (("win", np.argsort(-diff)), ("loss", np.argsort(diff))):
            for rank, i in enumerate(order[:k], 1):
                rows.append({"group": name, "direction": direction, "rank": rank, "term": vocab[i], "diff": diff[i]})
    return pd.DataFrame(rows)


def clusters(docs: pd.DataFrame, n_clusters: int = 8) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    path = PROCESSED / f"emb_rq1_{TEXT}.npy"
    if not path.exists():
        return None
    E = np.load(path)
    if len(E) != len(docs):
        return None
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE

    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=0).fit(E)
    vec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.8, sublinear_tf=True)
    X = vec.fit_transform(docs[TEXT])
    vocab = vec.get_feature_names_out()
    rows = []
    for c in range(n_clusters):
        m = km.labels_ == c
        top = np.argsort(-np.asarray(X[m].mean(0)).ravel())[:12]
        rows.append({"cluster": c, "n": int(m.sum()), "win_share": docs.won_game[m].mean(),
                     "coach_share": (docs.role[m] == "coach").mean(), "top_terms": ", ".join(vocab[top])})
    xy = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(E)
    tsne = pd.DataFrame({"interview_id": docs.interview_id, "x": xy[:, 0], "y": xy[:, 1], "cluster": km.labels_,
                         "won_game": docs.won_game, "role": docs.role})
    return pd.DataFrame(rows), tsne


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=None, help="number of topics (default: chosen by perplexity)")
    ap.add_argument("--passes", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    docs = subset(pd.read_parquet(PROCESSED / "rq1_docs.parquet"), args.limit)
    docs["phase"] = docs.game_no.map(phase)
    tag = f"_limit{args.limit}" if args.limit else ""

    tokens = preprocess(docs[TEXT].tolist())
    dictionary = Dictionary(tokens)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(t) for t in tokens]

    if args.k:
        k, perp = args.k, pd.DataFrame()
    else:
        k, perp = choose_k(corpus, dictionary, args.passes, rng)
        perp.to_csv(RESULTS / f"lda_perplexity{tag}.csv", index=False)
    print(f"LDA with k={k}")
    lda = train_lda(corpus, dictionary, k, args.passes)

    topics = pd.DataFrame([{"topic": t, "top_words": ", ".join(w for w, _ in lda.show_topic(t, 15))} for t in range(k)])
    theta = np.zeros((len(docs), k))
    for i, bow in enumerate(corpus):
        for t, p in lda.get_document_topics(bow, minimum_probability=0):
            theta[i, t] = p
    dt = pd.DataFrame(theta, columns=[f"topic_{t}" for t in range(k)])
    dt.insert(0, "interview_id", docs.interview_id.to_numpy())
    dt.to_parquet(RESULTS / f"lda_doc_topics{tag}.parquet", index=False)

    won = docs.won_game.to_numpy()
    series = docs.series_id.to_numpy()
    rows = []
    for t in range(k):
        d, lo, hi = bootstrap_diff(theta[:, t], won, series, rng)
        rows.append({"topic": t, "share_win": theta[won, t].mean(), "share_loss": theta[~won, t].mean(),
                     "diff": d, "ci_low": lo, "ci_high": hi})
    by_out = pd.DataFrame(rows).merge(topics, on="topic").sort_values("diff")
    by_out.to_csv(RESULTS / f"lda_by_outcome{tag}.csv", index=False)
    topics.to_csv(RESULTS / f"lda_topics{tag}.csv", index=False)

    ph = dt.drop(columns="interview_id").assign(phase=docs.phase.to_numpy(), won=won, game_no=docs.game_no.to_numpy())
    by_phase = ph.groupby(["game_no", "won"]).mean(numeric_only=True).reset_index()
    by_phase.to_csv(RESULTS / f"lda_by_phase{tag}.csv", index=False)

    kw = keywords(docs)
    kw.to_csv(RESULTS / f"keywords_win_loss{tag}.csv", index=False)
    cl = clusters(docs) if not args.limit else None
    if cl is not None:
        cl[0].to_csv(RESULTS / "clusters.csv", index=False)
        cl[1].to_parquet(RESULTS / "tsne_rq1.parquet", index=False)

    pd.set_option("display.width", 220, "display.max_colwidth", 110)
    print(by_out[["topic", "share_win", "share_loss", "diff", "ci_low", "ci_high", "top_words"]].round(3).to_string(index=False))
    a = kw[kw.group == "all"]
    for d in ("win", "loss"):
        print(f"{d}: " + ", ".join(a[a.direction == d].term.head(25)))
    if cl is not None:
        print(cl[0].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
