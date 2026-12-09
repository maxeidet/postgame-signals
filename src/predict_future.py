"""RQ2: does interview language after game k predict the next game / the series beyond the series state?

Unit: a pair of teams after game k of a series (k = 0 is media day before game 1). Each pair
gives two mirrored rows, one per team: features are "team minus opponent", the target is
whether the team won (pairwise formulation; both rows stay in the same fold).

Models (logistic regression without intercept, grouped CV by series, 3 seeds; labs L1, L2, L4):
    state         signed series state after game k (leading/trailing x state) + home ice next game
    text_tfidf    TF-IDF(team) - TF-IDF(opponent)
    text_emb      embedding(team) - embedding(opponent)
    state+tfidf   state features + out-of-fold logit of text_tfidf (stacking)
    state+emb     state features + out-of-fold logit of text_emb (stacking)

Targets: won_next_game, won_series (only while the series is still undecided).

Output: results/rq2_cv.csv, rq2_summary.csv, rq2_oof.parquet,
        rq2_bootstrap.csv (paired bootstrap over series: AUC(state+text) - AUC(state)),
        rq2_by_k.csv (AUC per game number k)

Usage:
    uv run python src/predict_future.py [--limit N] [--texts text_ner]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import PROCESSED, RESULTS, SEEDS, TEXT_VARIANTS, folds, metrics, subset, summarize

TARGETS = ("won_next_game", "won_series")
N_BOOT = 2000


def make_pairs(docs: pd.DataFrame) -> pd.DataFrame:
    """Keep (series, k) where both teams have text; attach the opponent's document."""
    opp = docs[["series_id", "k", "team"] + list(TEXT_VARIANTS) + ["doc_row"]].rename(
        columns={"team": "opponent", **{t: f"opp_{t}" for t in TEXT_VARIANTS}, "doc_row": "opp_doc_row"}
    )
    pairs = docs.merge(opp, on=["series_id", "k", "opponent"])
    return pairs.sort_values(["series_id", "k", "team"]).reset_index(drop=True)


def state_matrix(p: pd.DataFrame) -> np.ndarray:
    """Antisymmetric series-state features: one signed indicator per unordered state
    (leader wins, trailer wins), +1 if the team leads and -1 if it trails, plus home ice in
    game k+1 as +1/-1. Tied states only carry the home-ice feature."""
    states = [(a, b) for a in range(1, 4) for b in range(a)]  # (1,0), (2,0), (2,1), (3,0), ...
    idx = {s: i for i, s in enumerate(states)}
    X = np.zeros((len(p), len(states) + 1))
    for r, (w, o) in enumerate(zip(p.wins_after.astype(int), p.opp_wins_after.astype(int))):
        if w > o:
            X[r, idx[(w, o)]] = 1.0
        elif o > w:
            X[r, idx[(o, w)]] = -1.0
    X[:, -1] = np.where(p.home_next.fillna(False).astype(bool), 1.0, -1.0)
    return X


class TextDiff:
    """Fit a TF-IDF vocabulary on the training documents and return team-minus-opponent vectors."""

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=50000)

    def fit(self, a, b):
        self.vec.fit(np.concatenate([a, b]))
        return self

    def transform(self, a, b):
        return self.vec.transform(a) - self.vec.transform(b)


def lr(C=1.0, seed=0):
    # No intercept: with team-minus-opponent features the mirrored row then gets exactly 1 - p,
    # which keeps the pairwise model consistent (an intercept makes CV estimates biased).
    return LogisticRegression(C=C, max_iter=3000, fit_intercept=False, random_state=seed)


def text_features(kind, p, text, E, tr, te):
    """Return (X_train, X_test) for the text model of the given kind."""
    if kind == "tfidf":
        a, b = p[text].to_numpy(), p[f"opp_{text}"].to_numpy()
        td = TextDiff().fit(a[tr], b[tr])
        return td.transform(a[tr], b[tr]), td.transform(a[te], b[te])
    D = E[p.doc_row.to_numpy()] - E[p.opp_doc_row.to_numpy()]
    return D[tr], D[te]


def text_prob(kind, p, text, E, y, tr, te, seed, C):
    Xtr, Xte = text_features(kind, p, text, E, tr, te)
    return lr(C, seed).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]


def inner_oof(kind, p, text, E, y, tr, seed, C):
    """Out-of-fold text probabilities inside the training fold (for stacking without leakage)."""
    out = np.zeros(len(tr))
    for itr, ite in GroupKFold(n_splits=4).split(tr, groups=p.series_id.to_numpy()[tr]):
        out[ite] = text_prob(kind, p, text, E, y, tr[itr], tr[ite], seed, C)
    return out


def logit(q):
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def run(p: pd.DataFrame, texts, E_by_text, target) -> tuple[list, list]:
    y = p[target].to_numpy().astype(int)
    S = state_matrix(p)
    rows, oofs = [], []
    C_TEXT = {"tfidf": 4.0, "emb": 1.0}
    for seed in SEEDS:
        fold_list = folds(p, y, seed)
        # state only (independent of text version)
        oof_state = np.zeros(len(p))
        for tr, te in fold_list:
            oof_state[te] = lr(1.0, seed).fit(S[tr], y[tr]).predict_proba(S[te])[:, 1]
        preds = {("state", "-"): oof_state}
        for text in texts:
            E = E_by_text.get(text)
            kinds = ["tfidf"] + (["emb"] if E is not None else [])
            for kind in kinds:
                oof_t, oof_st = np.zeros(len(p)), np.zeros(len(p))
                for tr, te in fold_list:
                    oof_t[te] = text_prob(kind, p, text, E, y, tr, te, seed, C_TEXT[kind])
                    z_tr = logit(inner_oof(kind, p, text, E, y, tr, seed, C_TEXT[kind]))
                    stk = lr(1.0, seed).fit(np.column_stack([S[tr], z_tr]), y[tr])
                    oof_st[te] = stk.predict_proba(np.column_stack([S[te], logit(oof_t[te])]))[:, 1]
                preds[(f"text_{kind}", text)] = oof_t
                preds[(f"state+{kind}", text)] = oof_st
        fold_id = np.zeros(len(p), int)
        for f, (tr, te) in enumerate(fold_list):
            fold_id[te] = f
            for (m, text), q in preds.items():
                rows.append({"target": target, "model": m, "text": text, "seed": seed, "fold": f,
                             **metrics(y[te], q[te])})
        for (m, text), q in preds.items():
            oofs.append(pd.DataFrame({"series_id": p.series_id, "k": p.k, "team": p.team, "target": target,
                                      "model": m, "text": text, "seed": seed, "fold": fold_id, "y": y, "prob": q}))
        print(f"  {target} seed {seed} done")
    return rows, oofs


def bootstrap(oof: pd.DataFrame, rng=np.random.default_rng(0)) -> pd.DataFrame:
    """Paired bootstrap over series of AUC(state+text) - AUC(state), seed 0."""
    rows = []
    o = oof[oof.seed == 0]
    for target, g in o.groupby("target"):
        base = g[g.model == "state"].set_index(["series_id", "k", "team"]).prob
        series = g.series_id.unique()
        for (m, text), h in g[g.model.str.startswith("state+")].groupby(["model", "text"]):
            h = h.set_index(["series_id", "k", "team"])
            d = pd.DataFrame({"y": h.y, "p_text": h.prob, "p_state": base.loc[h.index]}).reset_index()
            by = {s: d[d.series_id == s] for s in series}
            diffs = []
            for _ in range(N_BOOT):
                smp = pd.concat([by[s] for s in rng.choice(series, len(series))])
                if smp.y.nunique() < 2:
                    continue
                diffs.append(roc_auc_score(smp.y, smp.p_text) - roc_auc_score(smp.y, smp.p_state))
            diffs = np.array(diffs)
            rows.append({"target": target, "model": m, "text": text,
                         "auc_diff": roc_auc_score(d.y, d.p_text) - roc_auc_score(d.y, d.p_state),
                         "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
                         "p_one_sided": float((diffs <= 0).mean())})
    return pd.DataFrame(rows)


def by_k(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, m, text, k), g in oof[oof.seed == 0].groupby(["target", "model", "text", "k"]):
        if g.y.nunique() == 2:
            rows.append({"target": target, "model": m, "text": text, "k": k, "n": len(g),
                         "auc": roc_auc_score(g.y, g.prob)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--texts", nargs="+", default=list(TEXT_VARIANTS))
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    docs = pd.read_parquet(PROCESSED / "rq2_docs.parquet")
    docs["doc_row"] = np.arange(len(docs))
    E_by_text = {}
    if not args.limit:
        for t in args.texts:
            path = PROCESSED / f"emb_rq2_{t}.npy"
            if path.exists() and len(e := np.load(path)) == len(docs):
                E_by_text[t] = e
    pairs = subset(make_pairs(docs), args.limit)
    tag = f"_limit{args.limit}" if args.limit else ""
    print(f"RQ2: {len(pairs)} team rows ({len(pairs) // 2} pairs), {pairs.series_id.nunique()} series; "
          f"embeddings for {sorted(E_by_text)}")

    rows, oofs = [], []
    for target in TARGETS:
        r, o = run(pairs, args.texts, E_by_text, target)
        rows += r
        oofs += o
    cv = pd.DataFrame(rows)
    oof = pd.concat(oofs, ignore_index=True)
    cv.to_csv(RESULTS / f"rq2_cv{tag}.csv", index=False)
    oof.to_parquet(RESULTS / f"rq2_oof{tag}.parquet", index=False)
    summary = summarize(cv, ["target", "text", "model"], cols=("auc", "log_loss", "accuracy"))
    summary.to_csv(RESULTS / f"rq2_summary{tag}.csv", index=False)
    boot = bootstrap(oof)
    boot.to_csv(RESULTS / f"rq2_bootstrap{tag}.csv", index=False)
    by_k(oof).to_csv(RESULTS / f"rq2_by_k{tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(boot.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
