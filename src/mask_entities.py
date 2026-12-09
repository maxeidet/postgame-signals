"""Mask named entities and outcome-revealing words in interview answers (cf. lab L3).

Three text versions are produced for every answer turn (the raw text stays in answers.parquet):
    text_ner          spaCy NER (en_core_web_md) + a gazetteer from the knowledge base
                      (team nicknames, cities, roster and coach names) replaced by placeholders
    text_ner_outcome  text_ner + explicit outcome vocabulary ("won", "lost", "beat", "3-1", ...)
                      replaced by [OUTCOME] / [SCORE]

The masking stops classifiers from learning *who* is speaking (e.g. "Crosby", "Pittsburgh")
and, in the second version, *what the result was* stated in plain words (RQ1).

Input:  data/interim/answers.parquet, games.parquet, data/raw/nhl/ (rosters, coaches)
Output: data/interim/answers_masked.parquet
        data/interim/mask_stats.csv     counts of masked tokens per type

Usage:
    uv run python src/mask_entities.py [--limit N]
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import spacy

from fetch_results import Api
from link_speakers import load_coaches, load_rosters

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
KEEP_ROLES = ("player", "coach", "staff")

ENT_MAP = {
    "PERSON": "[PERSON]",
    "ORG": "[ORG]",
    "NORP": "[ORG]",  # "the Penguins", "Canadiens" are often tagged NORP
    "GPE": "[PLACE]",
    "LOC": "[PLACE]",
    "FAC": "[PLACE]",
}

# Explicit outcome vocabulary. Kept deliberately narrow: words that state a result,
# not words that merely describe how a game felt. Extended after inspecting the
# TF-IDF keywords that separate winners from losers (topics.py).
OUTCOME_WORDS = [
    r"win", r"wins", r"won", r"winning", r"winner", r"winners",
    r"lose", r"loses", r"lost", r"losing", r"loser", r"losers", r"loss", r"losses",
    r"beat", r"beats", r"beaten", r"beating",
    r"victory", r"victories", r"victorious",
    r"defeat", r"defeats", r"defeated",
    r"eliminate", r"eliminated", r"elimination",
    r"champion", r"champions", r"championship", r"championships",
    r"clinch", r"clinched", r"clinching",
    r"sweep", r"swept",
    r"shutout", r"shut out",
    r"tied", r"tie the series", r"even the series", r"evened the series",
    r"series lead", r"lead the series", r"up \w+ games? to \w+", r"down \w+ games? to \w+",
    r"congratulations", r"congrats",
]
OUTCOME_RE = re.compile(r"\b(?:" + "|".join(OUTCOME_WORDS) + r")\b", re.I)
# Scores and series states: "3-1", "2–0", "four to one"
NUM = r"(?:\d|one|two|three|four|five|six|seven|zero|nothing)"
SCORE_RE = re.compile(rf"\b{NUM}\s*(?:-|–|—|to)\s*{NUM}\b", re.I)


def gazetteer(games: pd.DataFrame) -> re.Pattern:
    """Case-sensitive pattern of team nicknames, cities and every roster/coach name in the data."""
    api = Api(offline=True)
    rosters = load_rosters(api, games)
    coaches = load_coaches(api, games)
    names: set[str] = set()
    for col in ("home_name", "away_name", "home_place", "away_place"):
        names |= set(games[col])
    names |= {"Mighty Ducks", "Ducks", "Habs", "Leafs", "Bolts", "Caps", "Pens", "Hawks", "Avs", "Sens", "Canes", "Preds"}
    for df in (rosters, coaches):
        for col in ("full", "last"):
            names |= {n.title() for n in df[col] if len(n) >= 3}
    # also the original spelling with Mc/Mac and apostrophes: match on title-cased tokens
    names = {n for n in names if n and not n.islower()}
    alts = sorted((re.escape(n) for n in names), key=len, reverse=True)
    return re.compile(r"(?<![\w\[])(?:" + "|".join(alts) + r")(?:'s)?(?![\w\]])")


def mask_doc(doc, gaz: re.Pattern, stats: Counter) -> str:
    text = doc.text
    out, last = [], 0
    for ent in doc.ents:
        tag = ENT_MAP.get(ent.label_)
        if tag is None:
            continue
        out.append(text[last : ent.start_char])
        out.append(tag)
        stats[tag] += 1
        last = ent.end_char
    out.append(text[last:])
    masked = "".join(out)

    def sub_gaz(m: re.Match) -> str:
        stats["[NAME]"] += 1
        return "[NAME]"

    return gaz.sub(sub_gaz, masked)


def mask_outcome(text: str, stats: Counter) -> str:
    def sub(tag):
        def f(m):
            stats[tag] += 1
            return tag
        return f

    text = SCORE_RE.sub(sub("[SCORE]"), text)
    return OUTCOME_RE.sub(sub("[OUTCOME]"), text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N turns (testing)")
    args = ap.parse_args()

    answers = pd.read_parquet(INTERIM / "answers.parquet")
    answers = answers[answers.role.isin(KEEP_ROLES)].reset_index(drop=True)
    if args.limit:
        answers = answers.head(args.limit)
    games = pd.read_parquet(INTERIM / "games.parquet")
    gaz = gazetteer(games)

    nlp = spacy.load("en_core_web_md", disable=["parser", "lemmatizer", "tagger", "attribute_ruler", "senter"])
    nlp.max_length = 2_000_000
    stats: Counter = Counter()
    ner, ner_out = [], []
    t0 = time.time()
    for k, doc in enumerate(nlp.pipe(answers.text.tolist(), batch_size=128), 1):
        m = mask_doc(doc, gaz, stats)
        ner.append(m)
        ner_out.append(mask_outcome(m, stats))
        if k % 5000 == 0:
            print(f"  {k}/{len(answers)} ({time.time() - t0:.0f}s)", file=sys.stderr)

    out = answers[["interview_id", "turn"]].copy()
    out["text_ner"] = ner
    out["text_ner_outcome"] = ner_out
    out.to_parquet(INTERIM / "answers_masked.parquet", index=False)
    pd.Series(stats).sort_values(ascending=False).rename("count").to_csv(INTERIM / "mask_stats.csv")

    words = answers.text.str.split().str.len().sum()
    print(f"masked {len(out)} answer turns ({words:,} words) in {time.time() - t0:.0f}s")
    for tag, n in stats.most_common():
        print(f"  {tag:10s} {n:7d}  ({n / words:.2%} of words)")
    ex = out.sample(3, random_state=1)
    for r in ex.itertuples():
        print("---\n", r.text_ner_outcome[:400])


if __name__ == "__main__":
    main()
