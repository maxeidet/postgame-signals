"""Build the documents (units of analysis) for RQ1-RQ3.

RQ1  data/processed/rq1_docs.parquet   one row per post-game interview: the answers of the
     speakers of the interview's dominant team, label = did that team win the game just played.
RQ2  data/processed/rq2_docs.parquet   one row per team x "after game k" (k = 0 is media day
     before game 1): everything the team's players and coaches said after game k and before
     game k+1 (post-game k, practice days, pre-game k+1). Targets: won the next game, won the
     series; context: the series state after game k and home ice in game k+1.

Every document has three text versions: text_raw, text_ner, text_ner_outcome (mask_entities.py).

Usage:
    uv run python src/build_docs.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
ROLES = ("player", "coach")
TEXTS = ("text_raw", "text_ner", "text_ner_outcome")


def load_answers() -> pd.DataFrame:
    a = pd.read_parquet(INTERIM / "answers.parquet")
    m = pd.read_parquet(INTERIM / "answers_masked.parquet")
    a = a.merge(m, on=["interview_id", "turn"]).rename(columns={"text": "text_raw"})
    return a[a.role.isin(ROLES) & a.team.notna()].sort_values(["interview_id", "turn"])


def join_text(g: pd.DataFrame) -> pd.Series:
    out = {t: "\n".join(g[t]) for t in TEXTS}
    out["n_words"] = int(g.n_words.sum())
    roles = set(g.role)
    out["role"] = roles.pop() if len(roles) == 1 else "mixed"
    out["n_turns"] = len(g)
    return pd.Series(out)


def build_rq1(answers: pd.DataFrame, links: pd.DataFrame, it: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    post = links[links.relation == "postgame"].merge(it[["interview_id", "team"]], on="interview_id")
    a = answers.merge(post[["interview_id", "team"]], on=["interview_id", "team"])  # only the dominant team
    docs = a.groupby(["interview_id", "series_id", "team", "opponent"]).apply(join_text, include_groups=False).reset_index()
    docs = docs.merge(post[["interview_id", "game_no", "date"]], on="interview_id")
    docs = docs.merge(
        tg[["series_id", "game_no", "team", "won_game", "goals_for", "goals_against", "overtime", "year", "round"]],
        on=["series_id", "game_no", "team"],
    )
    return docs


def build_rq2(answers: pd.DataFrame, links: pd.DataFrame, tg: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    # k = the last game played before the interview; pre-game interviews of game k+1 belong to k
    l = links.copy()
    l["k"] = l.last_game_no
    l.loc[l.relation == "before", "k"] = 0
    l.loc[l.relation == "pregame", "k"] = l.game_no - 1
    l = l[l.k.notna() & l.next_game_no.notna()]
    a = answers.merge(l[["interview_id", "k"]], on="interview_id")
    docs = a.groupby(["series_id", "k", "team", "opponent"]).apply(join_text, include_groups=False).reset_index()
    docs["k"] = docs.k.astype(int)

    # series state after game k (0-0 for k = 0) and outcomes
    state = tg[["series_id", "game_no", "team", "wins_after", "opp_wins_after", "won_next_game", "won_series",
                "series_over", "year", "round"]].rename(columns={"game_no": "k"})
    first = tg[tg.game_no == 1].assign(k=0, wins_after=0, opp_wins_after=0, series_over=False)
    first["won_next_game"] = first.won_game
    state = pd.concat([state, first[state.columns]], ignore_index=True)
    docs = docs.merge(state, on=["series_id", "k", "team"])
    docs = docs[~docs.series_over].drop(columns="series_over")

    # home ice in the next game
    nxt = games[["series_id", "game_no", "home"]].assign(k=lambda d: d.game_no - 1)
    docs = docs.merge(nxt[["series_id", "k", "home"]], on=["series_id", "k"], how="left")
    docs["home_next"] = docs.home == docs.team
    docs = docs.drop(columns="home")
    docs["won_next_game"] = docs.won_next_game.astype(bool)
    return docs


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    answers = load_answers()
    links = pd.read_parquet(INTERIM / "interview_games.parquet")
    it = pd.read_parquet(INTERIM / "interview_teams.parquet")
    tg = pd.read_parquet(INTERIM / "team_games.parquet")
    games = pd.read_parquet(INTERIM / "games.parquet")

    rq1 = build_rq1(answers, links, it, tg)
    rq1.to_parquet(PROCESSED / "rq1_docs.parquet", index=False)
    rq2 = build_rq2(answers, links, tg, games)
    rq2.to_parquet(PROCESSED / "rq2_docs.parquet", index=False)

    print(f"RQ1: {len(rq1)} post-game interviews, {rq1.series_id.nunique()} series, "
          f"win share {rq1.won_game.mean():.3f}, median words {rq1.n_words.median():.0f}")
    print(rq1.role.value_counts().to_string())
    both = rq2.groupby(["series_id", "k"]).team.nunique().eq(2).sum()
    print(f"RQ2: {len(rq2)} team x k documents, {both} (series, k) with text from both teams, "
          f"median words {rq2.n_words.median():.0f}")
    print(rq2.groupby("k").size().to_string())


if __name__ == "__main__":
    main()
