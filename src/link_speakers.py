"""Link interview speakers to teams and roles (entity linking, cf. lab L3).

Knowledge base: NHL season rosters of the two teams in each series and the head coach of
each team per game (api-web.nhle.com, cached under data/raw/nhl/). Each speaker mention is resolved in three steps:

  1. mention -> speaker: the turn label (e.g. "COACH SULLIVAN") was already matched to a
     header speaker (h3) by parse_transcripts.py; unmatched labels are fuzzy-matched to
     the header speakers of the same interview (misspellings such as "KEN HITHCOCK").
  2. speaker -> role: league staff, media, moderators and doctors are excluded by a stop
     list; a speaker ever labelled "COACH ..." in the corpus is a coach.
  3. speaker -> team: players are linked to the series rosters (exact name, unique last
     name, then fuzzy). Coaches and others not on a roster get the majority team of the
     roster-linked players they share interviews with in that series (propagation).
     Head coaches are linked to the coach list the same way as players to rosters.

Input:  data/interim/turns.parquet, interviews.parquet, interview_games.parquet, games.parquet
Output: data/interim/speakers.parquet        one row per (series, speaker)
        data/interim/answers.parquet         answer turns with speaker, role, team
        data/interim/interview_teams.parquet one row per interview: dominant team and role

Usage:
    uv run python src/link_speakers.py [--offline]
"""

from __future__ import annotations

import argparse
import difflib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from fetch_results import Api

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"

# Not players or coaches: moderators, league office, media, medical staff.
STOP_PATTERNS = [
    r"\bMODERATOR\b", r"\bUNIDENTIFIED", r"\bQUESTION\b", r"^Q$", r"^DR\b", r"\bDOCTOR\b",
    r"\bCOMMISSIONER\b", r"\bBETTMAN\b", r"\bBILL DALY\b", r"\bCOLIN CAMPBELL\b",
    r"\bHORAN\b", r"\bSCH[A-Z]+ BAEHMAN\b", r"\bFRANK BROWN\b", r"\bPIERRE MCGUIRE\b",
    r"\bGARY MEAGHER\b", r"\bPHIL LEGAULT\b", r"\bJOHN SHANNON\b", r"\bANNOUNCER\b",
]
STOP_RE = re.compile("|".join(STOP_PATTERNS))
COACH_PREFIX_RE = re.compile(r"^(?:HEAD\s+|ASSISTANT\s+)?COACH\s+")
MIN_PROPAGATION_SHARE = 0.75


def norm(s: str | None) -> str:
    """Upper case, no accents or punctuation: 'Pierre-Marc Bouchard' -> 'PIERRE MARC BOUCHARD'."""
    if not isinstance(s, str) or not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z ]", " ", s.replace("'", "").replace("’", "")).upper()
    return re.sub(r"\s+", " ", s).strip()


def squash(s: str) -> str:
    return s.replace(" ", "")


def similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, squash(a), squash(b)).ratio()


# ---------------------------------------------------------------- knowledge base
def load_rosters(api: Api, games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sid, year), g in games.groupby(["series_id", "year"]):
        for team in sorted(set(g.home) | set(g.away)):
            data = api.get(f"/roster/{team}/{year - 1}{year}")
            for group in ("forwards", "defensemen", "goalies"):
                for p in data.get(group, []):
                    first, last = p["firstName"]["default"], p["lastName"]["default"]
                    rows.append(
                        {"series_id": sid, "team": team, "nhl_id": p["id"], "first": norm(first),
                         "last": norm(last), "full": norm(f"{first} {last}")}
                    )
    return pd.DataFrame(rows)


def load_coaches(api: Api, games: pd.DataFrame) -> pd.DataFrame:
    """Head coach of each team, from the game centre of every game in the series."""
    rows = []
    for g in games.itertuples():
        info = api.get(f"/gamecenter/{g.game_id}/right-rail").get("gameInfo", {})
        for side, team in (("homeTeam", g.home), ("awayTeam", g.away)):
            coach = (info.get(side, {}).get("headCoach") or {}).get("default")
            if coach:
                first, _, last = norm(coach).partition(" ")
                rows.append({"series_id": g.series_id, "team": team, "first": first, "last": last,
                             "full": norm(coach)})
    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def link_player(name: str, roster: pd.DataFrame) -> tuple[pd.Series | None, str]:
    """Resolve a normalized name against the rosters of one series."""
    if not name or roster.empty:
        return None, ""
    exact = roster[roster.full.map(squash) == squash(name)]
    if len(exact) == 1:
        return exact.iloc[0], "roster_exact"
    tokens = name.split()
    initial_ok = roster["first"].str[:1] == tokens[0][0] if len(tokens) > 1 else roster["first"].notna()
    by_last = roster[(roster["last"].map(squash) == squash(tokens[-1])) & initial_ok]
    if len(by_last) == 1:
        return by_last.iloc[0], "roster_last"
    scores = roster.full.map(lambda f: similar(name, f))
    if scores.max() >= 0.85 and (scores >= scores.max() - 0.02).sum() == 1:
        return roster.loc[scores.idxmax()], "roster_fuzzy"
    # misspelt last name with the right first initial ("ALEX MOGINLY" -> Alexander Mogilny)
    last_scores = roster["last"].map(lambda l: similar(tokens[-1], l)).where(initial_ok, 0)
    if last_scores.max() >= 0.8 and (last_scores >= last_scores.max() - 0.02).sum() == 1:
        return roster.loc[last_scores.idxmax()], "roster_fuzzy"
    return None, ""


# ---------------------------------------------------------------- mentions
def resolve_mentions(answers: pd.DataFrame, interviews: pd.DataFrame) -> pd.DataFrame:
    """Give every answer turn a speaker key (normalized name) and a 'coach label' flag."""
    header = {
        r.interview_id: [norm(s) for s in r.speakers.split("; ") if s] for r in interviews.itertuples()
    }
    keys = []
    for r in answers.itertuples():
        if isinstance(r.speaker, str) and r.speaker:
            keys.append(norm(r.speaker))
            continue
        label = norm(COACH_PREFIX_RE.sub("", r.label.upper())) if isinstance(r.label, str) else ""
        cands = header.get(r.interview_id, [])
        best = max(cands, key=lambda c: similar(label, c), default=None)
        if label and best and (similar(label, best) >= 0.8 or similar(label, best.split()[-1]) >= 0.8):
            keys.append(best)
        else:
            keys.append(label)
    answers = answers.copy()
    answers["speaker_key"] = keys
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    turns = pd.read_parquet(INTERIM / "turns.parquet")
    interviews = pd.read_parquet(INTERIM / "interviews.parquet")
    links = pd.read_parquet(INTERIM / "interview_games.parquet")
    games = pd.read_parquet(INTERIM / "games.parquet")

    api = Api(offline=args.offline)
    rosters = load_rosters(api, games)
    coaches = load_coaches(api, games)
    answers = turns[turns.kind == "answer"].merge(links[["interview_id", "series_id"]], on="interview_id")
    answers = resolve_mentions(answers, interviews)

    # ---- role
    # per series: Craig Berube was a player in 1998 and a coach in 2019
    coach_keys = set(map(tuple, answers.loc[answers.is_coach_label, ["series_id", "speaker_key"]].values))
    stop = answers.speaker_key.eq("") | answers.label.str.upper().str.contains(STOP_RE) \
        | answers.speaker_key.str.contains(STOP_RE)

    # ---- team: roster linking per (series, speaker)
    spk = (
        answers[~stop]
        .groupby(["series_id", "speaker_key"])
        .agg(n_turns=("turn", "size"), name=("speaker", lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
             asap_player_id=("player_id", "max"))
        .reset_index()
    )
    roster_by_series = {sid: r for sid, r in rosters.groupby("series_id")}
    coach_by_series = {sid: c for sid, c in coaches.groupby("series_id")}
    teams, methods, nhl_ids = [], [], []
    for r in spk.itertuples():
        hit, how = link_player(r.speaker_key, coach_by_series.get(r.series_id, pd.DataFrame()))
        if hit is not None:
            coach_keys.add((r.series_id, r.speaker_key))
            teams.append(hit.team), methods.append(how.replace("roster", "coach")), nhl_ids.append(None)
            continue
        if (r.series_id, r.speaker_key) in coach_keys:
            teams.append(None), methods.append(""), nhl_ids.append(None)
            continue
        hit, how = link_player(r.speaker_key, roster_by_series.get(r.series_id, pd.DataFrame()))
        teams.append(hit.team if hit is not None else None)
        methods.append(how)
        nhl_ids.append(int(hit.nhl_id) if hit is not None else None)
    spk["team"], spk["method"], spk["nhl_id"] = teams, methods, nhl_ids
    spk["role"] = spk.apply(
        lambda r: "coach" if (r.series_id, r.speaker_key) in coach_keys
        else ("player" if pd.notna(r.team) else "unknown"), axis=1
    )

    # ---- team: propagation through shared interviews
    answers["excluded"] = stop
    team_of = {(r.series_id, r.speaker_key): r.team for r in spk.itertuples() if pd.notna(r.team)}
    iv_teams: dict[int, Counter] = defaultdict(Counter)
    for r in answers[~stop].drop_duplicates(["interview_id", "speaker_key"]).itertuples():
        t = team_of.get((r.series_id, r.speaker_key))
        if t:
            iv_teams[r.interview_id][t] += 1
    votes: dict[tuple, Counter] = defaultdict(Counter)
    for r in answers[~stop].drop_duplicates(["interview_id", "speaker_key"]).itertuples():
        votes[(r.series_id, r.speaker_key)].update(iv_teams.get(r.interview_id, Counter()))
    for idx, r in spk[spk.team.isna()].iterrows():
        v = votes.get((r.series_id, r.speaker_key))
        if v:
            team, n = v.most_common(1)[0]
            if n / sum(v.values()) >= MIN_PROPAGATION_SHARE:
                spk.at[idx, "team"], spk.at[idx, "method"] = team, "propagated"
    # Coaches that never share an interview with a player: their team is the one that has no other coach.
    for sid, g in spk[spk.role == "coach"].groupby("series_id"):
        series_teams = set(rosters.loc[rosters.series_id == sid, "team"])
        known = set(g.team.dropna())
        missing = g[g.team.isna()]
        if len(missing) == 1 and len(series_teams - known) == 1:
            spk.loc[missing.index, "team"] = next(iter(series_teams - known))
            spk.loc[missing.index, "method"] = "other_coach"

    # Team-linked non-players (general managers, owners, assistant coaches) are staff.
    spk.loc[(spk.role == "unknown") & spk.team.notna(), "role"] = "staff"

    # ---- answers table
    answers = answers.merge(
        spk[["series_id", "speaker_key", "role", "team"]], on=["series_id", "speaker_key"], how="left"
    )
    answers.loc[answers.excluded, "role"] = "excluded"
    answers["role"] = answers.role.fillna("excluded")
    opp = {}
    for sid, g in games.groupby("series_id"):
        a, b = sorted(set(g.home) | set(g.away))
        opp[(sid, a)], opp[(sid, b)] = b, a
    answers["opponent"] = [opp.get((s, t)) for s, t in zip(answers.series_id, answers.team)]
    answers["n_words"] = answers.text.str.split().str.len()
    cols = ["interview_id", "turn", "series_id", "label", "speaker_key", "speaker", "player_id",
            "role", "team", "opponent", "n_words", "text"]
    answers[cols].to_parquet(INTERIM / "answers.parquet", index=False)
    spk.to_parquet(INTERIM / "speakers.parquet", index=False)

    # ---- interview level: dominant team (by answer words of team-linked speakers)
    lin = answers[answers.team.notna() & answers.role.isin(["player", "coach"])]
    w = lin.groupby(["interview_id", "team"]).n_words.sum().reset_index()
    tot = w.groupby("interview_id").n_words.transform("sum")
    w["share"] = w.n_words / tot
    dom = w.sort_values("share").groupby("interview_id").tail(1)
    roles = lin.groupby("interview_id").role.agg(lambda s: "+".join(sorted(set(s))))
    it = dom.rename(columns={"share": "team_share", "n_words": "team_words"}).set_index("interview_id")
    it["roles"] = roles
    it["n_teams"] = w.groupby("interview_id").size()
    it = it.reset_index()
    it.to_parquet(INTERIM / "interview_teams.parquet", index=False)

    # ---- report
    words = answers.groupby("role").n_words.sum()
    print(f"answer turns: {len(answers)}, words by role:")
    print((words / words.sum()).round(3).to_string())
    print(f"speakers (series x person): {len(spk)}")
    print(spk.groupby(["role", "method"]).size().to_string())
    tw = answers[answers.role.isin(["player", "coach"])]
    print(f"player/coach answer words with a team: {tw.n_words[tw.team.notna()].sum() / tw.n_words.sum():.1%}")
    print(f"interviews with a dominant team: {len(it)} / {interviews.shape[0]}, "
          f"mixed (share < 0.9): {(it.team_share < 0.9).sum()}")
    top_unknown = spk[spk.team.isna()].groupby("speaker_key").n_turns.sum().sort_values(ascending=False)
    print("most frequent speakers without a team:")
    print(top_unknown.head(25).to_string())


if __name__ == "__main__":
    main()
