"""Fetch NHL playoff game results and link ASAP interviews to games.

Source: the public NHL web API (api-web.nhle.com), cached under data/raw/nhl/.
    /v1/playoff-series/carousel/{season}/          series per round (letters, teams, winner)
    /v1/schedule/playoff-series/{season}/{letter}/ games of one series (date, score, OT)

Input:  data/interim/interviews.parquet (from parse_transcripts.py)
Output: data/interim/games.parquet           one row per game in the covered series
        data/interim/team_games.parquet      one row per team x game (outcome, series state, future outcomes)
        data/interim/interview_games.parquet one row per interview: linked series and game

Usage:
    uv run python src/fetch_results.py [--offline]
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "nhl"
INTERIM = ROOT / "data" / "interim"
API = "https://api-web.nhle.com/v1"
# Event 24838 ("NHL STANLEY CUP", 1998, 4 pages) mixes 1997 and 1998 Final pages with dates
# that match no game of either series, so it is left out.
EXCLUDED_EVENTS = {24838}
HEADERS = {"User-Agent": "postgame-signals research crawler (academic course project)"}


class Api:
    def __init__(self, delay: float = 0.5, offline: bool = False):
        self.delay, self.offline, self.last = delay, offline, 0.0
        RAW.mkdir(parents=True, exist_ok=True)

    def get(self, path: str) -> dict:
        cache = RAW / (re.sub(r"[^A-Za-z0-9]+", "_", path.strip("/")) + ".json")
        if cache.exists():
            return json.loads(cache.read_text())
        if self.offline:
            raise FileNotFoundError(f"not cached (offline): {path}")
        for attempt in range(4):
            wait = self.delay - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = requests.get(API + path, headers=HEADERS, timeout=30)
                r.raise_for_status()
                cache.write_text(r.text)
                return r.json()
            except requests.RequestException as e:
                print(f"  retry {attempt + 1} {path}: {e}", file=sys.stderr)
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"failed: {path}")


def local_date(game: dict) -> pd.Timestamp:
    """Local calendar date of the game (ASAP dates are local)."""
    m = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", game.get("gameCenterLink", ""))
    if m:
        return pd.Timestamp(f"{m[1]}-{m[2]}-{m[3]}")
    utc = datetime.fromisoformat(game["startTimeUTC"].replace("Z", "+00:00"))
    sign = -1 if game["venueUTCOffset"].startswith("-") else 1
    h, mi = map(int, game["venueUTCOffset"][1:].split(":"))
    return pd.Timestamp((utc + sign * timedelta(hours=h, minutes=mi)).date())


def fetch_games(api: Api, years: list[int]) -> pd.DataFrame:
    """All games of the conference finals (round 3) and Stanley Cup Final (round 4)."""
    rows = []
    for year in years:
        season = f"{year - 1}{year}"
        carousel = api.get(f"/playoff-series/carousel/{season}/")
        for rnd in carousel["rounds"]:
            if rnd["roundNumber"] < 3:
                continue
            for s in rnd["series"]:
                letter = s["seriesLetter"].lower()
                sched = api.get(f"/schedule/playoff-series/{season}/{letter}/")
                for g in sched["games"]:
                    if g.get("gameState") not in ("OFF", "FINAL"):
                        continue  # "if necessary" games that were never played
                    rows.append(
                        {
                            "series_id": f"{year}-{letter.upper()}",
                            "year": year,
                            "round": rnd["roundNumber"],
                            "game_no": g["gameNumber"],
                            "game_id": g["id"],
                            "date": local_date(g),
                            "home": g["homeTeam"]["abbrev"],
                            "home_name": g["homeTeam"]["commonName"]["default"],
                            "home_place": g["homeTeam"]["placeName"]["default"],
                            "home_score": g["homeTeam"]["score"],
                            "away": g["awayTeam"]["abbrev"],
                            "away_name": g["awayTeam"]["commonName"]["default"],
                            "away_place": g["awayTeam"]["placeName"]["default"],
                            "away_score": g["awayTeam"]["score"],
                            "last_period": g.get("gameOutcome", {}).get("lastPeriodType", ""),
                        }
                    )
    games = pd.DataFrame(rows).sort_values(["series_id", "game_no"]).reset_index(drop=True)
    games["overtime"] = games.last_period.isin(["OT", "SO"])
    games["winner"] = games.home.where(games.home_score > games.away_score, games.away)
    return games


def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Team x game table with the series state *after* the game and future outcomes (RQ2 targets)."""
    rows = []
    for sid, g in games.groupby("series_id"):
        teams = sorted(set(g.home) | set(g.away))
        wins = dict.fromkeys(teams, 0)
        series_winner = g.winner.value_counts().idxmax()
        g = g.sort_values("game_no")
        winners = list(g.winner)
        for k, game in enumerate(g.itertuples()):
            wins[game.winner] += 1
            for team in teams:
                opp = next(t for t in teams if t != team)
                home = game.home == team
                rows.append(
                    {
                        "series_id": sid,
                        "year": game.year,
                        "round": game.round,
                        "game_no": game.game_no,
                        "date": game.date,
                        "team": team,
                        "opponent": opp,
                        "is_home": home,
                        "goals_for": game.home_score if home else game.away_score,
                        "goals_against": game.away_score if home else game.home_score,
                        "overtime": game.overtime,
                        "won_game": game.winner == team,
                        "wins_after": wins[team],
                        "opp_wins_after": wins[opp],
                        "won_next_game": (winners[k + 1] == team) if k + 1 < len(winners) else None,
                        "won_series": series_winner == team,
                        "series_over": max(wins.values()) == 4,
                    }
                )
    return pd.DataFrame(rows)


def event_teams(title: str) -> list[str]:
    """'NHL STANLEY CUP FINALS: RANGERS v KINGS' -> ['RANGERS', 'KINGS']."""
    _, _, teams = title.partition(":")
    return [t.strip().upper() for t in re.split(r"\s+(?:v|vs\.?)\s+", teams, flags=re.I) if t.strip()]


def name_score(name: str, team_names: list[str]) -> float:
    return max(difflib.SequenceMatcher(None, name, t.upper()).ratio() for t in team_names)


def link_events(interviews: pd.DataFrame, games: pd.DataFrame) -> dict[int, str]:
    """Map each ASAP event to a series: same year and round, best team-name match, else date overlap."""
    series = (
        games.groupby("series_id")
        .agg(
            year=("year", "first"),
            round=("round", "first"),
            names=("home_name", lambda s: sorted(set(s))),
            start=("date", "min"),
            end=("date", "max"),
        )
        .reset_index()
    )
    mapping = {}
    for (event_id, title, year), ev in interviews.groupby(["event_id", "event_title", "year"]):
        cand = series[series.year == year]
        rnd = 4 if "STANLEY CUP" in title.upper() else 3
        if "CONFERENCE" in title.upper() or "STANLEY CUP FINAL" in title.upper():
            cand = cand[cand["round"] == rnd]
        names = event_teams(title)
        if names:
            scores = cand.names.apply(lambda tn: sum(name_score(n, tn) for n in names))
            best = cand.loc[scores.idxmax()]
        else:  # no teams in the title: pick the series that was being played on those dates
            d0, d1 = ev.date.min(), ev.date.max()
            overlap = cand.apply(lambda s: (min(s.end, d1) - max(s.start, d0)).days, axis=1)
            best = cand.loc[overlap.idxmax()]
        mapping[event_id] = best.series_id
    return mapping


def link_interviews(interviews: pd.DataFrame, games: pd.DataFrame, ev2series: dict[int, str]) -> pd.DataFrame:
    """Place every interview relative to the games of its series.

    relation:
      postgame  interview on a game date, not marked as pregame -> about that game
      pregame   interview on a game date marked pregame/practice (morning skate)
      between   practice/off day: after game `last_game_no`, before game `next_game_no`
      before    before game 1 (media day etc.)
      after     after the last game of the series
    """
    by_series = {sid: g.sort_values("date") for sid, g in games.groupby("series_id")}
    rows = []
    for iv in interviews.itertuples():
        sid = ev2series[iv.event_id]
        g = by_series[sid]
        d = iv.date
        same = g[g.date == d]
        past = g[g.date < d]
        future = g[g.date > d]
        if len(same):
            game_no = int(same.game_no.iloc[0])
            # a practice/morning-skate page on a game date is from before the game
            relation = "pregame" if iv.day_type in ("pregame", "practice") else "postgame"
            last_no = game_no if relation == "postgame" else (game_no - 1 or None)
            next_no = game_no + 1 if relation == "postgame" else game_no
        elif len(past) == 0:
            game_no, relation, last_no, next_no = None, "before", None, 1
        elif len(future) == 0:
            game_no, relation, last_no, next_no = None, "after", int(past.game_no.iloc[-1]), None
        else:
            game_no, relation = None, "between"
            last_no, next_no = int(past.game_no.iloc[-1]), int(future.game_no.iloc[0])
        if next_no is not None and next_no > g.game_no.max():
            next_no = None
        rows.append(
            {
                "interview_id": iv.interview_id,
                "series_id": sid,
                "date": d,
                "day_type": iv.day_type,
                "relation": relation,
                "game_no": game_no,
                "last_game_no": last_no,
                "next_game_no": next_no,
                "header_game_no": iv.game_no,
                "header_game_mismatch": (
                    pd.notna(iv.game_no) and game_no is not None and int(iv.game_no) != game_no
                ),
            }
        )
    return pd.DataFrame(rows)


def check_header_scores(interviews: pd.DataFrame, links: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Compare the ~480 scores in transcript headers with the API result of the linked game."""
    hdr = interviews.loc[interviews.score1.notna(), ["interview_id", "team1", "score1", "team2", "score2"]]
    x = hdr.merge(links[["interview_id", "series_id", "game_no"]], on="interview_id")
    x = x[x.game_no.notna()].merge(games, on=["series_id", "game_no"])

    def ok(r) -> bool:
        if {int(r.score1), int(r.score2)} != {r.home_score, r.away_score}:
            return False
        if r.score1 == r.score2:
            return True
        hdr_win = r.team1 if r.score1 > r.score2 else r.team2
        api = {
            r.home: f"{r.home_name} {r.home_place}".upper(),
            r.away: f"{r.away_name} {r.away_place}".upper(),
        }
        guess = max(api, key=lambda t: difflib.SequenceMatcher(None, hdr_win.upper(), api[t]).ratio()
                    + (hdr_win.upper() in api[t]))
        return guess == r.winner

    x["match"] = x.apply(ok, axis=1)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    interviews = pd.read_parquet(INTERIM / "interviews.parquet")
    interviews["date"] = pd.to_datetime(interviews["date"])
    interviews = interviews[~interviews.event_id.isin(EXCLUDED_EVENTS)]
    years = sorted(interviews.year.unique())
    api = Api(offline=args.offline)

    games = fetch_games(api, years)
    tg = team_games(games)
    ev2series = link_events(interviews, games)
    links = link_interviews(interviews, games, ev2series)

    # Keep only series that actually have interviews.
    covered = set(ev2series.values())
    games = games[games.series_id.isin(covered)].reset_index(drop=True)
    tg = tg[tg.series_id.isin(covered)].reset_index(drop=True)
    games.to_parquet(INTERIM / "games.parquet", index=False)
    tg.to_parquet(INTERIM / "team_games.parquet", index=False)
    links.to_parquet(INTERIM / "interview_games.parquet", index=False)

    titles = interviews.drop_duplicates("event_id").set_index("event_id").event_title
    print("event -> series:")
    for eid, sid in sorted(ev2series.items(), key=lambda kv: kv[1]):
        g = games[games.series_id == sid]
        print(f"  {sid:8s} {g.away.iloc[0]}-{g.home.iloc[0]} ({len(g)} games)  <- {titles[eid]}")
    print(f"series: {games.series_id.nunique()}, games: {len(games)}, team-games: {len(tg)}")
    print("interview relation:")
    print(links.relation.value_counts().to_string())
    mism = links[links.header_game_mismatch]
    print(f"header game number != API game on that date: {len(mism)}")
    chk = check_header_scores(interviews, links, games)
    print(f"header scores checked: {len(chk)}, agree with API: {chk.match.mean():.1%}")
    bad = chk[~chk.match]
    if len(bad):
        print(bad[["interview_id", "series_id", "game_no", "team1", "score1", "team2", "score2",
                   "home", "home_score", "away", "away_score"]].head(20).to_string())


if __name__ == "__main__":
    main()
