"""Parse cached ASAP Sports interview pages into tables.

Input:  data/raw/asap/interview/*.html  (from crawl_asap.py)
        data/interim/asap_inventory.csv
Output: data/interim/interviews.parquet  one row per interview (header metadata)
        data/interim/turns.parquet       one row per speaker turn (questions + answers)

Page layout (stable 1997-2019):
    <h1>EVENT</h1> <h2>Month D, YYYY</h2> <h3><a show_player.php?id=..>Name</a></h3>...
    <i>CITY, STATE: Game Three | Practice Day | ...</i>
    [score lines, e.g. "Chicago – 2 / Tampa Bay - 1"]
    Q. question ...   SPEAKER NAME: answer ...   FastScripts Transcript by ASAP Sports

Usage:
    uv run python src/parse_transcripts.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import ftfy
import pandas as pd
from bs4 import BeautifulSoup, Comment

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "asap" / "interview"
INTERIM = ROOT / "data" / "interim"

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
GAME_RE = re.compile(r"\bgame\s+(one|two|three|four|five|six|seven|[1-7])\b", re.I)
# "Chicago – 2", "Tampa Bay - 1", "Pittsburgh 5", "Detroit - 4 (OT)"
SCORE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z .'&]+?)\s*[-‐‑‒–—:]?\s*(\d{1,2})\s*(?:\((?:\d?\s*)?OT\)|OT)?\s*$")
# Speaker label at the start of a line: "JON COOPER:", "COACH SULLIVAN:", "THE MODERATOR:"
LABEL_RE = re.compile(r"^([A-Z][A-Za-z0-9 .,'’\-()&/]{1,60}?)\s*:\s*(.*)$")
QUESTION_RE = re.compile(r"^Q[.:]\s*(.*)$")
FOOTER_RE = re.compile(r"FastScripts Transcript by ASAP Sports|^End of FastScripts|About ASAP Sports", re.I)
LEADING_JUNK_RE = re.compile(r"^[^A-Za-z0-9(]+")
BLOCK_TAGS = ["br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4"]


def is_label(label: str) -> bool:
    """A speaker label is (almost) all caps: allows 'MacLEAN', rejects normal sentences."""
    letters = [c for c in label if c.isalpha()]
    if len(letters) < 2:
        return False
    upper = sum(c.isupper() for c in letters) / len(letters)
    return upper >= 0.8 and len(label.split()) <= 6


def norm_name(s: str) -> str:
    s = ftfy.fix_text(s).upper()
    s = re.sub(r"[^A-Z ]", " ", s.replace("’", "").replace("'", ""))
    return re.sub(r"\s+", " ", s).strip()


def page_text_lines(container) -> list[str]:
    for tag in container.find_all(BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    text = ftfy.fix_text(container.get_text())
    text = text.replace("\xa0", " ").replace("\t", " ")
    return [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]


def match_speaker(label: str, speakers: list[dict]) -> dict | None:
    """Link a turn label (e.g. 'COACH SULLIVAN') to one of the header speakers (h3)."""
    lab = norm_name(label)
    lab_tokens = set(lab.split())
    best = None
    for sp in speakers:
        tokens = sp["norm"].split()
        if not tokens:
            continue
        if sp["norm"] in lab:  # full name contained
            return sp
        if tokens[-1] in lab_tokens:  # last name
            best = best or sp
    return best


def parse_page(html: str, interview_id: int) -> tuple[dict, list[dict]]:
    soup = BeautifulSoup(html, "lxml")
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for t in soup(["script", "style"]):
        t.decompose()

    h1 = soup.find("h1")
    if h1 is None:
        raise ValueError("no <h1> header")
    container = h1.find_parent("td")
    event = ftfy.fix_text(h1.get_text(" ", strip=True))
    h2 = container.find("h2")
    date_str = h2.get_text(" ", strip=True) if h2 else ""
    speakers = []
    for h3 in container.find_all("h3"):
        a = h3.find("a", href=True)
        pid = re.search(r"id=(\d+)", a["href"]).group(1) if a else None
        name = ftfy.fix_text(h3.get_text(" ", strip=True))
        speakers.append({"name": name, "player_id": int(pid) if pid else None, "norm": norm_name(name)})
    i_tag = container.find("i")
    subtitle = ftfy.fix_text(i_tag.get_text(" ", strip=True)) if i_tag else ""

    # Remove the header elements so that only score lines + transcript remain.
    for t in [h1, h2, i_tag, *container.find_all("h3")]:
        if t is not None:
            t.decompose()
    lines = page_text_lines(container)

    header_lines: list[str] = []
    turns: list[dict] = []
    current: dict | None = None
    started = False
    for ln in lines:
        ln = LEADING_JUNK_RE.sub("", ln)
        if not ln:
            continue
        if FOOTER_RE.search(ln):
            break
        q = QUESTION_RE.match(ln)
        m = LABEL_RE.match(ln) if not q else None
        if q:
            current = {"kind": "question", "label": "Q", "text": q.group(1)}
            turns.append(current)
            started = True
        elif m and is_label(m.group(1)):
            current = {"kind": "answer", "label": m.group(1).strip(), "text": m.group(2)}
            turns.append(current)
            started = True
        elif not started:
            header_lines.append(ln)
        elif current is not None:
            current["text"] += "\n" + ln
        else:  # text before any label: a statement by the (single) speaker
            current = {"kind": "answer", "label": "", "text": ln}
            turns.append(current)

    # Score: parse header lines that look like "Team - N".
    score_parts = [part for h in header_lines for part in h.split(",")]
    scores = [m.groups() for m in (SCORE_RE.match(h) for h in score_parts) if m]
    game = GAME_RE.search(subtitle)
    game_no = None
    if game:
        g = game.group(1).lower()
        game_no = NUMBER_WORDS.get(g, int(g) if g.isdigit() else None)
    location, _, day_label = subtitle.rpartition(":")
    low = subtitle.lower()
    if "pregame" in low or "pre-game" in low:
        day_type = "pregame"
    elif game_no is not None or "postgame" in low or "post-game" in low:
        day_type = "game"
    elif "practice" in low or "workout" in low or "off day" in low:
        day_type = "practice"
    else:
        day_type = "other"

    out_turns = []
    for k, t in enumerate(turns):
        text = re.sub(r"\s+\n", "\n", t["text"]).strip()
        if not text:
            continue
        sp = None
        if t["kind"] == "answer":
            if t["label"] == "" and len(speakers) == 1:
                sp = speakers[0]
            elif t["label"]:
                sp = match_speaker(t["label"], speakers)
        out_turns.append(
            {
                "interview_id": interview_id,
                "turn": k,
                "kind": t["kind"],
                "label": t["label"],
                "speaker": sp["name"] if sp else None,
                "player_id": sp["player_id"] if sp else None,
                "is_coach_label": t["label"].upper().startswith("COACH") or "HEAD COACH" in t["label"].upper(),
                "text": text,
            }
        )

    meta = {
        "interview_id": interview_id,
        "event": event,
        "date_str": date_str,
        "speakers": "; ".join(s["name"] for s in speakers),
        "player_ids": "; ".join(str(s["player_id"]) for s in speakers if s["player_id"]),
        "n_speakers": len(speakers),
        "subtitle": subtitle,
        "location": location.strip() if location else "",
        "day_label": day_label.strip() if day_label else subtitle,
        "game_no": game_no,
        "day_type": day_type,
        "score_lines": " | ".join(header_lines),
        "team1": scores[0][0].strip() if len(scores) >= 2 else None,
        "score1": int(scores[0][1]) if len(scores) >= 2 else None,
        "team2": scores[1][0].strip() if len(scores) >= 2 else None,
        "score2": int(scores[1][1]) if len(scores) >= 2 else None,
        "overtime": bool(re.search(r"\bOT\b|overtime", " ".join(header_lines), re.I)),
        "n_questions": sum(t["kind"] == "question" for t in out_turns),
        "n_answers": sum(t["kind"] == "answer" for t in out_turns),
        "n_answers_unlinked": sum(t["kind"] == "answer" and t["speaker"] is None for t in out_turns),
    }
    return meta, out_turns


def main() -> None:
    inv = pd.read_csv(INTERIM / "asap_inventory.csv", parse_dates=["date"])
    metas, all_turns, failures = [], [], []
    for n, row in enumerate(inv.itertuples(), 1):
        path = RAW / f"interview_{row.interview_id}.html"
        try:
            meta, turns = parse_page(path.read_bytes().decode("utf-8", errors="replace"), row.interview_id)
        except Exception as e:  # keep going, report at the end
            failures.append((row.interview_id, repr(e)))
            continue
        meta.update(
            {"year": row.year, "event_id": row.event_id, "event_title": row.event_title, "date": row.date}
        )
        metas.append(meta)
        all_turns.extend(turns)
        if n % 500 == 0:
            print(f"  {n}/{len(inv)}", file=sys.stderr)

    interviews = pd.DataFrame(metas)
    turns = pd.DataFrame(all_turns)
    interviews.to_parquet(INTERIM / "interviews.parquet", index=False)
    turns.to_parquet(INTERIM / "turns.parquet", index=False)

    ans = turns[turns.kind == "answer"]
    print(f"interviews parsed: {len(interviews)} / {len(inv)}  (failures: {len(failures)})")
    print(f"turns: {len(turns)}  (questions {int((turns.kind == 'question').sum())}, answers {len(ans)})")
    print(f"answers linked to a header speaker: {ans.speaker.notna().mean():.1%}")
    print(f"interviews with a game number: {interviews.game_no.notna().mean():.1%}")
    print(f"interviews with a parsed score: {interviews.score1.notna().mean():.1%}")
    print(f"answer words: {ans.text.str.split().str.len().sum():,}")
    for iid, err in failures[:20]:
        print(f"  FAILED {iid}: {err}")


if __name__ == "__main__":
    main()
