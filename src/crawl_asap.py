"""Crawl ASAP Sports hockey transcripts (category 5).

Hierarchy:  year page -> event pages -> date pages -> interview pages.

Every fetched page is cached as raw bytes under data/raw/asap/, so nothing is
fetched twice. Requests are throttled (default 1.5 s between network calls).

Usage:
    uv run python src/crawl_asap.py events            # list all hockey events per year
    uv run python src/crawl_asap.py inventory         # playoff events -> dates -> interview ids
    uv run python src/crawl_asap.py download          # fetch all interview pages in the inventory
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.asapsports.com/"
CATEGORY = 5
ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "raw" / "asap"
INTERIM = ROOT / "data" / "interim"
USER_AGENT = "Mozilla/5.0 (compatible; academic text-mining course project; low-rate crawler)"

# Titles of NHL playoff series events. Excludes college hockey explicitly.
PLAYOFF_RE = re.compile(
    r"STANLEY CUP|NHL.*(CONFERENCE FINAL|PLAYOFF|ROUND|SEMI-?FINAL|QUARTER-?FINAL)",
    re.I,
)
EXCLUDE_RE = re.compile(r"NCAA|COLLEGE|WOMEN|FROZEN FOUR", re.I)


class Fetcher:
    def __init__(self, delay: float = 1.5, offline: bool = False):
        self.delay = delay
        self.offline = offline
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last = 0.0
        self.n_network = 0
        self.n_cached = 0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def cache_path(url: str) -> Path:
        q = parse_qs(urlparse(url).query)
        page = Path(urlparse(url).path).stem
        if page == "show_interview":
            name = f"interview_{q['id'][0]}"
        elif page == "show_event":
            name = f"date_{q['event_id'][0]}_{q['date'][0]}"
        elif page == "show_events":
            name = f"event_{q['event_id'][0]}"
        elif page == "show_year":
            name = f"year_{q['year'][0]}"
        else:
            name = f"{page}_{hashlib.sha1(url.encode()).hexdigest()[:12]}"
        sub = name.split("_")[0]
        return CACHE_DIR / sub / f"{name}.html"

    def get(self, url: str) -> str:
        path = self.cache_path(url)
        if path.exists():
            self.n_cached += 1
            return path.read_bytes().decode("utf-8", errors="replace")
        if self.offline:
            raise FileNotFoundError(f"not cached (offline): {url}")
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(url, timeout=30)
                if r.status_code == 200:
                    break
                print(f"  HTTP {r.status_code} for {url}", file=sys.stderr)
            except requests.RequestException as e:
                print(f"  error {e} for {url}", file=sys.stderr)
            time.sleep(5 * 2**attempt)
        else:
            raise RuntimeError(f"giving up on {url}")
        self.n_network += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        return r.content.decode("utf-8", errors="replace")


def links(html: str, page: str) -> list[tuple[str, str]]:
    """Return (absolute url, link text) for all links to `page` (e.g. 'show_events.php'), deduplicated."""
    soup = BeautifulSoup(html, "lxml")
    seen, out = set(), []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if page not in href:
            continue
        url = urljoin(BASE, href)
        if url in seen:
            continue
        seen.add(url)
        out.append((url, a.get_text(" ", strip=True)))
    return out


def year_url(year: int) -> str:
    return BASE + "show_year.php?" + urlencode({"category": CATEGORY, "year": year})


def list_events(f: Fetcher, years: range) -> pd.DataFrame:
    rows = []
    for year in years:
        html = f.get(year_url(year))
        for url, text in links(html, "show_events.php"):
            q = parse_qs(urlparse(url).query)
            title = q.get("title", [text])[0]
            rows.append({"year": year, "event_id": int(q["event_id"][0]), "title": title, "url": url})
        print(f"{year}: {sum(r['year'] == year for r in rows)} events", file=sys.stderr)
    return pd.DataFrame(rows)


def is_playoff(title: str) -> bool:
    return bool(PLAYOFF_RE.search(title)) and not EXCLUDE_RE.search(title)


def build_inventory(f: Fetcher, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    po = events[events.title.map(is_playoff)]
    for ev in po.itertuples():
        dates = [(u, t) for u, t in links(f.get(ev.url), "show_event.php") if "date=" in u]
        n_before = len(rows)
        for date_url, _ in dates:
            q = parse_qs(urlparse(date_url).query)
            if "date" not in q:  # site navigation link, not a date page
                continue
            date = q["date"][0]
            for int_url, speakers in links(f.get(date_url), "show_interview.php"):
                qi = parse_qs(urlparse(int_url).query)
                if "id" not in qi:
                    continue
                iid = int(qi["id"][0])
                rows.append(
                    {
                        "year": ev.year,
                        "event_id": ev.event_id,
                        "event_title": ev.title,
                        "date": date,
                        "interview_id": iid,
                        "speakers": speakers,
                        "url": int_url,
                    }
                )
        print(
            f"{ev.year} {ev.title}: {len(dates)} dates, {len(rows) - n_before} interviews",
            file=sys.stderr,
        )
    inv = pd.DataFrame(rows)
    if not inv.empty:
        inv["date"] = pd.to_datetime(inv["date"], format="%Y-%m-%d")
        inv = inv.drop_duplicates("interview_id").sort_values(["date", "interview_id"])
    return inv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["events", "inventory", "download"])
    ap.add_argument("--first-year", type=int, default=1992)
    ap.add_argument("--last-year", type=int, default=2026)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between network requests")
    ap.add_argument("--offline", action="store_true", help="use cache only")
    args = ap.parse_args()

    f = Fetcher(delay=args.delay, offline=args.offline)
    INTERIM.mkdir(parents=True, exist_ok=True)
    years = range(args.first_year, args.last_year + 1)

    events = list_events(f, years)
    events.to_csv(INTERIM / "asap_events_all.csv", index=False)
    if args.cmd == "events":
        po = events[events.title.map(is_playoff)]
        print(f"{len(events)} hockey events, {len(po)} match the playoff filter")
        print(po.groupby("year").title.apply(list).to_string())
    else:
        inv = build_inventory(f, events)
        inv.to_csv(INTERIM / "asap_inventory.csv", index=False)
        summary = inv.groupby(["year", "event_title"]).agg(
            dates=("date", "nunique"), interviews=("interview_id", "count")
        )
        summary.to_csv(INTERIM / "asap_inventory_summary.csv")
        print(summary.to_string())
        print(f"\nTotal: {len(inv)} interviews in {len(summary)} events")
        if args.cmd == "download":
            for i, url in enumerate(inv.url, 1):
                f.get(url)
                if i % 100 == 0:
                    print(f"  {i}/{len(inv)} interviews", file=sys.stderr)
    print(f"[network requests: {f.n_network}, cache hits: {f.n_cached}]", file=sys.stderr)


if __name__ == "__main__":
    main()
