"""Late team news, step 1: counts only (docs/lab.md "Late team news").

Reads data-log's ESPN team news (`team_news/<code>_<YYYY-MM>.jsonl`) and the every-book log
(`odds_log/<code>_books_<YYYY-MM>.jsonl`). It never reads a close, a CLV or a result: every
number here is about the moments before kickoff and the prices at the entry moment.

Definitions (as frozen in docs/lab.md):
- the XI time of a match = the earliest `first_confirmed_at` of its two teams (when ESPN's step
  first saw a confirmed XI); `both_at` = the later of the two;
- a moment = one download of the match's prices (`downloaded_at`) with a Pinnacle and a
  DraftKings row. Each publish run downloads odds before it checks ESPN, so the run that first
  sees the XI has its prices from before the news: a moment counts as after the XI only when
  downloaded after `first_confirmed_at`;
- an entry moment = a moment after the XI and more than `CLOSE_MINUTES` before kickoff (the
  −15 close run is never an entry);
- a match is usable when it has a moment at or before the XI and an entry moment.

CLI: `python -m soccer_stats.lab.late_news --log-dir <data-log checkout> --since <ISO>
[--until <ISO>]` (free, no key: it reads a local copy of data-log). Log line
`LATE_NEWS_COUNTS_JSON`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

LEAGUES = ("E0", "SP1", "D1", "I1", "F1", "E1", "E2", "E3", "UCL")
CLOSE_MINUTES = 18  # a moment this close to kickoff belongs to the close run, never an entry
MOVE = 0.01  # Pinnacle's fair chance on a side moved at least 1 point
THRESHOLDS = (0.0, 0.01, 0.02)
STEP_WINDOW = 120  # minutes before kickoff in which run-to-run changes are counted


def _ts(x):
    return pd.Timestamp(x).tz_convert("UTC") if x else None


def _key(r):
    return (r["league"], r["home"], r["away"], r["kickoff"])


def read_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def xi_times(news_rows) -> dict:
    """Per match: {first: earliest team XI, both: when both teams' XIs were in}."""
    per = defaultdict(dict)
    for r in news_rows:
        t = r.get("first_confirmed_at")
        if not t:
            continue
        k = _key(r)
        t = _ts(t)
        side = r.get("side") or r.get("team")
        if side not in per[k] or t < per[k][side]:
            per[k][side] = t
    return {
        k: {"first": min(v.values()), "both": max(v.values()) if len(v) == 2 else None}
        for k, v in per.items()
    }


def moments(book_rows) -> dict:
    """Per match: sorted [(downloaded_at, {book: row})] with both Pinnacle and DraftKings."""
    per = defaultdict(lambda: defaultdict(dict))
    for r in book_rows:
        if r.get("market", "h2h") != "h2h" or r.get("book") not in ("pinnacle", "draftkings"):
            continue
        per[_key(r)][r["downloaded_at"]][r["book"]] = r
    out = {}
    for k, by in per.items():
        ko = _ts(k[3])
        ms = []
        for dl, books in by.items():
            t = _ts(dl)
            if len(books) == 2 and t < ko:
                ms.append((t, books))
        out[k] = sorted(ms, key=lambda m: m[0])
    return out


def _changed(a, b, book):
    pa, pb = a[book]["prices"], b[book]["prices"]
    return any(pa.get(s) != pb.get(s) for s in ("home", "draw", "away"))


def match_row(k, xi, ms):
    ko = _ts(k[3])
    pre = [m for m in ms if m[0] <= xi["first"]]
    post = [m for m in ms if m[0] > xi["first"]]
    entry = [m for m in post if (ko - m[0]).total_seconds() / 60 > CLOSE_MINUTES]
    row = {
        "league": k[0],
        "match": f"{k[1]} v {k[2]}",
        "kickoff": k[3],
        "xi_min": (ko - xi["first"]).total_seconds() / 60,
        "both_gap": (xi["both"] - xi["first"]).total_seconds() / 60 if xi["both"] else None,
        "pre": len(pre),
        "post": len(post),
        "entry": len(entry),
        "usable": bool(pre and entry),
    }
    if not row["usable"]:
        return row
    p0, e = pre[-1], entry[0]
    row["lag"] = (e[0] - xi["first"]).total_seconds() / 60
    row["entry_min"] = (ko - e[0]).total_seconds() / 60
    pin0, pin1 = p0[1]["pinnacle"]["fair"], e[1]["pinnacle"]["fair"]
    dk0, dk1 = p0[1]["draftkings"]["prices"], e[1]["draftkings"]["prices"]
    moves = {s: pin1[s] - pin0[s] for s in ("home", "draw", "away")}
    row["pin_moved"] = max(abs(v) for v in moves.values()) >= MOVE
    row["dk_changed"] = _changed(p0[1], e[1], "draftkings")
    row["dk_moved_side"] = {}
    trig = {}
    pre_gap = {}
    for t in THRESHOLDS:
        hits = []
        before = []
        for s in ("home", "draw", "away"):
            gap_now = dk1[s] * pin1[s] - 1
            gap_pre = dk0[s] * pin0[s] - 1
            if moves[s] >= MOVE and dk1[s] == dk0[s] and gap_now >= t:
                hits.append(s)
            if gap_pre >= t:
                before.append(s)
        trig[f"{t:.2f}"] = hits
        pre_gap[f"{t:.2f}"] = before
    row["trigger"] = trig
    row["gap_before_xi"] = pre_gap
    return row


def step_changes(k, xi, ms):
    """Run-to-run changes within STEP_WINDOW minutes of kickoff, per book, before/after the XI."""
    ko = _ts(k[3])
    out = []
    for a, b in zip(ms, ms[1:], strict=False):
        if (ko - a[0]).total_seconds() / 60 > STEP_WINDOW:
            continue
        where = "before" if b[0] <= xi["first"] else ("across" if a[0] <= xi["first"] else "after")
        for book in ("pinnacle", "draftkings"):
            out.append(
                {
                    "book": book,
                    "where": where,
                    "changed": _changed(a[1], b[1], book),
                    "step_min": (b[0] - a[0]).total_seconds() / 60,
                }
            )
    return out


def _pct(xs, qs=(10, 50, 90)):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {f"p{q}": round(float(np.percentile(xs, q)), 1) for q in qs}


def counts(log_dir: Path, since: str, until: str | None = None) -> dict:
    since_t = _ts(since)
    until_t = _ts(until) if until else None
    news, books = [], []
    for code in LEAGUES:
        for p in sorted((log_dir / "team_news").glob(f"{code}_*.jsonl")):
            news += read_jsonl(p)
        for p in sorted((log_dir / "odds_log").glob(f"{code}_books_*.jsonl")):
            books += read_jsonl(p)
    xis = xi_times(news)
    ms = moments(books)
    in_window = {
        k: v
        for k, v in xis.items()
        if _ts(k[3]) >= since_t and (until_t is None or _ts(k[3]) < until_t)
    }
    rows, steps = [], []
    no_books = 0
    for k, xi in sorted(in_window.items(), key=lambda kv: kv[0][3]):
        m = ms.get(k)
        if not m:
            no_books += 1
            continue
        rows.append(match_row(k, xi, m))
        steps += step_changes(k, xi, m)
    usable = [r for r in rows if r["usable"]]
    days = None
    if rows:
        ks = [_ts(r["kickoff"]) for r in rows]
        days = round((max(ks) - min(ks)).total_seconds() / 86400 + 1, 1)
    step_share = {}
    for book in ("pinnacle", "draftkings"):
        for where in ("before", "across", "after"):
            s = [x for x in steps if x["book"] == book and x["where"] == where]
            if s:
                step_share[f"{book}_{where}"] = {
                    "steps": len(s),
                    "changed": round(sum(x["changed"] for x in s) / len(s), 3),
                    "median_step_min": round(float(np.median([x["step_min"] for x in s])), 1),
                }
    trig = {}
    for t in THRESHOLDS:
        key = f"{t:.2f}"
        hit = [r for r in usable if r["trigger"][key]]
        trig[key] = {
            "matches": len(hit),
            "already_gap_before_xi": sum(
                1 for r in hit if set(r["trigger"][key]) & set(r["gap_before_xi"][key])
            ),
            "per_day": round(len(hit) / days, 2) if days else None,
        }
    by_league = defaultdict(lambda: {"matches": 0, "usable": 0})
    for r in rows:
        by_league[r["league"]]["matches"] += 1
        by_league[r["league"]]["usable"] += r["usable"]
    entry_hist = defaultdict(int)
    for r in rows:
        entry_hist[min(r["entry"], 4)] += 1
    return {
        "since": since,
        "until": until,
        "days": days,
        "matches_with_xi": len(in_window),
        "no_book_rows": no_books,
        "with_book_rows": len(rows),
        "usable": len(usable),
        "by_league": dict(by_league),
        "xi_minutes_before_kickoff": _pct([r["xi_min"] for r in rows]),
        "both_xis_gap_min": _pct([r["both_gap"] for r in rows if r["both_gap"] is not None]),
        "entry_moments": {str(k): v for k, v in sorted(entry_hist.items())},
        "lag_xi_to_entry_min": _pct([r["lag"] for r in usable]),
        "entry_minutes_before_kickoff": _pct([r["entry_min"] for r in usable]),
        "pinnacle_moved_1pt": sum(r["pin_moved"] for r in usable),
        "draftkings_changed": sum(r["dk_changed"] for r in usable),
        "pinnacle_moved_dk_unchanged": sum(r["pin_moved"] and not r["dk_changed"] for r in usable),
        "steps": step_share,
        "triggers": trig,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Late team news, step 1 counts (no close read).")
    ap.add_argument("--log-dir", required=True, type=Path)
    ap.add_argument("--since", required=True)
    ap.add_argument("--until", default=None)
    a = ap.parse_args(argv)
    res = counts(a.log_dir, a.since, a.until)
    print("LATE_NEWS_COUNTS_JSON " + json.dumps(res))
    return res


if __name__ == "__main__":
    main()
