"""Pinnacle's close that football-data lacks: what a historical buy would cost (lead, 9 Dec).

Free and read-only: no key, no call to The Odds API. football-data's 2025/26 files carry
Pinnacle's close (PSCH/PSCD/PSCA) only until early or mid January 2026 (E2 late November
2025, E3 late October 2025) and 2026/27's none, so the Blend Lean fit has added no rows
since. Our every-book log holds Pinnacle's close from 28 Oct 2026 (`GAP_END`). This counts,
per league, the played matches before that with no football-data close, and the distinct
historical snapshots a close-only purchase needs at the bought history's close time
(`odds_history.plan_snapshots`, kickoffs within 15 minutes sharing one), less those already
in the paid odds-history cache, at `odds_history.TEN_BOOKS_COST` credits each.

It also sizes the timing variants of docs/leagues.md "Pinnacle's close: football-data's
against our own": snapshots at kickoff - 25 and - 15 minutes for every played match of
`TIMING_SEASON` (2024/25) in the eight leagues.

CLI: `python -m soccer_stats.close_gap [--json PATH]`; `odds-check.yml` `task=close-gap`.
Log line `CLOSE_GAP_JSON`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from soccer_stats import data
from soccer_stats.odds_history import TEN_BOOKS_COST, plan_snapshots, snapshot_path

LEAGUES = ("E0", "SP1", "D1", "I1", "F1", "E1", "E2", "E3")
GAP_YEARS = (2025, 2026)  # 2025/26 and 2026/27
GAP_END = pd.Timestamp("2026-10-28T00:00:00Z")  # the every-book log's start
TIMING_SEASON = 2024
TIMING_MINUTES = (25, 15)
CLOSE_COLS = ("PSCH", "PSCD", "PSCA")
WINDOWS = (  # (label, start, end): where the missing closes sit
    ("before Jan 2026", pd.Timestamp("2025-07-01T00:00:00Z"), pd.Timestamp("2026-01-01T00:00:00Z")),
    ("Jan-Jun 2026", pd.Timestamp("2026-01-01T00:00:00Z"), pd.Timestamp("2026-07-01T00:00:00Z")),
    ("Jul-27 Oct 2026", pd.Timestamp("2026-07-01T00:00:00Z"), GAP_END),
)


def matches(raw: pd.DataFrame) -> pd.DataFrame:
    """A football-data CSV's played matches: UTC kickoff (as `data.season_kickoffs`: the Time
    column is UK local time, 15:00 when missing) and whether Pinnacle's close is there."""
    raw = raw.dropna(subset=["Date"])
    if "FTR" in raw:
        raw = raw[raw["FTR"].notna()]
    times = raw["Time"].fillna("15:00") if "Time" in raw else pd.Series("15:00", index=raw.index)
    local = pd.to_datetime(raw["Date"] + " " + times, dayfirst=True, format="mixed")
    kickoff = local.dt.tz_localize(
        "Europe/London", ambiguous="NaT", nonexistent="shift_forward"
    ).dt.tz_convert("UTC")
    has = pd.Series(True, index=raw.index)
    for col in CLOSE_COLS:
        has &= pd.to_numeric(raw[col], errors="coerce").notna() if col in raw else False
    out = pd.DataFrame({"kickoff": kickoff, "pinnacle_close": has})
    return out.dropna(subset=["kickoff"]).reset_index(drop=True)


def plan(kickoffs, minutes: tuple[int, ...] = ()) -> pd.DataFrame:
    """Snapshot times: the close (kind "close") or, with `minutes`, kickoff - m minutes for
    each (kind "m<m>"), one per 15-minute kickoff group, as the bought history plans them."""
    ks = list(kickoffs)
    if not ks:
        return pd.DataFrame(columns=["kickoff", "kind", "at"])
    if not minutes:
        p = plan_snapshots(ks, looks_hours=())
        return p[p["kind"] == "close"].reset_index(drop=True)
    p = plan_snapshots(ks, looks_hours=tuple(m / 60 for m in minutes))
    p = p[p["kind"] != "close"].copy()
    p["kind"] = p["kind"].map({f"look{m / 60:g}": f"m{m}" for m in minutes})
    return p.reset_index(drop=True)


def count(league: str, ats, raw_dir: Path) -> dict:
    """Distinct snapshot times, how many are already held in the cache, and the credits for
    the rest."""
    ats = sorted(set(ats))
    held = sum(snapshot_path(league, a, raw_dir).exists() for a in ats)
    return {
        "snapshots": len(ats),
        "held": held,
        "to_buy": len(ats) - held,
        "credits": (len(ats) - held) * TEN_BOOKS_COST,
    }


def league_gap(league: str, frames: list[pd.DataFrame], raw_dir: Path) -> dict:
    """One league's missing closes before GAP_END, per window, and their purchase."""
    empty = pd.DataFrame({"kickoff": pd.Series(dtype="datetime64[ns, UTC]"), "pinnacle_close": []})
    ms = pd.concat(frames, ignore_index=True) if frames else empty
    ms = ms[ms["kickoff"] < GAP_END]
    gap = ms[~ms["pinnacle_close"]]
    out = {"league": league, "played": len(ms), "missing": len(gap), "windows": []}
    for label, lo, hi in WINDOWS:
        w = gap[(gap["kickoff"] >= lo) & (gap["kickoff"] < hi)]
        out["windows"].append(
            {"window": label, "missing": len(w), **count(league, plan(w["kickoff"])["at"], raw_dir)}
        )
    out.update(count(league, plan(gap["kickoff"])["at"], raw_dir))
    if len(gap):
        out["first_missing"] = gap["kickoff"].min().isoformat()
    with_close = ms[ms["pinnacle_close"]]
    if len(with_close):
        out["last_with_close"] = with_close["kickoff"].max().isoformat()
    return out


def timing_sample(league: str, frame: pd.DataFrame, raw_dir: Path) -> dict:
    """The timing variants' snapshots (kickoff - 25 and - 15 min) over one season."""
    p = plan(frame["kickoff"], TIMING_MINUTES)
    out = {"league": league, "matches": len(frame)}
    for m in TIMING_MINUTES:
        out[f"m{m}"] = count(league, p[p["kind"] == f"m{m}"]["at"], raw_dir)
    out["credits"] = sum(out[f"m{m}"]["credits"] for m in TIMING_MINUTES)
    return out


def _read(league: str, year: int, raw_dir: Path) -> pd.DataFrame:
    path = data.download(league, year, raw_dir=raw_dir)
    return matches(pd.read_csv(path, encoding="latin-1"))


def run(raw_dir: Path = data.RAW_DIR, leagues=LEAGUES) -> dict:
    gaps, timing, errors = [], [], {}
    for code in leagues:
        try:
            gaps.append(league_gap(code, [_read(code, y, raw_dir) for y in GAP_YEARS], raw_dir))
            timing.append(timing_sample(code, _read(code, TIMING_SEASON, raw_dir), raw_dir))
        except Exception as exc:  # one league's failure is reported, not fatal
            errors[code] = f"{type(exc).__name__}: {exc}"
    return {
        "gap_end": GAP_END.isoformat(),
        "cost_per_snapshot": TEN_BOOKS_COST,
        "gap": gaps,
        "gap_credits": sum(g["credits"] for g in gaps),
        "timing_season": f"{TIMING_SEASON}/{(TIMING_SEASON + 1) % 100:02d}",
        "timing": timing,
        "timing_credits": sum(t["credits"] for t in timing),
        "errors": errors,
    }


def lines(res: dict) -> list[str]:
    out = [f"Close gap (no football-data Pinnacle close, played before {res['gap_end'][:10]}):"]
    for g in res["gap"]:
        ws = "; ".join(
            f"{w['window']} {w['missing']} matches, {w['to_buy']} snapshots"
            for w in g["windows"]
            if w["missing"]
        )
        out.append(
            f"  {g['league']}: {g['missing']} of {g['played']} missing, {g['snapshots']} "
            f"snapshots ({g['held']} held), {g['credits']} credits ({ws})"
        )
    out.append(f"  Total: {res['gap_credits']} credits")
    out.append(f"Timing variants (kickoff - 25 and - 15 min), {res['timing_season']}:")
    for t in res["timing"]:
        out.append(
            f"  {t['league']}: {t['matches']} matches, -25 {t['m25']['to_buy']} and "
            f"-15 {t['m15']['to_buy']} snapshots to buy, {t['credits']} credits"
        )
    out.append(f"  Total: {res['timing_credits']} credits")
    for code, err in res["errors"].items():
        out.append(f"  {code}: failed ({err})")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None, help="write the result here")
    args = ap.parse_args(argv)
    res = run()
    for line in lines(res):
        print(line)
    print("CLOSE_GAP_JSON " + json.dumps(res))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
