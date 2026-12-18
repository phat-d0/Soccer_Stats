"""Command line entry point.

soccer-stats backtest --league E0 --seasons 2019-2024
soccer-stats backtest --league E0 --seasons 2019-2024 --xg-weight 0 0.5 0.7 1
soccer-stats publish --out _site
soccer-stats log-odds --site _site --log-dir ../log
soccer-stats paper --site _site --log-dir ../log
soccer-stats backfill-odds --seasons 2025 --dry-run
soccer-stats backtest-dk --seasons 2023-2025 --out dk_trades.csv
soccer-stats match-markets --seasons 2017-2025 --json out/match_markets.json
"""

from __future__ import annotations

import argparse
import functools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_stats import backtest, dashboard
from soccer_stats.data import current_season, load_matches
from soccer_stats.models import DixonColes
from soccer_stats.xg import with_xg


def _years(spec: str) -> list[int]:
    """'2019-2023' -> [2019, ..., 2023]; '2021' -> [2021]; 'now' is the season in
    progress ('2023-now')."""
    lo, _, hi = spec.partition("-")
    lo_y = current_season() if lo == "now" else int(lo)
    hi_y = current_season() if hi == "now" else int(hi or lo_y)
    return list(range(lo_y, hi_y + 1))


def _season_not_ready(league: str, year: int) -> str | None:
    """Why a season can't be backtested yet (no played match in football-data's or
    Understat's file, or a file can't be read), or None when it can."""
    from soccer_stats.player_data import season_matches

    try:
        played = len(load_matches([league], [year]))
        understat = int(season_matches(league, year)["played"].sum())
    except Exception as exc:  # file not posted yet, or a source down
        return f"its data can't be read yet ({type(exc).__name__})"
    if not played or not understat:
        return "no matches played yet"
    return None


def cmd_backtest(args: argparse.Namespace) -> None:
    matches = load_matches(args.league, _years(args.seasons))
    if args.xg or any(w > 0 for w in args.xg_weight):
        matches, err = with_xg(matches)
        print(err or f"xG attached to {matches['home_xg'].notna().mean():.0%} of matches")
    start = args.start or f"{_years(args.seasons)[0] + args.burn_in}-08-01"

    results = {}
    for w in args.xg_weight:
        factory = functools.partial(DixonColes, xg_weight=w)
        preds = backtest.walk_forward(
            matches, start=start, lookback_days=args.lookback, model_factory=factory
        )
        preds = backtest.add_market_probs(preds)
        results[w] = preds
        bets = backtest.simulate_bets(preds, min_edge=args.min_edge)
        sc = backtest.score(preds)
        print(f"\n=== xg_weight={w}: {len(preds)} matches predicted from {start} ===")
        print(sc.round(4).to_string())
        print("Bets at opening Pinnacle odds:")
        for k, v in backtest.summarize_bets(bets).items():
            print(f"  {k:>15}: {v:.4f}" if isinstance(v, float) else f"  {k:>15}: {v}")

    if len(results) > 1:
        print("\n=== Model log loss by xg_weight (lower is better) ===")
        for w, preds in results.items():
            sc = backtest.score(preds)
            gap = sc.loc["model", "log_loss"] - sc.loc["market", "log_loss"]
            print(f"  {w:>4}: {sc.loc['model', 'log_loss']:.4f}  (vs market {gap:+.4f})")

    if args.out:
        list(results.values())[-1].to_csv(args.out, index=False)
        print(f"\nPredictions written to {args.out}")


def cmd_publish(args: argparse.Namespace) -> None:
    from soccer_stats.publish import publish

    out = publish(Path(args.out), league=args.league)
    print(
        f"Site written to {out}/ (open index.html via a local server, e.g. "
        f"python -m http.server -d {out})"
    )


def cmd_log_news(args: argparse.Namespace) -> None:
    import json

    from soccer_stats.players import append_news_log

    snapshot = json.loads(Path(args.snapshot).read_text())
    n = append_news_log(snapshot, Path(args.log_dir))
    print(f"{n} team-news changes logged")


def cmd_log_odds(args: argparse.Namespace) -> None:
    """Append the build's DraftKings prices to odds_log/ (no API calls; deduplicated)."""
    import json

    from soccer_stats import odds_log

    data = json.loads((Path(args.site) / "data.json").read_text())
    now = pd.Timestamp.now(tz="UTC")
    rows = odds_log.rows_from_data(data, now, args.league)
    n = odds_log.append(Path(args.log_dir), rows, args.league)
    print(f"Odds log: {n} new rows ({len(rows)} priced fixture markets this build)")
    books = odds_log.book_rows_from_data(data, now, args.league)
    nb = odds_log.append(Path(args.log_dir), books, args.league, kind=odds_log.BOOKS)
    counts: dict[str, int] = {}
    for r in books:
        counts[r["book"]] = counts.get(r["book"], 0) + 1
    print(
        f"Every-book log: {nb} new rows ({len(books)} book prices this build: "
        + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none")
        + ")"
    )


def cmd_log_team_totals(args: argparse.Namespace) -> None:
    """Append the build's team-total rows and calls to odds_log/ (deduplicated)."""
    from soccer_stats import team_totals

    rows, calls = team_totals.log(Path(args.pending), Path(args.log_dir))
    print(f"Team-total log: {rows} new rows, {calls} new calls")


def cmd_log_corners(args: argparse.Namespace) -> None:
    """Append the build's Pinnacle team-corner rows and calls to odds_log/ (deduplicated)."""
    from soccer_stats import corners_live

    rows, calls = corners_live.log(Path(args.pending), Path(args.log_dir))
    print(f"Corner log: {rows} new rows, {calls} new calls")


def cmd_estimate_corners(args: argparse.Namespace) -> None:
    """Credits to log Pinnacle's team corners, a look (24 h) and a close per match, one
    credit a call, in the eight leagues of the live corner test (corners_live.LEAGUES;
    estimate only: no key, no calls). `--extra-leagues` prices leagues outside it apart."""
    from soccer_stats import corners_live
    from soccer_stats.data import season_kickoffs
    from soccer_stats.leagues import LEAGUES
    from soccer_stats.xg import load_schedule

    months = [pd.Timestamp(f"{m.strip()}-01", tz="UTC") for m in args.months.split(",")]
    extra = [c.strip() for c in (args.extra_leagues or "").split(",") if c.strip()]
    extra = [c for c in extra if c not in corners_live.LEAGUES]
    print("Team-corner snapshots at Pinnacle: credits per month (estimate; look + close,")
    print("1 credit a call; goals-only leagues use their calendar a year earlier)")

    def month_estimate(code, start, end):
        year = start.year if start.month >= 7 else start.year - 1
        s, e = start, end
        if LEAGUES[code].understat:
            ks = list(load_schedule(code, year, include_played=True)["kickoff"])
        else:  # football-data has played matches only: the month a year earlier
            s = start - pd.DateOffset(years=1)
            e = s + pd.offsets.MonthBegin(1)
            ks = list(season_kickoffs(code, year - 1))
        return corners_live.estimate({code: ks}, s, e)[code]

    grand, grand_extra = 0, dict.fromkeys(extra, 0)
    for start in months:
        end = start + pd.offsets.MonthBegin(1)
        total, parts = 0, []
        for code in corners_live.LEAGUES:
            try:
                est = month_estimate(code, start, end)
            except Exception as exc:  # no schedule: say so rather than guess
                parts.append(f"{code} unavailable ({type(exc).__name__})")
                continue
            total += est["credits"]
            parts.append(f"{code} {est['matches']} matches {est['credits']}")
        grand += total
        print(f"  {start:%b %Y}: {total} credits ({'; '.join(parts)})")
        for code in extra:  # leagues not in the live corner test (priced only, not counted)
            try:
                est = month_estimate(code, start, end)
            except Exception as exc:  # noqa: BLE001
                print(f"    not in the corner test, {code}: unavailable ({type(exc).__name__})")
                continue
            grand_extra[code] += est["credits"]
            print(
                f"    not in the corner test, {code}: {est['matches']} matches "
                f"{est['calls']} calls {est['credits']} credits"
            )
    n = max(len(months), 1)
    print(
        f"Average a month over {len(months)} month(s): {grand / n:.0f} "
        f"(cap {corners_live.CORNERS_MONTHLY_CAP})"
    )
    if extra:
        print(
            "Not in the corner test, average a month (would add): "
            + ", ".join(f"{c} {v / n:.0f}" for c, v in grand_extra.items())
        )
    # A check of the live model (f) on whatever football-data files are cached (no calls).
    now = pd.Timestamp.now(tz="UTC")
    for code in corners_live.LEAGUES:
        try:
            info = corners_live.TeamCornersF().fit(corners_live.corner_matches(code), now).info()
            print(f"  model (f) {code}: {info}")
        except Exception as exc:  # noqa: BLE001  files not cached here
            print(f"  model (f) {code}: unavailable ({type(exc).__name__}: {exc})")


def cmd_team_totals_report(args: argparse.Namespace) -> None:
    """Model and look price vs FanDuel's de-margined team-total close (no key)."""
    import json

    from soccer_stats import team_totals
    from soccer_stats.odds_feed import TEAM_TOTAL_LEAGUES

    rows = team_totals.load_rows(Path(args.log_dir))
    if rows.empty:
        print("Team totals: nothing logged yet")
        return
    results = load_matches(list(TEAM_TOTAL_LEAGUES), [current_season()])
    # Round 13: FanDuel against the main market (docs/totals.md); counts only below the gate.
    rule = None
    if args.rule:
        cand, t = args.rule.split(":")
        rule = (cand.strip(), float(t))
        if rule[0] not in team_totals.MM_CANDIDATES or not args.after:
            raise SystemExit(f"--rule needs one of {team_totals.MM_CANDIDATES} and --after")
    dk = team_totals.load_dk(Path(args.log_dir))
    mm = team_totals.market_report(
        rows, dk, results, min_matches=args.min_matches, after=args.after or None, rule=rule
    )
    # The older model-vs-close report scores candidate (b)'s outcomes, so it waits for the
    # round-13 gate too: the development run stays the only look (amendment 1).
    team = rows[team_totals.market_kind(rows) == "team_totals"]
    out = team_totals.report(
        team, results, min_matches=team_totals.gated_min_matches(mm, args.min_matches)
    )
    print(json.dumps(out, indent=1, default=str))
    print("MARKET_TEST_JSON " + json.dumps(mm, default=str))


def cmd_understat_probe(args: argparse.Namespace) -> None:
    """What Understat's endpoints answer now and what the raw cache holds (no key)."""
    import json

    from soccer_stats.xg import probe

    for row in probe():
        print("UNDERSTAT_PROBE " + json.dumps(row, default=str), flush=True)


def cmd_understat_repair(args: argparse.Namespace) -> None:
    """Put good Understat league files from an older raw cache over bad current ones."""
    import json
    from pathlib import Path

    from soccer_stats.xg import repair_from

    rows = repair_from(Path(args.old), Path(args.raw))
    for row in rows:
        print("UNDERSTAT_REPAIR " + json.dumps(row), flush=True)
    copied = sum(r["action"] == "copied" for r in rows)
    print(f"Understat repair: {copied} of {len(rows)} files copied from {args.old}")


def cmd_understat_backfill(args: argparse.Namespace) -> None:
    """Every requested Understat league-season into the good-copy folder (no key)."""
    import json

    from soccer_stats.xg import LEAGUES, backfill

    leagues = [c.strip() for c in (args.leagues or "").split(",") if c.strip()] or list(LEAGUES)
    lo, _, hi = args.seasons.partition("-")
    years = range(int(lo), int(hi or lo) + 1)
    rows = backfill(leagues, years)
    for r in rows:
        print("UNDERSTAT_BACKFILL " + json.dumps(r), flush=True)
    n = {k: sum(r["status"] == k for r in rows) for k in ("ok", "kept", "failed")}
    print(
        f"Understat backfill: {n['ok']} new, {n['kept']} already kept, {n['failed']} failed "
        f"of {len(rows)} league-seasons"
    )


def cmd_understat_wayback(args: argparse.Namespace) -> None:
    """Which missing Understat seasons the Wayback Machine holds (counts only; no key, writes
    nothing into the good-copy folder)."""
    import json

    from soccer_stats import xg_wayback as wb

    leagues = [c.strip() for c in (args.leagues or "").split(",") if c.strip()]
    wanted = {c: y for c, y in wb.WANTED.items() if not leagues or c in leagues}
    if args.seasons:
        lo, _, hi = args.seasons.partition("-")
        years = range(int(lo), int(hi or lo) + 1)
        wanted = {c: [y for y in years] for c in (leagues or wb.WANTED)}
    if args.mode == "compare":  # step 1: archived copies against the files we hold
        from soccer_stats.xg import GOOD_DIR

        rows = wb.compare_held(wb.COMPARE, GOOD_DIR)
        for r in rows:
            print("WAYBACK_COMPARE " + json.dumps(r), flush=True)
        n = sum(r.get("differ", 0) for r in rows)
        top = max((r.get("max_xg_diff", 0) for r in rows), default=0)
        print(
            f"Wayback compare: {len(rows)} held seasons, {n} matches differ, largest xG diff {top}"
        )
        return
    if args.mode == "goals":  # every loaded copy's goals against football-data's
        from soccer_stats.xg import GOOD_DIR

        rows = wb.goals_check_loaded(GOOD_DIR)
        for r in rows:
            print("WAYBACK_GOALS " + json.dumps(r), flush=True)
            print(
                f"  {r['league']:4} {r['season']}/{(r['season'] + 1) % 100:02d}: "
                + (
                    r["error"]
                    if "error" in r
                    else f"football-data {r['fd']}, Understat {r['understat']}, "
                    f"joined {r['joined']}, "
                    f"goals disagree {r['disagree']}"
                )
            )
        bad = sum(r.get("disagree", 0) for r in rows)
        print(f"Wayback goals check: {len(rows)} loaded seasons, {bad} joined matches disagree")
        return
    if args.mode == "load":  # step 2: complete copies into the good-copy folder
        import pandas as pd

        from soccer_stats.xg import GOOD_DIR

        now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        rows = wb.load_wanted(wanted, GOOD_DIR, now, minutes=args.minutes)
        for r in rows:
            print("WAYBACK_LOAD " + json.dumps(r), flush=True)
        print(wb.table(rows))
        n = sum(1 for r in rows if r.get("loaded"))
        print(f"Wayback load: {n} of {len(rows)} league-seasons loaded into the good-copy folder")
        for r in rows:
            if r.get("loaded"):
                print(f"  {r['league']} {r['season']}: sha256 {r['sha256']} from {r['url']}")
        return
    out = Path(args.out) if args.out else None
    rows = wb.probe(wanted, out, minutes=args.minutes)
    for r in rows:
        print("WAYBACK_PROBE " + json.dumps(r), flush=True)
    print(wb.table(rows))
    n = {k: sum(r["status"] == k for r in rows) for k in ("ok", "no capture", "no good capture")}
    full = sum(1 for r in rows if r.get("complete"))
    print(
        f"Wayback probe: {n['ok']} of {len(rows)} league-seasons with a good capture "
        f"({full} with every football-data match played), {n['no capture']} without a capture, "
        f"{n['no good capture']} with captures that don't pass"
    )


def cmd_espn_probe(args: argparse.Namespace) -> None:
    """Which ESPN league slugs answer, their team names and summary shape (no key)."""
    import json

    from soccer_stats import espn_news
    from soccer_stats.edge.market_probe import football_data_teams

    leagues = [c.strip() for c in (args.leagues or "").split(",") if c.strip()] or None
    known = {}
    for code in leagues or espn_news.SLUGS:  # football-data's clubs, for the name check
        try:
            known[code] = football_data_teams(code, current_season())
        except Exception as exc:  # noqa: BLE001  file not posted yet: names unchecked
            print(f"{code}: football-data clubs unavailable ({type(exc).__name__})")
    res = espn_news.probe(back=args.back, leagues=leagues, known=known)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    for code, info in res.items():
        c = info.get("names")
        if c:
            print(
                f"NAMES {code}: ESPN {len(info['teams'])} teams, unmatched {c['unmatched']}, "
                f"clashes {c['clashes']}, no ESPN event for {c['unseen']}"
            )


def cmd_log_team_news(args: argparse.Namespace) -> None:
    """Append the build's ESPN team news to team_news/ (deduplicated; no API calls)."""
    import json

    from soccer_stats import espn_news

    data = json.loads((Path(args.site) / "data.json").read_text())
    rows = espn_news.rows_from_data(data, pd.Timestamp.now(tz="UTC"))
    n = espn_news.log(Path(args.log_dir), rows)
    print(f"Team-news log: {n} new rows ({len(rows)} team rows this build)")


def cmd_estimate_credits(args: argparse.Namespace) -> None:
    """Expected Odds API credits per league for a month under the refresh rules."""
    from soccer_stats.data import season_kickoffs
    from soccer_stats.leagues import LEAGUES
    from soccer_stats.odds_feed import estimate_credits
    from soccer_stats.xg import load_schedule

    month_start = pd.Timestamp(f"{args.month}-01", tz="UTC")
    year = month_start.year if month_start.month >= 7 else month_start.year - 1
    total, off = 0, {}
    print(f"Odds API credits for {args.month} (refresh rules only; an upper bound):")
    cups = [f"{lg.name}{' (live)' if lg.live else ''}" for lg in LEAGUES.values() if lg.cup]
    for code, lg in LEAGUES.items():
        if lg.cup:  # no football-data calendar: priced by estimate-cups on ESPN's
            continue
        start, note = month_start, ""
        try:
            if lg.understat:  # Understat lists the whole season, kickoff times included
                kickoffs = list(load_schedule(code, year, include_played=True)["kickoff"])
            else:  # football-data only has played matches: use the month a year earlier
                start = month_start - pd.DateOffset(years=1)
                kickoffs = list(season_kickoffs(code, year - 1))
                note = f", {start:%b %Y} calendar"
        except Exception as exc:  # no schedule: say so rather than guess
            print(f"  {lg.name:<15} schedule unavailable ({type(exc).__name__})")
            continue
        end = start + pd.offsets.MonthBegin(1)
        e = estimate_credits(code, kickoffs, start, end)
        if lg.live:
            total += e["credits"]
        else:  # registered off (none of football-data's today): priced, not counted
            off[code] = e["credits"]
        month = [k for k in kickoffs if start <= k < end]
        times = len({(k.hour, k.minute) for k in month})
        print(
            f"  {lg.name:<15} {'live' if lg.live else 'off ':<4}  {e['matches']:>3} matches  "
            f"{e['calls']:>4} calls  {e['credits']:>5} credits ({lg.odds_policy}; "
            f"{times} distinct kickoff times{note})"
        )
    print(f"Live leagues now: {total} credits")
    if off:
        print(
            "Not live (switching each on would add): "
            + ", ".join(f"{c} {n}" for c, n in off.items())
            + f"; together {sum(off.values())} credits"
        )
    if cups:
        print(
            f"UEFA cups ({', '.join(cups)}): not counted above; priced by estimate-cups "
            "(ESPN calendar)"
        )


def cmd_estimate_cups(args: argparse.Namespace) -> None:
    """The UEFA cups' cost (docs/leagues.md "European cups"): ESPN's calendar replayed
    under the matchday rule, snapshot and historical costs, football-data team coverage.
    No Odds API key and no credits."""
    import json

    from soccer_stats import cups

    seasons = [int(s) for s in args.seasons.split(",") if s.strip()]
    res = cups.run(seasons, every_day=args.every_day, teams=not args.no_teams)
    print(cups.report(res))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, default=str))
    print("CUPS_JSON " + json.dumps(cups.summary(res), default=str))


def cmd_cup_corners(args: argparse.Namespace) -> None:
    """The cup corners model (docs/totals.md "Cup corners model"): the coverage count, or
    the pre-registered walk-forward evaluation. ESPN and football-data only."""
    from soccer_stats import cup_corners

    cup_corners.cli(args.coverage_only, args.workers, args.json)


def cmd_backfill_cup_odds(args: argparse.Namespace) -> None:
    """A UEFA cup's historical closes (Pinnacle and DraftKings h2h) on ESPN's calendar, one
    bulk snapshot per kickoff slot, never past --cap (0 = dry run: no Odds API calls)."""
    from soccer_stats import cup_odds

    seasons = [int(s) for s in args.seasons.split(",") if s.strip()]
    cup_odds.cli(
        args.cup,
        seasons,
        args.cap,
        state=args.state,
        pending=args.pending,
        json_path=args.json,
        retry=not args.no_retry,
    )


def cmd_log_cup_odds(args: argparse.Namespace) -> None:
    """Append a cup-odds run's rows and calls to data-log's odds_history/ (deduplicated)."""
    from soccer_stats import cup_odds

    rows, calls = cup_odds.log(Path(args.pending), Path(args.log_dir), args.cup)
    print(f"Cup odds log: {rows} new rows, {calls} new calls")


def cmd_log_inplay_events(args: argparse.Namespace) -> None:
    """The odds-only in-play competitions' free events lists (publish.yml's data-log step):
    new kickoffs into data-log's odds_log/, read by close_runs and inplay_log."""
    import os

    from soccer_stats import inplay_events

    key = os.environ.get("ODDS_API_KEY", "")
    try:
        res = inplay_events.fetch(Path(args.log_dir), key)
    except Exception as exc:  # noqa: BLE001  never print a URL (it holds the key)
        res = {"asked": 0, "inactive": 0, "events": 0, "new": 0, "credits": 0}
        res["stop"] = type(exc).__name__
    line = inplay_events.summary_line(res)
    print(line.replace(key, "***") if key else line)


def cmd_log_inplay(args: argparse.Namespace) -> None:
    """Half-time in-play snapshots (inplay.yml): one live h2h call per league with a
    kickoff in a snapshot window, logged to data-log's odds_log/ with ESPN's score."""
    import json
    import os

    from soccer_stats import inplay_log

    key = os.environ.get("ODDS_API_KEY", "")
    try:
        res = inplay_log.run(Path(args.log_dir), key, out_dir=Path(args.pending))
    except Exception as exc:  # noqa: BLE001  never print a URL (it holds the key)
        res = {"calls": 0, "credits": 0, "rows": 0, "stop": type(exc).__name__, "log": []}
    for line in res.get("log") or []:
        print(" ", line)
    print(inplay_log.summary_line(res))
    text = json.dumps(res, default=str)
    print("INPLAY_LOG_JSON", text.replace(key, "***") if key else text)


def cmd_close_plan(args: argparse.Namespace) -> None:
    """When closes.yml should dispatch publish.yml so close snapshots land in their window
    (reads data-log's odds_log files only: no key, no calls)."""
    import json

    from soccer_stats import close_runs

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    ks = close_runs.kickoffs(args.log_dir)
    p = close_runs.plan(
        ks,
        now,
        args.horizon_hours,
        inplay_ks=close_runs.inplay_kickoffs(args.log_dir),
        goalscorer_ks=close_runs.goalscorer_kickoffs(args.log_dir),
        lineup_ks=ks,
    )
    print(close_runs.describe(p))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(close_runs.to_json(p)))


def cmd_publish_heartbeat(args: argparse.Namespace) -> None:
    """Print "due" when closes.yml should dispatch the workflow (publish: the newest publish
    run was created HEARTBEAT or more ago, lead 9 Nov; caches: the newest caches run not
    cancelled was created CACHES_HEARTBEAT or more ago, lead 12 Nov; or there is none),
    else "ok"."""
    from soccer_stats import close_runs

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    if args.workflow == "caches":
        print("due" if close_runs.caches_due(args.last, now) else "ok")
        return
    # "own": the list says due but this planner dispatched publish.yml itself under 75 min ago.
    print(close_runs.heartbeat_check(args.last, args.own or None, now))


def cmd_newest_run(args: argparse.Namespace) -> None:
    """Print the newest created_at in --runs and --also (close_runs.newest_created; lead, 17 Dec:
    GitHub's runs list sometimes puts an old run first; 18 Dec: or returns a whole stale list,
    so the planner passes the newest it has seen and its own dispatches), or "?" when the file
    is missing or unreadable
    (closes.yml then logs that it could not read the runs). Prints "" for an empty list."""
    import json

    from soccer_stats import close_runs

    try:
        runs = json.loads(Path(args.runs).read_text())
    except (OSError, ValueError):
        print("?")
        return
    if not isinstance(runs, list):
        print("?")
        return
    print(close_runs.newest_created(runs, skip_cancelled=args.skip_cancelled, also=args.also))


def cmd_close_watchdog(args: argparse.Namespace) -> None:
    """Print "redispatch" when a close or settle dispatch has no publish run to show for it
    (close_runs.watchdog_due; lead, 16 Nov), else "ok"; with --runs-again (the list read
    again about a minute later; lead, 3 Dec) "found" when only the second read shows the run
    (close_runs.watchdog_verdict). --runs: a JSON list of publish.yml runs {created_at, status,
    conclusion}; a missing or unreadable file counts as none."""
    import json

    from soccer_stats import close_runs

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")

    def read(path):
        try:
            return json.loads(Path(path).read_text()) if path else None
        except (OSError, ValueError):
            return None

    runs = read(args.runs)
    # --runs-again: the list read again WATCH_RETRY later; without it a first "redispatch"
    # stands (the workflow then reads again and asks once more).
    again = read(args.runs_again) if args.runs_again else None
    if args.runs_again and again is None:
        again = []
    kick = args.kickoff or None
    print(close_runs.watchdog_verdict(args.kind, args.dispatched, kick, runs, again, now))


def cmd_lineup_check(args: argparse.Namespace) -> None:
    """Print "send" or "skip", a tab and the reason, for a lineup run (close_runs.lineup_decision;
    lead, 25 Nov). --busy: publish runs running or waiting on the branch, or "?" when the runs
    list was unreadable after the retry; --plan: the planner's JSON (its `dispatch` list)."""
    import json

    from soccer_stats import close_runs

    busy = None if args.busy.strip() in ("", "?") else int(args.busy)
    try:
        plan = json.loads(Path(args.plan).read_text()) if args.plan else {}
    except (OSError, ValueError):
        plan = {}
    planned = [
        (pd.Timestamp(d["epoch"], unit="s", tz="UTC"), d.get("kind", "close"))
        for d in plan.get("dispatch", [])
        if isinstance(d, dict) and d.get("epoch") is not None
    ]
    at = pd.Timestamp(int(args.at), unit="s", tz="UTC") if args.at.isdigit() else args.at
    send, reason = close_runs.lineup_decision(busy, at, planned)
    print(("send" if send else "skip") + "\t" + reason)


def cmd_estimate_team_totals(args: argparse.Namespace) -> None:
    """Credits to log team-total prices per match under each snapshot plan (estimate only:
    no key, no calls). Replays each league's real fixture calendar (Understat)."""
    from soccer_stats.leagues import LEAGUES
    from soccer_stats.odds_feed import (
        SNAPSHOT_PLANS,
        TEAM_TOTAL_LEAGUES,
        estimate_snapshot_credits,
        matches_by,
    )
    from soccer_stats.xg import load_schedule

    months = [pd.Timestamp(f"{m.strip()}-01", tz="UTC") for m in args.months.split(",")]
    year = months[0].year if months[0].month >= 7 else months[0].year - 1
    kickoffs = {}
    for code in TEAM_TOTAL_LEAGUES:
        try:
            kickoffs[code] = list(load_schedule(code, year, include_played=True)["kickoff"])
        except Exception as exc:  # no schedule: say so rather than guess
            print(f"  {LEAGUES[code].name}: schedule unavailable ({type(exc).__name__})")
    markets = (1, 2)  # team_totals; + totals (live from 10 Oct: 2 credits a call)
    print("Team-total snapshots: credits per month (estimate; 1 credit per market per call)")
    print("  plan: lean = close only; base = 24 h + close; rich = 24 h + 6 h + close")
    grand = {(p, m): 0 for p in SNAPSHOT_PLANS for m in markets}
    for start in months:
        end = start + pd.offsets.MonthBegin(1)
        print(f"{start:%b %Y}")
        month_total = {(p, m): 0 for p in SNAPSHOT_PLANS for m in markets}
        for code, ks in kickoffs.items():
            cells = []
            for plan in SNAPSHOT_PLANS:
                e = estimate_snapshot_credits(code, ks, start, end, plan)
                for m in markets:
                    month_total[(plan, m)] += e["calls"] * m
                cells.append(f"{plan} {e['calls']:>3}/{2 * e['calls']:>3}")
            base = estimate_snapshot_credits(code, ks, start, end, "base")
            print(
                f"  {LEAGUES[code].name:<15} {base['matches']:>3} matches  "
                + "  ".join(cells)
                + f"  (close within 30 min: {base['close_in_window']})"
            )
        for k, v in month_total.items():
            grand[k] += v
        print(
            "  All five        "
            + "  ".join(
                f"{p} {month_total[(p, 1)]:>4}/{month_total[(p, 2)]:>4}" for p in SNAPSHOT_PLANS
            )
        )
    n = len(months)
    print(f"Average a month over {n} month(s) (team_totals / + totals, live since 10 Oct):")
    for plan in SNAPSHOT_PLANS:
        print(f"  {plan:<5} {grand[(plan, 1)] / n:>6.0f} / {grand[(plan, 2)] / n:>6.0f}")
    since = pd.Timestamp(args.since, tz="UTC")
    allk = [k for ks in kickoffs.values() for k in ks]
    print(f"Priced matches from {since:%d %b %Y} (all five leagues; E0 alone):")
    e0 = kickoffs.get("E0", [])
    for w in (4, 8):
        print(f"  {w} weeks: {matches_by(allk, since, w)}; E0 {matches_by(e0, since, w)}")
    for label, ks in (("all five", allk), ("E0", e0)):
        weeks = next((w for w in range(1, 53) if matches_by(ks, since, w) >= 150), None)
        print(
            f"  150 matches ({label}): {weeks} weeks" if weeks else f"  150 ({label}): over a year"
        )


def cup_and_league_results(codes: list[str], season: int, cup_results=None) -> pd.DataFrame:
    """Results for paper settlement: football-data's files for the domestic leagues, and
    ESPN's scoreboard for a UEFA cup (cup_model.cup_results: 90-minute scores, ESPN's names
    as on the cards). One source failing never costs the other: its trades stay open until
    a later build. `result_source` says which ("football-data" / "espn"); domestic trades
    football-data can't settle yet are asked of ESPN separately (espn_settlement)."""
    from soccer_stats import cup_model
    from soccer_stats.leagues import LEAGUES

    cup_results = cup_results or cup_model.cup_results
    domestic = [c for c in codes if not (LEAGUES.get(c) and LEAGUES[c].cup)]
    frames = []
    try:  # every league with fixtures or trades this build (leagues.py), primary first
        frames.append(
            load_matches(domestic, [season - 1, season]).assign(result_source="football-data")
        )
    except Exception as exc:  # no results: trades stay open until the next build
        print(f"Results unavailable ({type(exc).__name__}); nothing settled this time")
    for code in codes:
        if code in domestic:
            continue
        try:
            budget = cup_model.Budget(seconds=60)
            got = [cup_results(y, get=budget, stats=budget.stats) for y in (season - 1, season)]
            frames += [g.assign(league=code, result_source="espn") for g in got]
        except Exception as exc:  # noqa: BLE001
            print(f"{code} results unavailable ({type(exc).__name__}); its trades settle later")
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["league", "home", "away", "season"])
    return pd.concat(frames, ignore_index=True)


def espn_settlement(
    log_dir: Path | None,
    codes: list[str],
    results: pd.DataFrame | None,
    corner_results: pd.DataFrame | None,
    now: pd.Timestamp,
    fetch=None,
) -> pd.DataFrame | None:
    """ESPN's final scores and corner counts for the live trades open past kickoff that
    football-data can't settle yet (paper.awaiting_results; espn_results.fetch, bounded
    by its run budget). Any failure prints one line and returns None: those trades wait
    for football-data, the ledger write never depends on ESPN."""
    from soccer_stats import espn_results, paper

    if log_dir is None or not Path(log_dir).is_dir():
        return None
    try:
        todo = paper.awaiting_results(log_dir, codes, now, results, corner_results)
        todo = [t for t in todo if t["league"] in espn_results.DOMESTIC]
        if not todo:
            print("ESPN results: no open trade past kickoff waits for a result")
            return None
        known: dict[str, set[str]] = {}
        for df in (results, corner_results):
            if df is None or df.empty or "league" not in df:
                continue
            for lg, g in df.groupby("league"):
                known.setdefault(str(lg), set()).update(g["home"].dropna(), g["away"].dropna())
        rows, report = (fetch or espn_results.fetch)(todo, known, now)
        for line in espn_results.describe(report):
            print(line)
        return rows
    except Exception as exc:  # noqa: BLE001  ESPN never costs the ledger
        print(f"ESPN results unavailable ({type(exc).__name__}); football-data settles later")
        return None


def cmd_bet_alerts(args: argparse.Namespace) -> None:
    """Phone alerts for this run's new Blend Lean and DraftKings-corner (under 60%) trades;
    off without the secrets, and it never fails the publish."""
    from . import bet_alerts

    try:
        if args.test:
            res = bet_alerts.send_test()
        elif not args.log_dir:
            res = {"line": "Bet alerts: skipped (no --log-dir)"}
        else:
            res = bet_alerts.run(Path(args.log_dir), Path(args.state) if args.state else None)
    except Exception as e:  # noqa: BLE001 - alerts must never stop the publish
        print(f"Bet alerts: skipped ({type(e).__name__})")
        return
    print(res["line"])


def cmd_paper(args: argparse.Namespace) -> None:
    import json

    from soccer_stats import paper
    from soccer_stats.data import current_season
    from soccer_stats.publish import _clean

    site = Path(args.site)
    data = json.loads((site / "data.json").read_text())
    season = current_season()
    log_dir = Path(args.log_dir) if args.log_dir else None
    in_play = paper.leagues_in_play(data, args.league, log_dir)
    results = cup_and_league_results(in_play, season)
    apps = None
    if args.league == "E0":
        try:
            from soccer_stats.player_data import load_appearances

            apps, _ = load_appearances(args.league, [season], max_new=20)
        except Exception as exc:  # player trades settle on a later build
            print(f"Player data unavailable ({type(exc).__name__})")
    from soccer_stats.trades import paper_rule_line

    print(paper_rule_line())
    try:  # corner counts (HC/AC) from the cached football-data files, for corner settlement
        from soccer_stats import corners_live

        codes = [c for c in in_play if c in corners_live.LEAGUES]
        corner_res = corners_live.corner_results(codes, seasons=[season - 1, season])
    except Exception as exc:  # corner trades settle on a later build
        print(f"Corner results unavailable ({type(exc).__name__})")
        corner_res = None
    codes = in_play
    now = pd.Timestamp.now(tz="UTC")
    espn = espn_settlement(log_dir, codes, results, corner_res, now)
    n = paper.run(
        data,
        log_dir,
        results,
        league=args.league,
        now=now,
        apps=apps,
        corner_results=corner_res,
        espn_results=espn,
    )
    detail = log_dir / "backtest" / f"{args.league}_players_detail.json" if log_dir else None
    if detail and detail.exists():  # the Players view loads this on demand
        shutil.copy(detail, site / "players_backtest.json")
        data["players_backtest"] = "players_backtest.json"
    (site / "data.json").write_text(json.dumps(_clean(data), separators=(",", ":")))
    pm = next((p for p in data["portfolio"].get("portfolios", []) if p["id"] == "moneyline"), None)
    live = (pm or {}).get("live") or {}
    s = live.get("summary", {})
    print(
        live.get("error")
        or f"Paper trades: {n} ledger events written; {s.get('trades', 0)} trades, "
        f"{s.get('open', 0)} open"
        + (f". {live['note']}" if live.get("note") else "")
    )
    for st in (pm or {}).get("live", {}).get("strategies") or []:
        ss, rl = st.get("summary") or {}, st.get("rule") or {}
        sig = rl.get("sigma") if isinstance(rl.get("sigma"), dict) else None
        print(
            f"Match strategy {st['label']}: {ss.get('trades', 0)} trades, "
            f"{ss.get('open', 0)} open, {ss.get('settled', 0)} settled"
            + (
                " (sigma "
                + ", ".join(f"{lg} {'none' if v is None else f'{v:.4f}'}" for lg, v in sig.items())
                + ")"
                if sig
                else ""
            )
            + (f". {rl['note']}" if st["key"] == "lean" and rl.get("source") == "none" else "")
        )
    pc = next((p for p in data["portfolio"].get("portfolios", []) if p["id"] == "corners"), None)
    if pc:
        cs = pc["live"].get("summary", {})
        print(
            pc["live"].get("error")
            or f"Corner paper trades: {cs.get('trades', 0)} trades, {cs.get('open', 0)} open, "
            f"{cs.get('settled', 0)} settled (rule: {pc['live']['rule']['threshold']:.0%} on "
            "model (f) vs Pinnacle and DraftKings)"
        )
        for st in pc["live"].get("strategies") or []:
            ss = st.get("summary") or {}
            print(
                f"Corner strategy {st['label']}: {ss.get('trades', 0)} trades, "
                f"{ss.get('open', 0)} open, {ss.get('settled', 0)} settled"
            )


def _plan(league: str, seasons: list[int], looks: list[float]):
    from soccer_stats.odds_history import plan_snapshots
    from soccer_stats.xg import load_schedule

    kickoffs = pd.concat(
        [load_schedule(league, y, include_played=True)["kickoff"] for y in seasons]
    )
    now = pd.Timestamp.now(tz="UTC")
    return plan_snapshots(kickoffs[kickoffs < now], looks_hours=looks)


def cmd_backfill(args: argparse.Namespace) -> None:
    import json

    from soccer_stats import odds_history as oh
    from soccer_stats.data import season_kickoffs

    ten = args.books == "ten"
    if ten:  # the multi-league backfill: football-data's kickoffs, as dk-history estimates
        kicks = pd.concat([season_kickoffs(args.league, y) for y in _years(args.seasons)])
        now = pd.Timestamp.now(tz="UTC")
        plan = oh.plan_snapshots(kicks[kicks < now], looks_hours=args.looks)
    else:
        plan = _plan(args.league, _years(args.seasons), args.looks)
    print(
        f"{args.league}: {plan['kickoff'].nunique()} kickoffs played in {args.seasons}; "
        + ("h2h at ten books, 10 credits a snapshot" if ten else "DraftKings h2h and totals")
        + (
            f"; guard: {args.guard} snapshots without DraftKings stop a season"
            if args.guard
            else ""
        )
    )
    rep = oh.backfill(
        plan["at"],
        args.league,
        max_credits=args.max_credits,
        keep_credits=args.keep_credits,
        dry_run=args.dry_run,
        books=oh.TEN_BOOKS if ten else (oh.BOOKMAKER,),
        markets="h2h" if ten else "h2h,totals",
        cost_per_snapshot=oh.TEN_BOOKS_COST if ten else oh.COST_PER_SNAPSHOT,
        guard_first=args.guard,
        max_call_cost=oh.TEN_BOOKS_COST if ten else None,
    )
    for line in rep.lines():
        print(line)
    if args.dry_run:
        print("Dry run: no API calls made.")
    print("BACKFILL_ODDS_JSON", json.dumps({"league": args.league, **rep.to_json()}))


def _pinnacle_edge_threshold(preds: pd.DataFrame, league: str) -> dict:
    """lab.thresholds on the model's bets at Pinnacle's early price (football-data)."""
    from soccer_stats.data import download, season_code
    from soccer_stats.edge import books
    from soccer_stats.lab import thresholds as th

    if preds.empty:
        return th.edge_threshold(pd.DataFrame(columns=["edge", "won"]), "match bets")
    years = sorted({2000 + int(str(s)[:2]) for s in preds["season"].dropna().unique()})
    frames = []
    for y in years:
        raw = pd.read_csv(download(league, y), encoding="latin-1", on_bad_lines="skip")
        frames.append(books.book_prices(raw, season=season_code(y)))
    joined = books.add_fair_close(books.join(preds, pd.concat(frames, ignore_index=True)))
    bets = books.replay(joined, "pinnacle", "early", threshold=0.0)
    pool = pd.DataFrame(
        {
            "edge": bets["edge"],
            "p": bets["model_p"],
            "odds": bets["odds"],
            "won": bets["won"].astype(float),
            "group": bets["season"].astype(str) + "|" + bets["home"] + "|" + bets["away"],
            "season": bets["season"].astype(str),
            "time": pd.to_datetime(bets["date"]),
        }
    )
    return th.edge_threshold(pool, "match bets at Pinnacle's early price")


def _print_edge_threshold(name: str, et: dict | None) -> None:
    if not et:
        return
    me = et.get("min_edge")
    print(f"\n== Learned minimum edge: {name} ==")
    print(
        f"  min_edge: {'none' if me is None else f'{me:.0%}'} ({et.get('n_bets')} bets; "
        f"{et.get('seasons')})"
    )
    print(f"  {et.get('note')}")
    for r in et.get("by_bucket", []):
        hi = r["edge_hi"]
        print(
            f"  claimed {r['edge_lo']:.0%}-{'up' if hi is None else f'{hi:.0%}'}: n {r['n']}, "
            f"implied {r['implied']:.3f}, model {r['model']:.3f}, won {r['realized']:.3f} "
            f"({r['realized_lo']:.3f}-{r['realized_hi']:.3f}), return {r['roi']:+.3f} "
            f"({r['roi_lo']:+.3f} to {r['roi_hi']:+.3f})"
        )


def _print_tiers(tiers: dict | None) -> None:
    if not tiers:
        return
    print("\n== Blend Lean tiers on DraftKings' prices (walk-forward blend and sigma) ==")
    sd = tiers.get("sigma") or {}
    if sd:
        print(f"  sigma per fit: {sd['min']:.4f} to {sd['max']:.4f}")
    for key in ("lean", "strong"):
        t = tiers.get(key) or {}
        if not t.get("bets"):
            print(f"  {key}: 0 bets")
            continue
        ci = t.get("roi_ci95")
        print(
            f"  {key}: {t['bets']} bets, won {t['won']:.1%} vs break-even {t['breakeven']:.1%}, "
            f"return {t['roi']:+.1%}"
            + (f" (95% {ci[0]:+.1%} to {ci[1]:+.1%})" if ci else "")
            + (f", CLV {t['clv_dk']:+.1%}" if t.get("clv_dk") is not None else "")
            + (f", z_realized {t['z_realized']:+.2f}" if t.get("z_realized") is not None else "")
            + f", markets {t.get('by_market')}"
        )
    print(f"  {tiers.get('note')}")


def cmd_backtest_dk(args: argparse.Namespace) -> None:
    import json

    from soccer_stats import match_calibration as mc
    from soccer_stats import paper
    from soccer_stats import trades as tr
    from soccer_stats.odds_history import coverage, load_history
    from soccer_stats.publish import _clean

    seasons = _years(args.seasons)
    first = seasons[0] - args.burn_in - args.blend_seasons
    matches = load_matches([args.league], range(first, seasons[-1] + 1))
    matches, err = with_xg(matches)
    print(err or f"xG attached to {matches['home_xg'].notna().mean():.0%} of matches")
    known = set(matches["home"])
    history = load_history(args.league, known)
    played = matches[matches["season"].isin([f"{y % 100:02d}{(y + 1) % 100:02d}" for y in seasons])]
    cov = coverage(played, history)
    print(
        "DraftKings coverage: "
        + ", ".join(f"{c['season']}: {c['priced']}/{c['matches']}" for c in cov)
    )
    if history.empty:
        print("No historical snapshots cached: run backfill-odds first.")
        return

    weight = args.xg_weight if matches["home_xg"].notna().any() else 0.0
    factory = functools.partial(DixonColes, xg_weight=weight)
    cands = backtest.dk_candidates(
        matches,
        history,
        start=f"{seasons[0]}-07-01",
        looks_hours=tuple(args.looks),
        model_factory=factory,
    )
    ref = {"xg_weight": weight, "matches_fit": len(matches)}

    # The blend is fitted on Pinnacle's close (football-data) beside the same model's
    # walk-forward chances, starting blend_seasons before the first DraftKings season.
    preds = backtest.walk_forward(
        matches, start=f"{seasons[0] - args.blend_seasons}-07-01", model_factory=factory
    )
    pool = {g: mc.training_rows(preds, g) for g in mc.GROUPS}
    print("Blend training matches: " + ", ".join(f"{g} {len(d)}" for g, d in pool.items()))
    cands, fits = backtest.add_blend(cands, pool)
    strategies = backtest.dk_strategies(cands, args.threshold, args.max_odds, args.league, ref)
    trades = strategies["raw"]["trades_df"]
    capped = backtest.dk_trades(
        cands, threshold=args.threshold, max_odds=tr.CAP_ODDS, league=args.league, model_ref=ref
    )
    rep = tr.report(trades)
    sweep = strategies["raw"]["sweep"]
    out = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "seasons": args.seasons,
        "threshold": args.threshold,
        "max_odds": args.max_odds,
        "looks": [f"{h:g}h" for h in args.looks],
        "coverage": cov,
        "log_loss": backtest.dk_log_loss(cands),
        "summary": rep["summary"],
        "summary_capped": tr.summarize(capped),
        "breakdowns": rep["breakdowns"],
        "sweep": sweep,
        "totals_priced": float(cands["odds_over25"].notna().mean())
        if "odds_over25" in cands
        else 0.0,
        "strategies": {
            k: {key: val for key, val in v.items() if key != "trades_df"}
            for k, v in strategies.items()
        },
        # The learned minimum edge for the chance the live app trades on (the blend
        # once it is fitted), and for the model alone on Pinnacle's early prices over
        # the longer football-data history (lab.thresholds; docs/lab.md).
        "edge_threshold": strategies.get("blend", strategies["raw"])["edge_threshold"],
        "edge_threshold_strategy": "blend" if "blend" in strategies else "raw",
        "edge_threshold_pinnacle": _pinnacle_edge_threshold(preds, args.league),
        # Blend Lean tiers (owner, 10 Oct): research, not a gate.
        "tiers": backtest.dk_tiers(cands, args.league),
        "blend": {
            "pool": "Pinnacle closing odds (football-data) with the model's walk-forward chances",
            "fits": fits,
            "live": {g: mc.live_fit(d, g) for g, d in pool.items()},
        },
        "trades": trades.sort_values("kickoff", ascending=False).to_dict("records")
        if not trades.empty
        else [],
    }
    _print_report(out)
    _print_strategies(out)
    for k, v in strategies.items():
        _print_edge_threshold(f"DraftKings, {k}", v.get("edge_threshold"))
    _print_edge_threshold("Pinnacle early (football-data)", out["edge_threshold_pinnacle"])
    _print_tiers(out["tiers"])
    blend_trades = strategies["blend"]["trades_df"]
    if args.out and not blend_trades.empty:
        bpath = Path(args.out).with_name(Path(args.out).stem + "_blend.csv")
        bpath.parent.mkdir(parents=True, exist_ok=True)
        blend_trades.to_csv(bpath, index=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        trades.to_csv(args.out, index=False)
        print(f"\nTrades written to {args.out}")
    if args.json:
        path = Path(args.json)
    elif args.log_dir:
        path = paper.backtest_path(Path(args.log_dir), args.league)
    else:
        path = None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"App data written to {path}")


def league_blend_rows(league: str, matches: pd.DataFrame, pins: pd.DataFrame, start, factory):
    """The h2h blend's training rows for one league: the model's walk-forward chances from
    `start` (weekly refits on earlier matches only, backtest.walk_forward) beside
    Pinnacle's own close (`pins`, data.pinnacle_closes: no average/Bet365 fallback), plus
    the per-season coverage (matches predicted, matches with a Pinnacle close)."""
    from soccer_stats import match_calibration as mc

    preds = backtest.walk_forward(matches, start=start, model_factory=factory)
    if preds.empty:
        return mc.training_rows(preds, "h2h"), []
    keys = ["season", "home", "away"]
    preds = preds.drop(columns=["close_home", "close_draw", "close_away"], errors="ignore")
    preds = preds.merge(pins.drop(columns="date").drop_duplicates(keys), on=keys, how="left")
    rows = mc.training_rows(preds, "h2h")
    priced = preds[["close_home", "close_draw", "close_away"]].notna().all(axis=1)
    cov = [
        {"season": str(s), "predicted": int(len(g)), "pinnacle": int(priced[g.index].sum())}
        for s, g in preds.groupby("season")
    ]
    return rows, cov


def cmd_fit_match_blends(args: argparse.Namespace) -> None:
    """Fit every league's h2h blend (model + Pinnacle's margin-free close) and its sigma,
    for the Blend Lean strategy (publish.add_lean). Football-data and Understat only: no
    Odds API key, no credits."""
    import json

    from soccer_stats import leagues as lgs
    from soccer_stats import match_calibration as mc
    from soccer_stats.data import pinnacle_closes
    from soccer_stats.publish import XG_WEIGHT, _clean

    codes = args.leagues or lgs.live_codes()
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    fit_date = pd.Timestamp(args.fit_date) if args.fit_date else now.normalize()
    last = current_season()
    years = range(args.from_season - args.burn_in, last + 1)
    out = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "pool": "Pinnacle's own 1X2 close (football-data, margin removed) beside the model's "
        "walk-forward chances (weekly refits on earlier matches only)",
        "from_season": args.from_season,
        "leagues": {},
    }
    for code in codes:
        if lgs.LEAGUES[code].cup:  # the cross-league model beside the bought closes
            from soccer_stats import cup_model

            try:
                entry = cup_model.blend_entry(args.cup_closes, fit_date)
            except Exception as exc:  # noqa: BLE001
                entry = {"coef": None, "sigma": None, "error": f"{type(exc).__name__}: {exc}"}
            out["leagues"][code] = entry
            wf = entry.get("walk_forward") or {}
            print(
                f"{lgs.name(code)}: "
                + (
                    entry["error"]
                    if entry.get("error")
                    else f"coef {entry['coef']}, sigma {entry['sigma']}, sigma DNB "
                    f"{entry.get('sigma_dnb')}, {entry['matches']} "
                    f"matches {entry['fit_from']} to {entry['fit_to']} (fit date "
                    f"{entry['fit_date']}; {entry.get('fit_rows')} fit rows, minimum "
                    f"{entry.get('min_rows')})"
                )
            )
            for line in cup_model.blend_report(entry):
                print(line)
            if wf:
                print(
                    f"  Blend walk-forward log loss on {wf['matches']} matches ({wf['refits']} "
                    f"refits): model {wf['model']:.4f}, blend {wf['blend']:.4f}, Pinnacle "
                    f"{wf['pinnacle']:.4f}"
                )
            continue
        try:
            matches = load_matches([code], years)
            matches, err = with_xg(matches)
            if err and lgs.LEAGUES[code].understat:
                print(f"{lgs.name(code)}: {err}")
            weight = XG_WEIGHT if matches["home_xg"].notna().any() else 0.0
            factory = functools.partial(dashboard.match_model, code, xg_weight=weight)
            pins = pinnacle_closes(code, years)
            rows, cov = league_blend_rows(code, matches, pins, f"{args.from_season}-07-01", factory)
            entry = {**mc.league_fit(rows, fit_date), "xg_weight": weight, "coverage": cov}
        except Exception as exc:  # one league failing never costs the others
            entry = {"coef": None, "sigma": None, "error": f"{type(exc).__name__}: {exc}"}
        out["leagues"][code] = entry
        wf = entry.get("walk_forward") or {}
        print(
            f"{lgs.name(code)}: "
            + (
                entry["error"]
                if entry.get("error")
                else f"coef {entry['coef']}, sigma {entry['sigma']}, sigma DNB "
                f"{entry.get('sigma_dnb')}, {entry['matches']} matches "
                f"{entry['fit_from']} to {entry['fit_to']} (fit date {entry['fit_date']}, "
                f"xG weight {entry['xg_weight']})"
            )
        )
        if entry.get("coverage"):
            print(
                "  Pinnacle close coverage: "
                + ", ".join(f"{c['season']} {c['pinnacle']}/{c['predicted']}" for c in cov)
            )
        if wf:
            print(
                f"  Walk-forward log loss on {wf['matches']} matches ({wf['refits']} refits): "
                f"model {wf['model']:.4f}, blend {wf['blend']:.4f}, Pinnacle {wf['pinnacle']:.4f}"
            )
    print("MATCH_BLENDS_JSON " + json.dumps(_clean(out), separators=(",", ":")))
    if args.json:
        path = Path(args.json)
    elif args.log_dir:
        path = Path(args.log_dir) / "backtest" / "match_blends.json"
    else:
        path = None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"Match blends written to {path}")


def _fmt_range(r) -> str:
    return f"{r[0]:+.1%} to {r[1]:+.1%}" if r else "n/a"


def _fmt_num_range(r) -> str:
    return f"{r[0]:.3f} to {r[1]:.3f}" if r and None not in r else "n/a"


def _print_lean_block(label: str, m: dict) -> None:
    if not m.get("bets"):
        print(f"  {label}: 0 bets")
        return
    clv = "n/a" if m.get("clv") is None else f"{m['clv']:+.1%}"
    print(
        f"  {label}: {m['bets']} bets, won {m['win_rate']:.1%} vs break-even "
        f"{m['breakeven']:.1%}, ROI {m['roi']:+.1%} ({_fmt_range(m.get('roi_ci95'))}), "
        f"CLV {clv} ({_fmt_range(m.get('clv_ci95'))}, {m['clv_bets']} with a close), "
        f"avg odds {m['avg_odds']:.2f}"
    )


def _print_cup_coverage(rep: dict) -> None:
    for c in rep.get("coverage") or []:
        print(
            f"  {c['label']}: {c['matches']} finished matches, {c['model']} with a model chance "
            f"(not low-data), {c['draftkings']} with DraftKings' close, {c['pinnacle']} with "
            f"Pinnacle's, {c['candidates']} candidates"
        )


def _print_lean(name: str, rep: dict) -> None:
    where = "at DraftKings' close" if rep.get("kind") == "close" else "on Pinnacle early"
    print(f"\n=== Blend Lean {where}: {name} ===")
    if rep.get("kind") == "close":
        print("  No early cup prices: priced at DraftKings' close; CLV vs Pinnacle's close")
    if rep.get("error"):
        print(f"  {rep['error']}")
        return
    if rep.get("kind") == "close":
        _print_cup_coverage(rep)
    elif rep.get("coverage"):
        print(
            "  Pinnacle early/close coverage: "
            + ", ".join(
                f"{c['label']} {c['early_share']:.0%}/{c['close_share']:.0%}"
                + ("" if c["included"] else " (left out)")
                for c in rep["coverage"]
            )
        )
    if "fits" in rep:
        sig = rep.get("sigma") or {}
        print(
            f"  {rep['fits']} fits from {rep.get('first_fit')}, sigma "
            + (f"{sig['min']:.4f}-{sig['max']:.4f}" if sig else "n/a")
            + f", {rep.get('candidates', 0)} matches scored"
        )
    if rep.get("kind") == "close":
        print(
            f"  {rep.get('training_matches')} blend rows in all (minimum {rep.get('min_rows')}); "
            f"{rep.get('scored', 0)} of {rep.get('candidates', 0)} candidates after a fit"
        )
    for tier in ("lean", "strong"):
        m = rep.get(tier) or {}
        _print_lean_block(tier.capitalize(), m)
        for d, dm in (m.get("by_driver") or {}).items():
            _print_lean_block(f"  {tier} / {d}", dm)
    for s in rep.get("by_season") or []:
        _print_lean_block(f"{s['label']}", s)


def _cup_close_reports(codes, closes_path, which: tuple[str, ...]) -> dict[str, dict]:
    """The Champions League replayed at DraftKings' bought close (cup_backtest.py) for each
    rule in `which` ("lean", "edge12"): {code: {rule: (report, bets)}}. Only UCL has bought
    closes; another cup, a missing closes file or incomplete European results give
    {error} reports. Nothing here buys prices."""
    from soccer_stats import cup_backtest as cb
    from soccer_stats import cup_model
    from soccer_stats import edge12_backtest as e12b
    from soccer_stats import leagues as lgs
    from soccer_stats import lean_backtest as lb

    empty = {"lean": lambda c: lb.bets(pd.DataFrame(), c), "edge12": e12b.empty_bets}
    out: dict[str, dict] = {}
    cups_ = [c for c in codes if lgs.LEAGUES[c].cup]
    if not cups_:
        return out

    def fail(code, error):
        return {r: (cb.error_report(error), empty[r](code)) for r in which}

    loaded = cb.load(closes_path)
    hist = None
    for code in cups_:
        if code != cup_model.CUP:
            out[code] = fail(code, "No bought closes for this cup")
            continue
        if loaded is None:
            out[code] = fail(code, cb.NO_FILE)
            continue
        try:
            hist = hist or cup_model.history()
        except Exception as exc:  # noqa: BLE001  the cup failing never costs the leagues
            out[code] = fail(code, f"{type(exc).__name__}: {exc}")
            continue
        if hist.get("error"):
            out[code] = fail(code, hist["error"])
            continue
        pin, dk = loaded
        reports = {}
        for r in which:
            try:
                rep, b = (cb.lean_report if r == "lean" else e12b.cup_report)(
                    hist["preds"], pin, dk
                )
            except Exception as exc:  # noqa: BLE001
                rep, b = cb.error_report(f"{type(exc).__name__}: {exc}"), empty[r](code)
            reports[r] = (rep, b)
        out[code] = reports
    return out


def _early_preds(code: str, from_season: int, burn_in: int):
    """One domestic league's walk-forward model chances from `from_season` (xG weight 0.7
    where Understat has xG, else goals only; the league's live ratings ridge,
    leagues.match_ridge) and Pinnacle's own prices for those seasons."""
    from soccer_stats import leagues as lgs
    from soccer_stats.data import pinnacle_prices
    from soccer_stats.publish import XG_WEIGHT

    last = current_season()
    matches = load_matches([code], range(from_season - burn_in, last + 1))
    matches, err = with_xg(matches)
    if err and lgs.LEAGUES[code].understat:
        print(f"{lgs.name(code)}: {err}")
    weight = XG_WEIGHT if matches["home_xg"].notna().any() else 0.0
    factory = functools.partial(dashboard.match_model, code, xg_weight=weight)
    preds = backtest.walk_forward(matches, start=f"{from_season}-07-01", model_factory=factory)
    return preds, pinnacle_prices(code, range(from_season, last + 1)), weight


def _read_dk(path) -> dict | None:
    import json

    if not path or not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text())
    except ValueError:
        return None


def _write_backtest(out: dict, args, name: str, label: str) -> None:
    import json

    from soccer_stats.publish import _clean

    if args.json:
        path = Path(args.json)
    elif args.log_dir:
        path = Path(args.log_dir) / "backtest" / name
    else:
        path = None
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"{label} written to {path}")


def cmd_backtest_dk_prices(args: argparse.Namespace) -> None:
    """Blend Lean and Model 12% at DraftKings' own historical prices (dk_price_backtest.py),
    for every league whose ten-book bodies are cached (or --leagues). No key, no credits.
    Writes backtest/lean_backtest_dk.json and backtest/edge12_backtest_dk.json, in the
    Pinnacle files' shape, for the app."""
    from soccer_stats import dk_price_backtest as dpb
    from soccer_stats import edge12_backtest as e12b
    from soccer_stats import leagues as lgs
    from soccer_stats import lean_backtest as lb

    codes = args.leagues or dpb.bought_leagues()
    print("Leagues with bought DraftKings history: " + (", ".join(codes) or "none"))
    lean, edge12 = {}, {}
    for code in codes:
        try:
            preds, pins, weight = _early_preds(code, args.from_season, args.burn_in)
            known = set(preds["home"]) | set(preds["away"]) if len(preds) else set()
            hist = dpb.load_books(code, known)
            lr, lbets, er, ebets = dpb.league_reports(code, preds, pins, hist)
            lr["xg_weight"] = er["xg_weight"] = weight
            missing = dpb.unmatched_names(code, known)
            lr["unmatched_names"] = er["unmatched_names"] = missing
            if missing:
                print(f"{lgs.name(code)}: feed names not matched to football-data's: {missing}")
            print(f"\n=== {lgs.name(code)}: {len(hist)} event-snapshots ===")
            for line in dpb.headline(code, lr, er):
                print(line)
        except Exception as exc:  # one league failing never costs the others
            err = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{lgs.name(code)}: {err['error']}")
            lr, lbets, er, ebets = err, lb.bets(pd.DataFrame(), code), err, e12b.empty_bets(code)
        lean[code], edge12[code] = (lr, lbets), (er, ebets)
    lf, ef = dpb.build_files(
        lean, edge12, from_season=args.from_season, names={c: lgs.name(c) for c in codes}
    )
    print("\n=== Pooled (" + ", ".join(codes) + ") ===")
    for name, v in (
        ("Blend Lean, live rule (odds range)", lf["verdict"]["live_rule"]),
        ("Blend Lean, all odds", lf["verdict"]["all_odds"]),
        ("Model 12%", ef["verdict"]),
    ):
        ci = v["clv_ci95"] or [None, None]
        clv = "n/a" if v["clv"] is None else f"{v['clv']:+.2%}"
        rng = "n/a" if ci[0] is None else f"{ci[0]:+.2%} to {ci[1]:+.2%}"
        print(f"  {name}: {v['bets']} bets, CLV vs Pinnacle {clv} ({rng}); passes {v['passes']}")
    brief = {
        "leagues": codes,
        "lean_verdict": lf["verdict"],
        "edge12_verdict": ef["verdict"],
        "lean": {c: _calibration_free(r) for c, r in lf["leagues"].items()},
        "edge12": {c: _calibration_free(r) for c, r in ef["leagues"].items()},
    }
    print("DK_PRICE_BACKTEST_JSON " + json_dumps(brief))
    _write_backtest(lf, args, dpb.LEAN_FILE, "Lean backtest at DraftKings' prices")
    if args.json:  # --json names the Lean file; Model 12% goes beside it
        args = argparse.Namespace(
            **{**vars(args), "json": str(Path(args.json).with_name(dpb.EDGE12_FILE))}
        )
    _write_backtest(ef, args, dpb.EDGE12_FILE, "Model 12% backtest at DraftKings' prices")


def _calibration_free(rep: dict) -> dict:
    """A league entry for the log line: its headline blocks, no calibration, bands or curves."""
    keep = ("seasons_included", "candidates", "lean", "strong", "edge12", "clv_dk", "error")
    out = {k: rep.get(k) for k in keep if k in rep}
    for k in ("lean", "strong", "edge12"):
        if isinstance(out.get(k), dict):
            out[k] = {x: out[k].get(x) for x in ("bets", "roi", "roi_ci95", "clv", "clv_ci95")}
    same = rep.get("pinnacle_same_matches") or {}
    out["pinnacle_same_matches"] = {
        k: {x: (same.get(k) or {}).get(x) for x in ("bets", "roi", "clv", "clv_ci95")}
        for k in ("lean", "edge12")
        if k in same
    }
    return out


def cmd_backtest_lean(args: argparse.Namespace) -> None:
    """Blend Lean replayed walk-forward on Pinnacle's early prices, per league
    (lean_backtest.py), plus the Champions League at DraftKings' bought close
    (cup_backtest.py). Football-data, Understat, ESPN and data-log's closes only: no Odds
    API key, no credits."""
    from soccer_stats import leagues as lgs
    from soccer_stats import lean_backtest as lb

    codes = args.leagues or lgs.live_codes()
    cup = _cup_close_reports(codes, getattr(args, "cup_closes", None), ("lean",))
    reports: dict[str, dict] = {}
    all_bets: list[pd.DataFrame] = []
    for code in codes:
        if code in cup:
            rep, b = cup[code]["lean"]
        else:
            try:
                preds, pins, weight = _early_preds(code, args.from_season, args.burn_in)
                rep, b = lb.league_report(code, preds, pins)
                rep["xg_weight"] = weight
            except Exception as exc:  # one league failing never costs the others
                rep, b = {"error": f"{type(exc).__name__}: {exc}"}, lb.bets(pd.DataFrame(), code)
        reports[code] = rep
        all_bets.append(b)
        _print_lean(lgs.name(code), rep)
    out = lb.build(
        reports,
        all_bets,
        from_season=args.from_season,
        dk=_read_dk(args.dk_file),
        names={c: lgs.name(c) for c in codes},
    )
    _print_lean("early-price leagues pooled", out["all"])
    for code, m in out["all"]["by_league"].items():
        _print_lean_block(code, m)
    for code, r in out["leagues"].items():
        _print_calibration(code, r.get("calibration"))
    _print_calibration("early-price leagues pooled", out["all"].get("calibration"))
    _print_bands("early-price leagues pooled", out["all"])
    print("LEAN_BANDS_JSON " + json_dumps(_bands_brief(out)))
    _print_sizing(out)
    print("LEAN_SIZING_JSON " + json_dumps(_sizing_brief(out)))
    print(
        "LEAN_CALIBRATION_JSON "
        + json_dumps(
            {
                "leagues": {
                    c: _calibration_brief(r.get("calibration")) for c, r in out["leagues"].items()
                },
                "all": _calibration_brief(out["all"].get("calibration")),
            }
        )
    )
    rep = out["draftkings_replay"]
    if rep:
        print(f"\n=== {rep['label']} ===")
        for tier in ("lean", "strong"):
            m = rep.get(tier) or {}
            roi = "n/a" if m.get("roi") is None else f"{m['roi']:+.1%}"
            print(f"  {tier.capitalize()}: {m.get('bets', 0)} bets, ROI {roi}")
    print(f"\n{out['bets_total']} bets in all ({len(out['bets'])} rows kept)")
    _write_backtest(out, args, "lean_backtest.json", "Lean backtest")


def _print_edge12_block(label: str, m: dict) -> None:
    if not m.get("bets"):
        print(f"  {label}: 0 bets")
        return
    clv = "n/a" if m.get("clv") is None else f"{m['clv']:+.1%}"
    print(
        f"  {label}: {m['bets']} bets, won {m['win_rate']:.1%} vs break-even "
        f"{m['breakeven']:.1%} (model {m['model_p']:.1%}), ROI {m['roi']:+.1%} "
        f"({_fmt_range(m.get('roi_ci95'))}), CLV {clv} ({_fmt_range(m.get('clv_ci95'))}, "
        f"{m['clv_bets']} with a close), avg odds {m['avg_odds']:.2f}"
    )


def _print_edge12(name: str, rep: dict) -> None:
    where = "at DraftKings' close" if rep.get("kind") == "close" else "on Pinnacle early"
    print(f"\n=== Model 12% {where}: {name} ===")
    if rep.get("kind") == "close":
        print("  No early cup prices: priced at DraftKings' close; CLV vs Pinnacle's close")
    if rep.get("error"):
        print(f"  {rep['error']}")
        return
    if rep.get("kind") == "close":
        _print_cup_coverage(rep)
    elif rep.get("coverage"):
        print(
            "  Pinnacle early/close coverage: "
            + ", ".join(
                f"{c['label']} {c['early_share']:.0%}/{c['close_share']:.0%}"
                + ("" if c["included"] else " (left out)")
                for c in rep["coverage"]
            )
        )
    if "candidates" in rep:
        print(f"  {rep['candidates']} matches scored")
    _print_edge12_block("Model 12%", rep.get("edge12") or {})
    for s in rep.get("by_season") or []:
        _print_edge12_block(s["label"], s)


SIZING_KEYS = (
    "bankroll_now",
    "profit",
    "roi_on_staked",
    "max_drawdown",
    "max_drawdown_pct",
    "growth_per_bet",
    "bets",
    "bets_staked",
    "bets_zero_stake",
    "median_stake",
)


def _sizing_brief(out: dict) -> dict:
    """Flat $10 vs quarter Kelly (and Kelly on the raw model, Model 12%) per league and
    pooled, headline numbers only (no curves), for the SIZING_JSON log line."""

    def brief(sizing):
        if not isinstance(sizing, dict) or sizing.get("error"):
            return sizing
        return {
            k: {f: v.get(f) for f in SIZING_KEYS} for k, v in sizing.items() if isinstance(v, dict)
        }

    return {
        "all": brief(out["all"].get("sizing")),
        "leagues": {c: brief(r.get("sizing")) for c, r in out["leagues"].items() if "sizing" in r},
    }


def _print_sizing(out: dict) -> None:
    """One line per sizing block, pooled and per league: bankroll, profit, max drawdown,
    growth per bet."""

    def line(label, sizing):
        if not isinstance(sizing, dict) or sizing.get("error"):
            print(f"    {label}: {sizing.get('error') if isinstance(sizing, dict) else 'none'}")
            return
        parts = []
        for k, v in sizing.items():
            if not isinstance(v, dict):
                continue
            g = v.get("growth_per_bet")
            parts.append(
                f"{k} ${v['bankroll_now']:,.0f} (profit {v['profit']:+,.0f}, max drawdown "
                f"{v['max_drawdown_pct']:.0%}, growth/bet {'n/a' if g is None else f'{g:+.5f}'}, "
                f"{v['bets_staked']} staked)"
            )
        print(f"    {label}: " + "; ".join(parts))

    print("  Sizing ($1,000 start; flat $10 vs quarter Kelly, cap 5%):")
    line("pooled", out["all"].get("sizing"))
    for c, r in out["leagues"].items():
        if "sizing" in r:
            line(c, r["sizing"])


def _print_bands(label: str, block: dict) -> None:
    """The pooled odds, claimed-edge and CLV bands (bands.py), one line per band."""

    def rng(r):
        return _fmt_range(r) if r and None not in r else "n/a"

    def edge(x):
        return "?" if x is None else f"{x:.1%}"

    print(f"  Bands, {label}:")
    for b in block.get("by_odds_band") or []:
        lo, hi = b["lo"], b["hi"]
        if lo is None:
            name = f"<= {hi:.2f}"
        elif hi is None:
            name = f"> {lo:.2f}"
        else:
            name = f"{lo:.2f}-{hi:.2f}"
        if not b["bets"]:
            print(f"    odds {name}: 0 bets")
            continue
        clv = "n/a" if b.get("clv") is None else f"{b['clv']:+.1%}"
        print(
            f"    odds {name}: {b['bets']} bets ({b['share']:.0%}), won {b['win_rate']:.1%} vs "
            f"{b['breakeven']:.1%}, ROI {b['roi']:+.1%} ({rng(b.get('roi_ci95'))}), CLV {clv} "
            f"({rng(b.get('clv_ci95'))})"
        )
    for b in block.get("by_edge_band") or []:
        if not b["bets"]:
            continue
        clv = "n/a" if b.get("clv") is None else f"{b['clv']:+.1%}"
        z = f", z {b['z']:.2f}" if b.get("z") is not None else ""
        print(
            f"    claimed {edge(b['lo'])}-{edge(b['hi'])}: {b['bets']} bets, claimed "
            f"{b['claimed']:+.1%}{z}, CLV {clv} ({rng(b.get('clv_ci95'))}), ROI "
            f"{b['roi']:+.1%} ({rng(b.get('roi_ci95'))})"
        )
    for b in block.get("by_clv_band") or []:
        if not b["bets"]:
            continue
        print(
            f"    CLV {edge(b['lo'])}-{edge(b['hi'])}: {b['bets']} bets, CLV {b['clv']:+.1%}, "
            f"ROI {b['roi']:+.1%} ({rng(b.get('roi_ci95'))})"
        )


def _bands_brief(out: dict) -> dict:
    """The pooled band blocks (and the Champions League's) for the BANDS_JSON log line;
    every league's are in the saved file."""
    keys = ("by_odds_band", "by_edge_band", "by_clv_band")
    ucl = out["leagues"].get("UCL") or {}
    return {
        "bands": {k: v for k, v in (out.get("bands") or {}).items() if k != "note"},
        "all": {k: out["all"].get(k) for k in keys},
        **({"UCL": {k: ucl.get(k) for k in keys}} if "by_odds_band" in ucl else {}),
    }


def _print_calibration(label: str, calib: dict | None) -> None:
    """One line per calibration series (n, slope with its range, Brier, log loss), then
    the strategy's own bets per bin: predicted vs implied vs won."""
    if not calib:
        return
    print(f"  Calibration, {label}:")
    for name, r in (calib.get("all_outcomes") or {}).items():
        if not r.get("n"):
            print(f"    {name}: no rows")
            continue
        print(
            f"    {name}: {r['n']} outcome rows, slope {r['slope']} "
            f"({_fmt_num_range(r.get('slope_ci95'))}), intercept {r['intercept']}, "
            f"Brier {r['brier']}, log loss {r['log_loss']}"
        )
    b = calib.get("bets") or {}
    if not b.get("n"):
        print("    bets: none")
        return
    print(
        f"    bets ({b['predicted_from']}): {b['n']}, predicted {b['predicted']:.1%}, implied "
        f"{b['implied']:.1%}, won {b['realized']:.1%}, slope {b['slope']} "
        f"({_fmt_num_range(b.get('slope_ci95'))})"
    )
    for x in b.get("bins") or []:
        print(
            f"      {x['lo']:.0%}-{x['hi']:.0%}: {x['n']} bets, predicted {x['predicted']:.1%}, "
            f"implied {x['implied']:.1%}, won {x['realized']:.1%} "
            f"({x['realized_lo']:.1%} to {x['realized_hi']:.1%})"
        )


def _calibration_brief(calib: dict | None) -> dict:
    """Slopes and ranges per series for the JSON line."""
    out = {}
    for name, r in ((calib or {}).get("all_outcomes") or {}).items():
        out[name] = {k: r.get(k) for k in ("n", "slope", "slope_ci95", "brier", "log_loss")}
    b = (calib or {}).get("bets") or {}
    out["bets"] = {k: b.get(k) for k in ("n", "predicted", "implied", "realized", "slope")}
    return out


def _dnb_line(label: str, m: dict) -> None:
    if not m.get("bets"):
        print(f"  {label}: 0 bets")
        return
    clv = "n/a" if m.get("clv") is None else f"{m['clv']:+.1%}"
    hit = "n/a" if m.get("hit_rate") is None else f"{m['hit_rate']:.1%}"
    print(
        f"  {label}: {m['bets']} bets ({m['won']} won, {m['drawn']} refunded, {m['lost']} lost), "
        f"hit {hit} vs break-even {m['breakeven']:.1%} (chance {m['p']:.1%}), "
        f"ROI {m['roi']:+.1%} ({_fmt_range(m.get('roi_ci95'))}), CLV {clv} "
        f"({_fmt_range(m.get('clv_ci95'))}; 97.5% {_fmt_range(m.get('clv_ci975'))}), "
        f"avg odds {m['avg_odds']:.2f}, sd/bet {m['profit_sd']:.2f}, "
        f"bets for a 5% edge {m['bets_for_5pct']}"
    )


def _dnb_brief(out: dict) -> dict:
    """Headline numbers for the DNB_BACKTEST_JSON log line (no seasons or bins)."""
    keep = (
        "bets",
        "won",
        "drawn",
        "lost",
        "hit_rate",
        "breakeven",
        "p",
        "roi",
        "roi_ci95",
        "clv",
        "clv_ci95",
        "clv_ci975",
        "clv_staked",
        "avg_odds",
        "profit_sd",
        "bets_for_5pct",
    )

    def brief(m):
        return {k: m.get(k) for k in keep if k in m}

    cal_keys = ("n", "predicted", "implied", "realized", "slope", "slope_ci95", "brier")
    return {
        "verdict": out["verdict"],
        "all": {r: brief(m) for r, m in out["all"]["rules"].items()},
        "bands": {
            r: [
                {k: b.get(k) for k in ("lo", "hi", "bets", "hit_rate", "roi", "clv")}
                for b in m["by_odds_band"]
            ]
            for r, m in out["all"]["rules"].items()
        },
        "by_league": {
            c: {r: brief(m) for r, m in rules.items()}
            for c, rules in out["all"]["by_league"].items()
        },
        "ah0": {
            "all": {r: brief(m) for r, m in out["all"]["ah0"].items()},
            "leagues": {
                c: {k: v for k, v in (r.get("ah0") or {}).items() if k != "rules"}
                for c, r in out["leagues"].items()
            },
        },
        "calibration": {
            c: {
                k: {f: v.get(f) for f in cal_keys}
                for k, v in ((r.get("calibration") or {}).get("all_outcomes") or {}).items()
            }
            for c, r in out["leagues"].items()
        },
        "calibration_bets": {
            r: {f: v.get(f) for f in cal_keys} for r, v in out["all"]["calibration_bets"].items()
        },
    }


def cmd_backtest_dnb(args: argparse.Namespace) -> None:
    """Draw no bet replayed per league on Pinnacle's early prices beside the 1X2 rules on
    the same matches (dnb_backtest.py; pre-registered in docs/lab.md, "Draw no bet").
    Football-data and Understat only: no Odds API key, no credits."""
    from soccer_stats import dnb_backtest as dnb
    from soccer_stats import leagues as lgs
    from soccer_stats.data import download, season_code

    codes = args.leagues or list(dnb.LEAGUES)
    reports: dict[str, dict] = {}
    league_bets: dict[str, pd.DataFrame] = {}
    ah_bets: dict[str, pd.DataFrame] = {}
    for code in codes:
        try:
            preds, pins, weight = _early_preds(code, args.from_season, args.burn_in)
            frames = []
            for y in range(args.from_season, current_season() + 1):
                raw = pd.read_csv(download(code, y), encoding="latin-1", on_bad_lines="skip")
                frames.append(dnb.ah_prices(raw).assign(season=season_code(y)))
            rep, b, ab = dnb.league_report(code, preds, pins, pd.concat(frames, ignore_index=True))
            rep["xg_weight"] = weight
        except Exception as exc:  # one league failing never costs the others
            rep = {"error": f"{type(exc).__name__}: {exc}"}
            b = ab = dnb.dnb_bets(pd.DataFrame(), code)
        reports[code] = rep
        league_bets[code] = b
        ah_bets[code] = ab
        print(f"\n=== Draw no bet on Pinnacle early: {lgs.name(code)} ===")
        if rep.get("error"):
            print(f"  {rep['error']}")
            continue
        print(
            f"  {rep['candidates']} matches scored ({rep['with_blend']} with a blend fit), "
            f"draws {rep['draw_share']:.1%}, seasons {', '.join(rep['seasons_included'])}"
        )
        for r in dnb.RULES:
            _dnb_line(dnb.RULE_LABELS[r], rep["rules"][r])
        ah = rep.get("ah0") or {}
        if ah.get("matches"):
            print(
                f"  AH 0 check: {ah['matches']} matches ({ah['share']:.0%}), margin synthetic "
                f"{ah['margin_synthetic']:.2%} vs AH 0 {ah['margin_ah0']:.2%}, fair gap "
                f"{ah['fair_gap_mean']:.3f} (90th pct {ah['fair_gap_p90']:.3f})"
            )
            for r, m in (ah.get("rules") or {}).items():
                _dnb_line(f"at the AH 0 price, {r}", m)
    out = dnb.build(
        reports,
        league_bets,
        ah_bets,
        from_season=args.from_season,
        names={c: lgs.name(c) for c in codes},
    )
    print("\n=== Draw no bet, eight leagues pooled ===")
    for r in dnb.RULES:
        m = out["all"]["rules"][r]
        _dnb_line(dnb.RULE_LABELS[r], m)
        for s in m.get("by_season") or []:
            _dnb_line(f"    {s['label']}", s)
    for r, m in out["all"]["ah0"].items():
        _dnb_line(f"at the AH 0 price, {r}", m)

    def pct(x):
        return "n/a" if x is None else f"{x:+.2%}"

    for r, v in out["verdict"].items():
        print(
            f"VERDICT {r}: {'PASSES' if v['passes'] else 'does not pass'} "
            f"(CLV {pct(v['clv'])}, 97.5% {_fmt_range(v['clv_ci975'])}; "
            f"1X2 baseline {v['baseline']} CLV {pct(v['baseline_clv'])})"
        )
    print("DNB_BACKTEST_JSON " + json_dumps(_dnb_brief(out)))
    _write_backtest(out, args, "dnb_backtest.json", "DNB backtest")


def cmd_dk_history(args: argparse.Namespace) -> None:
    """DraftKings' historical pre-match odds (lead brief 2, item 3): with --cap above 0, the
    coverage probe (one snapshot per league and season, newest first, a league stopping at
    its first season without DraftKings; ODDS_API_KEY, the 3,000 reserve kept); then the
    backfill estimate per league and season (football-data kickoffs, no key) for the seasons
    the probe found DraftKings in, or every season without a probe."""
    import json
    import os

    from soccer_stats import dk_history as dh
    from soccer_stats.data import season_kickoffs

    leagues = args.leagues or list(dh.LEAGUES)
    covered = {c: list(dh.SEASONS) for c in leagues}
    out: dict = {}
    if args.cap > 0:
        res = dh.probe(args.cap, leagues, api_key=os.environ.get("ODDS_API_KEY", ""))
        out["probe"] = res
        print(
            f"== DraftKings coverage probe: {res['spent']} credits of {args.cap}, "
            f"credits left {res['credits_left']} =="
        )
        for code, rows in res["leagues"].items():
            for r in rows:
                if r.get("error"):
                    print(f"  {code} {r['season']}: {r['error']}")
                    continue
                top = ", ".join(f"{k} {v}" for k, v in list(r["books"].items())[:10])
                print(
                    f"  {code} {r['season']} ({r['at'][:10]}): {r['events']} events, DraftKings "
                    f"{r['draftkings']}" + (" (cached)" if r["cached"] else "") + f"; {top}"
                )
        if res.get("stopped"):
            print(f"  Stopped: {res['stopped']}")
        covered = res["covered"]
        print("DK_HISTORY_PROBE_JSON " + json_dumps({k: v for k, v in res.items() if k != "log"}))
    kicks = {}
    for code in leagues:
        for year in covered.get(code, []):
            try:
                kicks[(code, year)] = list(season_kickoffs(code, year))
            except Exception as exc:  # noqa: BLE001  one season failing never costs the rest
                print(f"  {code} {year}: no kickoffs ({type(exc).__name__}: {exc})")
    est = dh.estimate(kicks)
    out["estimate"] = est
    print(
        f"== Backfill estimate: a {est['looks_hours'][0]:g} h look plus the close, h2h at ten "
        f"books, {est['cost_per_snapshot']} credits a snapshot =="
    )
    for r in est["rows"]:
        print(
            f"  {r['league']} {r['season']}: {r['kickoffs']} kickoffs, {r['snapshots']} snapshots, "
            f"{r['credits']} credits"
        )
    for code, b in est["by_league"].items():
        print(
            f"  {code}: {b['seasons']} seasons, {b['snapshots']} snapshots, {b['credits']} credits"
        )
    print(f"  Total: {est['total']['snapshots']} snapshots, {est['total']['credits']} credits")
    print("DK_HISTORY_ESTIMATE_JSON " + json_dumps(est))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, default=str))


def cmd_backtest_edge12(args: argparse.Namespace) -> None:
    """Model 12% replayed per league on Pinnacle's early prices (edge12_backtest.py), plus
    the Champions League at DraftKings' bought close (cup_backtest.py). Football-data,
    Understat, ESPN and data-log's closes only: no Odds API key, no credits."""
    from soccer_stats import edge12_backtest as e12b
    from soccer_stats import leagues as lgs

    codes = args.leagues or lgs.live_codes()
    cup = _cup_close_reports(codes, args.cup_closes, ("edge12",))
    reports: dict[str, dict] = {}
    league_bets: dict[str, pd.DataFrame] = {}
    for code in codes:
        if code in cup:
            rep, b = cup[code]["edge12"]
        else:
            try:
                preds, pins, weight = _early_preds(code, args.from_season, args.burn_in)
                rep, b = e12b.league_report(code, preds, pins)
                rep["xg_weight"] = weight
            except Exception as exc:  # one league failing never costs the others
                rep, b = {"error": f"{type(exc).__name__}: {exc}"}, e12b.empty_bets(code)
        reports[code] = rep
        league_bets[code] = b
        _print_edge12(lgs.name(code), rep)
    out = e12b.build(
        reports,
        league_bets,
        from_season=args.from_season,
        dk=_read_dk(args.dk_file),
        names={c: lgs.name(c) for c in codes},
    )
    _print_edge12("early-price leagues pooled", out["all"])
    for code, m in out["all"]["by_league"].items():
        _print_edge12_block(code, m)
    for code, r in out["leagues"].items():
        _print_calibration(code, r.get("calibration"))
    _print_calibration("early-price leagues pooled", out["all"].get("calibration"))
    _print_bands("early-price leagues pooled", out["all"])
    if "by_odds_band" in out["leagues"].get("UCL", {}):
        _print_bands("Champions League at the close", out["leagues"]["UCL"])
    print("EDGE12_BANDS_JSON " + json_dumps(_bands_brief(out)))
    _print_sizing(out)
    print("EDGE12_SIZING_JSON " + json_dumps(_sizing_brief(out)))
    dk = out["draftkings_replay"]
    if dk:
        sm = dk["summary"]
        roi = "n/a" if sm.get("roi") is None else f"{sm['roi']:+.1%}"
        print(f"\n=== {dk['label']} (separate file) ===")
        print(f"  {sm.get('trades', 0)} trades, ROI {roi}")
    print(f"\n{out['bets_total']} bets in all ({len(out['bets'])} rows kept)")
    brief = {
        c: {k: r.get(k) for k in ("kind", "error", "candidates")} | _brief(r.get("edge12") or {})
        for c, r in out["leagues"].items()
    }
    print(
        "EDGE12_BACKTEST_JSON "
        + json_dumps({"leagues": brief, "all": _brief(out["all"]["edge12"])})
    )
    print(
        "EDGE12_CALIBRATION_JSON "
        + json_dumps(
            {
                "leagues": {
                    c: _calibration_brief(r.get("calibration")) for c, r in out["leagues"].items()
                },
                "all": _calibration_brief(out["all"].get("calibration")),
            }
        )
    )
    _write_backtest(out, args, "edge12_backtest.json", "Model 12% backtest")


def _brief(m: dict) -> dict:
    keys = ("bets", "win_rate", "breakeven", "roi", "roi_ci95", "clv", "clv_ci95", "avg_odds")
    return {k: m.get(k) for k in keys if k in m}


def json_dumps(obj) -> str:
    import json

    from soccer_stats.publish import _clean

    return json.dumps(_clean(obj), separators=(",", ":"))


def _print_filter_block(label: str, m: dict, clv_key: str = "") -> None:
    if not m.get("bets"):
        print(f"  {label}: 0 bets")
        return
    blk = m.get(clv_key) if clv_key else m
    clv = "n/a" if blk.get("clv") is None else f"{blk['clv']:+.1%}"
    beat = "n/a" if blk.get("beat_close") is None else f"{blk['beat_close']:.0%}"
    print(
        f"  {label}: {m['bets']} bets, won {m['win_rate']:.1%} vs model {m['model_p']:.1%} "
        f"vs implied {m['implied']:.1%}, ROI {m['roi']:+.1%} ({_fmt_range(m.get('roi_ci95'))}), "
        f"CLV {clv} (95% {_fmt_range(blk.get('clv_ci95'))}; 97.5% "
        f"{_fmt_range(blk.get('clv_ci975'))}; {blk['clv_bets']} with a close), "
        f"beat close {beat}, avg odds {m['avg_odds']:.2f}"
    )


def cmd_backtest_edge12_filters(args: argparse.Namespace) -> None:
    """The live Model 12% rule and two filters (A: model favourites only, B: price 3.00 or
    shorter) on Pinnacle's early prices, plus a descriptive E0 DraftKings check
    (lab/edge12_filters.py; pre-registered in docs/lab.md). Football-data, Understat and
    the cached DraftKings snapshots only: no Odds API key, no credits."""
    import json

    from soccer_stats import leagues as lgs
    from soccer_stats.data import pinnacle_prices
    from soccer_stats.lab import edge12_filters as ef
    from soccer_stats.publish import XG_WEIGHT, _clean

    codes = args.leagues or list(ef.LEAGUES)
    last = int("20" + ef.LAST_SEASON[:2])
    years = range(args.from_season - args.burn_in, last + 1)
    infos: dict[str, dict] = {}
    rule_bets: dict[str, dict] = {}
    for code in codes:
        try:
            _prefetch_seasons(code, years)
            matches = load_matches([code], years)
            matches, err = with_xg(matches)
            if err and lgs.LEAGUES[code].understat:
                print(f"{lgs.name(code)}: {err}")
            weight = XG_WEIGHT if matches["home_xg"].notna().any() else 0.0
            if lgs.LEAGUES[code].understat and not weight:
                # Pre-registered: xG weight 0.7 here; never fall back to goals only.
                raise RuntimeError(f"no Understat xG attached ({err})")
            factory = functools.partial(DixonColes, xg_weight=weight)
            preds = backtest.walk_forward(
                matches, start=f"{args.from_season}-07-01", model_factory=factory
            )
            pins = pinnacle_prices(code, range(args.from_season, last + 1))
            info, rb = ef.league_bets(preds, pins, code)
            info["xg_weight"] = weight
            info["xg_share"] = round(float(matches["home_xg"].notna().mean()), 4)
        except Exception as exc:  # one league failing never costs the others
            info, rb = {"error": f"{type(exc).__name__}: {exc}"}, {}
        infos[code] = info
        rule_bets[code] = rb
        print(f"\n=== Model 12% filters on Pinnacle early: {lgs.name(code)} ===")
        if info.get("error"):
            print(f"  {info['error']}")
            continue
        print(
            f"  xG weight {info['xg_weight']} (xG on {info['xg_share']:.0%} of matches); "
            "seasons scored: "
            f"{', '.join(info['seasons_scored']) or 'none'}; left out: "
            f"{', '.join(info['seasons_left_out']) or 'none'}; {info['candidates']} matches"
        )
        for rule in ef.RULES:
            _print_filter_block(rule, ef.metrics(rb[rule]))

    dk = None
    if not args.no_dk:
        try:
            dk = _edge12_dk_check(ef)
        except Exception as exc:
            dk = {"error": f"{type(exc).__name__}: {exc}"}
    out = ef.build(infos, rule_bets, names={c: lgs.name(c) for c in codes}, dk=dk)
    print("\n=== Model 12% filters, all leagues pooled ===")
    for rule in ef.RULES:
        _print_filter_block(rule, out["pooled"][rule])
    for rule in ef.RULES:
        print(f"\n--- {rule} by season (pooled, descriptive) ---")
        for s in out["by_season"][rule]:
            _print_filter_block(s["label"], s)
    if dk:
        print(f"\n=== {dk.get('label', 'DraftKings check')} ===")
        if dk.get("error"):
            print(f"  {dk['error']}")
        else:
            print(f"  {dk['matches']} matches with DraftKings candidates")
            for rule in ef.RULES:
                _print_filter_block(f"{rule} vs DraftKings' close", dk[rule])
                if dk[rule].get("bets"):
                    _print_filter_block(f"{rule} vs Pinnacle's close", dk[rule], "clv_pinnacle")
    dec = out["decision"]
    print("\n=== Decision (pre-registered) ===")
    for f, c in dec["checks"].items():
        print(
            f"  {f}: {c['bets']} bets, CLV 97.5% range {_fmt_range(c['clv_ci975'])}, "
            f"passes {c['passes']}"
        )
    print("  " + dec["verdict"])
    print(
        "EDGE12_FILTERS_JSON "
        + json.dumps(_clean({"pooled": out["pooled"], "decision": dec}), separators=(",", ":"))
    )
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"Results written to {path}")


def _print_side_block(label: str, m: dict) -> None:
    if not m.get("sides"):
        print(f"  {label}: 0 sides")
        return
    clv = "n/a" if m.get("clv") is None else f"{m['clv']:+.1%}"
    print(
        f"  {label}: {m['sides']} sides, won {m['win_rate']:.1%} vs model {m['model_p']:.1%} "
        f"vs implied {m['implied']:.1%}, ROI {m['roi']:+.1%} ({_fmt_range(m.get('roi_ci95'))}), "
        f"CLV {clv} ({_fmt_range(m.get('clv_ci95'))}), avg odds {m['avg_odds']:.2f}"
    )


def cmd_backtest_band_edges(args: argparse.Namespace) -> None:
    """A minimum edge per price band for the match rule, chosen on 2019/20-2022/23 and
    checked once on 2023/24-2024/25 at Pinnacle's early prices (lab/band_edges.py;
    pre-registered in docs/lab.md). Football-data and Understat only: no key, no credits."""
    import json

    from soccer_stats import leagues as lgs
    from soccer_stats.data import pinnacle_prices
    from soccer_stats.lab import band_edges as be
    from soccer_stats.publish import XG_WEIGHT, _clean

    codes = args.leagues or list(be.LEAGUES)
    last = int("20" + be.CHECK_SEASONS[-1][:2])
    years = range(args.from_season - args.burn_in, last + 1)
    targets: dict[str, pd.DataFrame] = {}
    infos: dict[str, dict] = {}
    for code in codes:
        try:
            _prefetch_seasons(code, years)
            matches = load_matches([code], years)
            matches, err = with_xg(matches)
            if err and lgs.LEAGUES[code].understat:
                print(f"{lgs.name(code)}: {err}")
            weight = XG_WEIGHT if matches["home_xg"].notna().any() else 0.0
            if lgs.LEAGUES[code].understat and not weight:
                # Pre-registered: xG weight 0.7 here; never fall back to goals only.
                raise RuntimeError(f"no Understat xG attached ({err})")
            factory = functools.partial(DixonColes, xg_weight=weight)
            preds = backtest.walk_forward(
                matches, start=f"{args.from_season}-07-01", model_factory=factory
            )
            pins = pinnacle_prices(code, range(args.from_season, last + 1))
            info, target = be.league_target(preds, pins)
            info["xg_weight"] = weight
            info["xg_share"] = round(float(matches["home_xg"].notna().mean()), 4)
            targets[code] = target
        except Exception as exc:  # one league failing never costs the others
            info = {"error": f"{type(exc).__name__}: {exc}"}
        infos[code] = info
        print(f"\n=== Price bands: {lgs.name(code)} ===")
        if info.get("error"):
            print(f"  {info['error']}")
            continue
        print(
            f"  xG weight {info['xg_weight']} (xG on {info['xg_share']:.0%} of matches); "
            f"seasons scored: {', '.join(info['seasons_scored']) or 'none'}; left out: "
            f"{', '.join(info['seasons_left_out']) or 'none'}; {info['candidates']} matches"
        )

    out = be.run(targets, infos, names={c: lgs.name(c) for c in codes})
    dev = out["development"]
    print(f"\n=== Development {out['settings']['development']}: {dev['matches']} matches ===")
    for b in be.BANDS:
        print(f"\n--- {be.BAND_LABELS[b]} ---")
        _print_side_block("all edges", dev["by_band"][b])
        for r in dev["buckets"][b]:
            hi = "up" if r["edge_hi"] is None else f"{r['edge_hi']:.0%}"
            _print_side_block(f"edge {r['edge_lo']:.0%} to {hi}", r)
        for r in dev["scan"][b]:
            _print_side_block(f"edge >= {r['t']:.0%}", r)
        c = dev["chosen"][b]
        t = "none" if c["t"] is None else f"{c['t']:.0%}"
        print(f"  chosen threshold {t}: {c['why']}")
    print("\n=== Frozen rule (from development only) ===")
    for b in be.BANDS:
        r, rs = out["rule"][b], out["rule_star"][b]
        print(
            f"  {b}: R {'off' if r is None else f'{r:.0%}'}; "
            f"R* {'none' if rs is None else f'{rs:.0%}'}"
        )
    chk = out["check"]
    print(f"\n=== Check {out['settings']['check']}: {chk['matches']} matches, pooled ===")
    for name, label in (
        ("R", "R (the band rule)"),
        ("R_star", "R* (no band off, descriptive)"),
        ("baseline", "Baseline 12% (descriptive)"),
        ("A", "A, model > 50% (descriptive)"),
        ("B", "B, price <= 3.00 (descriptive)"),
    ):
        _print_filter_block(label, chk["pooled"][name])
    for name in ("R", "R_star"):
        print(f"\n--- {name} by band (check, descriptive) ---")
        for b in be.BANDS:
            _print_filter_block(b, chk["by_band"][name][b])
    print("\n--- R and baseline by league (check, descriptive) ---")
    for code, lg in out["leagues"].items():
        _print_filter_block(f"{code} R", lg.get("R") or {})
        _print_filter_block(f"{code} baseline", lg.get("baseline") or {})
    dec = out["decision"]
    print("\n=== Decision (pre-registered) ===")
    print("  " + dec["verdict"])
    print(
        "BAND_EDGES_JSON "
        + json.dumps(
            _clean(
                {
                    "rule": out["rule"],
                    "rule_star": out["rule_star"],
                    "chosen": dev["chosen"],
                    "check": chk["pooled"],
                    "decision": dec,
                }
            ),
            separators=(",", ":"),
        )
    )
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"Results written to {path}")


def _prefetch_seasons(code: str, years, tries: int = 4, wait: float = 20.0) -> None:
    """Download each past season's football-data file into the raw cache, retrying network
    errors (football-data sometimes times out; a past season is then cached for good)."""
    import time

    import requests

    from soccer_stats.data import download

    for year in years:
        for attempt in range(1, tries + 1):
            try:
                download(code, year)
                break
            except requests.RequestException as exc:
                if attempt == tries:
                    raise
                print(f"{code} {year}: {type(exc).__name__}, retry {attempt} of {tries - 1}")
                time.sleep(wait * attempt)


def _edge12_dk_check(ef) -> dict:
    """E0's DraftKings 2025/26 candidates as backtest-dk builds them (looks 48 h and 3 h,
    xG weight 0.7, burn-in 2), from the cached snapshots only."""
    from soccer_stats.odds_history import load_history
    from soccer_stats.publish import XG_WEIGHT

    year = 2025
    matches = load_matches(["E0"], range(year - 2, year + 1))
    matches, err = with_xg(matches)
    if err:
        print(f"DraftKings check: {err}")
    history = load_history("E0", set(matches["home"]))
    if history.empty:
        return {"error": "no cached DraftKings snapshots"}
    weight = XG_WEIGHT if matches["home_xg"].notna().any() else 0.0
    factory = functools.partial(DixonColes, xg_weight=weight)
    cands = backtest.dk_candidates(
        matches, history, start=f"{year}-07-01", looks_hours=(48.0, 3.0), model_factory=factory
    )
    return ef.dk_check(cands, season=f"{year % 100:02d}{(year + 1) % 100:02d}")


def _print_goals(goals: dict) -> None:
    print("\n=== Anytime goalscorer (stage 1: no odds), P(scores | plays) ===")
    for view in ("before_lineups", "lineup_known"):
        for split, s in (goals.get(view) or {}).items():
            if not s.get("n"):
                continue
            parts = [
                f"{view:>14} {split:>11}: {s['n']} apps, scored {s['scored_rate']:.1%} "
                f"vs predicted {s['predicted_rate']:.1%}; log loss {s['model']['log_loss']:.4f}"
            ]
            for b in ("season_goals", "season_xg"):
                v = s[f"vs_{b}"]
                rng = v["range95"] or [float("nan")] * 2
                parts.append(f"vs {b} {v['diff']:+.4f} ({rng[0]:+.4f} to {rng[1]:+.4f})")
            print("; ".join(parts))
    print(f"Goalscorer gate ({goals['gate']['rule']}): {goals['gate']['passed']}")


def cmd_backtest_players(args: argparse.Namespace) -> None:
    import json

    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goals as pg
    from soccer_stats import trades as tr
    from soccer_stats.factors import ALL_FACTORS, build_features
    from soccer_stats.player_data import load_appearances
    from soccer_stats.player_odds import load_history as load_player_odds
    from soccer_stats.publish import _clean

    seasons = _years(args.seasons)
    # The season in progress joins once it has played matches; before that (or with a
    # source down) it's left out rather than failing the weekly run.
    if len(seasons) > 1 and seasons[-1] >= current_season():
        why = _season_not_ready(args.league, seasons[-1])
        if why:
            print(f"Leaving out {seasons[-1]}/{(seasons[-1] + 1) % 100:02d}: {why}")
            seasons = seasons[:-1]
    args.seasons = f"{seasons[0]}-{seasons[-1]}" if len(seasons) > 1 else str(seasons[0])
    years = range(seasons[0] - args.burn_in, seasons[-1] + 1)
    apps, missing = load_appearances(args.league, years)
    if apps.empty:
        raise SystemExit(
            f"No player appearances loaded ({missing} match files missing): Understat's match "
            "data couldn't be read, so the player model can't be tested."
        )
    print(
        f"{len(apps)} appearances from {apps['match_id'].nunique()} matches"
        + (f" ({missing} matches couldn't be downloaded)" if missing else "")
    )
    starters = apps[apps["started"]].groupby(["match_id", "team"]).size()
    print(f"Starters per team per match: {starters.value_counts().sort_index().to_dict()}")
    matches = load_matches([args.league], years)
    matches, err = with_xg(matches)
    preds = backtest.walk_forward(
        matches,
        start=f"{seasons[0] - args.burn_in + 1}-07-01",
        model_factory=functools.partial(DixonColes, xg_weight=0.7 if not err else 0.0),
    )
    feats = build_features(apps, pb.match_info(preds, apps))
    start = f"{seasons[0]}-07-01"

    before = pb.walk_forward(feats, start)
    known = pb.walk_forward(feats, start, lineup_known=True)
    s_before, s_known = pb.score(before), pb.score(known)
    sot_count = pb.score(pb.walk_forward(feats, start, sot_method="count"))
    sot_method = "count" if sot_count["sot"]["model"] < s_before["sot"]["model"] else "thin"
    ab = pb.ablation(feats, start, s_before)
    factors = pb.kept_factors(ab["kept_groups"]) or ALL_FACTORS
    if sot_method == "count" or factors != ALL_FACTORS:  # final model with the choices made
        before = pb.walk_forward(feats, start, factors, sot_method=sot_method)
        s_final = pb.score(before)
    else:
        s_final = s_before
    rec = pb.reconcile_team_totals(known)
    gate = {
        "shots": s_final["shots"]["beats_baseline"],
        "sot": s_final["sot"]["beats_baseline"],
    }
    gate["passed"] = gate["shots"] and gate["sot"]

    out = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "seasons": args.seasons,
        "gate": gate,
        "factors": factors,
        "sot_method": sot_method,
        "before_lineups": s_final,
        "lineup_known": s_known,
        # stage 1 per season, so a new season's few matches are visible on their own
        "by_season": pb.score_by_season(before),
        "sot_methods": {"thin": s_before["sot"]["model"], "count": sot_count["sot"]["model"]},
        "ablation": ab,
        "team_totals": rec,
        "starters_per_team": {str(k): int(v) for k, v in starters.value_counts().items()},
    }
    hist = load_player_odds(args.league, set(apps["team"]))
    if not hist.empty:
        known_final = pb.walk_forward(
            feats, start, factors, lineup_known=True, sot_method=sot_method
        )
        trades, info = pb.priced_trades(before, hist, apps, league=args.league, known=known_final)
        lines = info.pop("_lines", {})
        if args.out and any(not d.empty for d in lines.values()):
            keep = [
                "kickoff",
                "home",
                "away",
                "player",
                "player_id",
                "team",
                "position",
                "started",
                "market",
                "line",
                "side",
                "odds",
                "implied",
                "p_model",
                "p",
                "exp_count",
                "actual",
                "won",
            ]
            frames = [d.assign(kind=k)[["kind", *keep]] for k, d in lines.items() if not d.empty]
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            pd.concat(frames).round(4).to_csv(
                Path(args.out).with_name(f"{args.league}_player_lines.csv.gz"), index=False
            )
        out["priced"] = {**info, **tr.report(trades)} if not trades.empty else info
        out["edge_threshold"] = info.get("edge_threshold")
        for name, st in info.get("strategies", {}).items():
            _print_edge_threshold(f"player shots, {name}", st.get("edge_threshold"))
        out["trades"] = (
            trades.sort_values("kickoff", ascending=False).to_dict("records")
            if not trades.empty
            else []
        )
        if args.out and not trades.empty:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            trades.to_csv(args.out, index=False)

    # Anytime goalscorer, stage 1 (no odds): same appearances and match model.
    # The forward window (from 2026-10-10) was opened once on 1 Nov 2026; the opening is
    # recorded in player_goals.FORWARD_OPENED, so runs without a reason include it too.
    goals = {
        "generated_at": out["generated_at"],
        "seasons": args.seasons,
        **pg.stage1_goals(pg.goal_features(feats), start, args.goal_forward_reason or None),
    }
    fw = goals["forward_window"]
    print(
        f"Goalscorer forward window from {fw['start']}: "
        + ("open" if fw["open"] else f"locked, {fw['dropped']} appearances left out")
    )
    for line in fw["log"]:
        print(f"Goalscorer forward window log: {line}")
    _print_goals(goals)

    print(f"\n=== Player model, {args.seasons} (stage 1: no odds) ===")
    for name, sc in (("Before lineups", s_final), ("Lineup known", s_known)):
        for c in ("shots", "sot"):
            r = sc[c]
            print(
                f"{name:>15} {c:>5}: log loss {r['model']:.4f} vs baseline {r['baseline']:.4f}"
                f" ({'beats' if r['beats_baseline'] else 'does NOT beat'} it)"
            )
    for season, r in out["by_season"].items():
        print(
            f"  {season}: {r['appearances']} appearances, shots {r['shots']['model']:.4f} vs "
            f"{r['shots']['baseline']:.4f}, on target {r['sot']['model']:.4f} vs "
            f"{r['sot']['baseline']:.4f}"
        )
    print(
        f"Shots on target method: {sot_method} "
        f"(thin {out['sot_methods']['thin']:.4f}, count {out['sot_methods']['count']:.4f})"
    )
    print("Ablation (log loss without each group; kept if removing it hurts):")
    for g in ab["groups"]:
        print(
            f"  without {g['without']:>9}: {g['log_loss']:.4f} ({g['change']:+.4f}) "
            f"{'kept' if g['kept'] else 'DROPPED'}"
        )
    if rec:
        print(
            f"Team totals: players' expected shots / team expected shots = "
            f"{rec['ratio_to_expected']:.3f} (tolerance ±{rec['tolerance']:.0%})"
        )
    print(
        f"Gate: {'PASSED' if gate['passed'] else 'not passed'}: player odds and trades are "
        f"{'on' if gate['passed'] else 'off'}"
    )
    if "priced" in out:
        pr = out["priced"]
        s = pr.get("summary", {})
        print(
            f"Stage 2: {s.get('trades', 0)} player trades, ROI {_fmt(s.get('roi'), 'pct')}, "
            f"CLV {_fmt(s.get('clv_dk'), 'pct')}; {pr['unmatched_names']} names unmatched"
        )
        for name, st in pr.get("strategies", {}).items():
            sweep = ", ".join(
                f"{th}: {x.get('trades', 0)} / {_fmt(x.get('roi'), 'pct')}"
                for th, x in st["sweep"].items()
            )
            print(f"  {name:>13} (trades / ROI by edge threshold): {sweep}")
        detail = {k: v for k, v in pr.items() if k not in ("summary", "breakdowns", "strategies")}
        print("Stage 2 detail: " + json.dumps(detail, default=str))

    path = (
        Path(args.json)
        if args.json
        else (
            Path(args.log_dir) / "backtest" / f"{args.league}_players.json"
            if args.log_dir
            else None
        )
    )
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_clean(out), separators=(",", ":")))
        print(f"Saved to {path}")
        # Per-player results for the app's Players view (kept out of data.json: it's big).
        detail = {
            "generated_at": out["generated_at"],
            "seasons": args.seasons,
            **pb.player_report(before),
        }
        dpath = path.with_name(f"{args.league}_players_detail.json")
        dpath.write_text(json.dumps(_clean(detail), separators=(",", ":")))
        print(f"Per-player results for {len(detail['players'])} players saved to {dpath}")
        gpath = path.with_name(f"{args.league}_goals.json")
        gpath.write_text(json.dumps(_clean(goals), separators=(",", ":")))
        print(f"Anytime goalscorer stage 1 saved to {gpath}")


def cmd_backfill_players(args: argparse.Namespace) -> None:
    from soccer_stats.player_data import season_matches
    from soccer_stats.player_odds import backfill

    now = pd.Timestamp.now(tz="UTC")
    ks = pd.concat([season_matches(args.league, y)["kickoff"] for y in _years(args.seasons)])
    ks = ks[(ks < now) & (ks >= pd.Timestamp("2023-05-03", tz="UTC"))]
    rep = backfill(
        ks,
        args.league,
        max_credits=args.max_credits,
        keep_credits=args.keep_credits,
        dry_run=args.dry_run,
    )
    print(f"{len(ks)} matches played in {args.seasons}")
    for line in rep.lines():
        print(line)
    if args.dry_run:
        print("Dry run: no API calls made.")


def cmd_player_odds_check(args: argparse.Namespace) -> None:
    from soccer_stats.player_odds import check

    for line in check(args.league):
        print(line)


def _goal_league_feats(league: str, open_forward: str):
    """Understat appearances 2021/22-2025/26 (and 2026/27 only when the forward window is
    opened) with the goal features and that league's match model."""
    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goal_lab as gl
    from soccer_stats import player_goals as pg
    from soccer_stats.factors import build_features
    from soccer_stats.models.player_goals import FIT_OPTIONS
    from soccer_stats.player_data import load_appearances

    years = range(2021, current_season() + 1 if open_forward else 2026)
    apps, missing = load_appearances(league, years)
    print(f"{league}: {len(apps)} appearances ({missing} match files missing)")
    matches, err = with_xg(load_matches([league], years))
    preds = backtest.walk_forward(
        matches,
        start="2022-07-01",
        # Tight options: the same inputs give the same chances on any machine (lead, 1 Nov).
        model_factory=functools.partial(
            DixonColes, xg_weight=0.7 if not err else 0.0, options=FIT_OPTIONS
        ),
    )
    mi = pb.match_info(preds, apps)
    feats = gl.extra_features(pg.goal_features(build_features(apps, mi)))
    if not open_forward:  # nothing from the forward window is ever computed while locked
        feats = feats[feats["kickoff"] < gl.FORWARD_START]
    cover = feats["team_xg"].notna().mean() if "team_xg" in feats else 0.0
    print(
        f"{league}: match-model coverage {cover:.1%} of appearances" + (f" ({err})" if err else "")
    )
    return feats.reset_index(drop=True)


def cmd_goal_league(args: argparse.Namespace) -> None:
    """One league's goalscorer rows for the round-8 test (docs/player_props.md §10)."""
    import json

    from soccer_stats import player_goal_lab as gl
    from soccer_stats.lab.harness import Holdout
    from soccer_stats.publish import _clean

    feats = _goal_league_feats(args.league, args.open_forward)
    out = {"league": args.league}
    lo = pd.Timestamp("2023-07-01", tz="UTC")
    rows = gl.scored_rows(
        feats, args.league, lo, gl.FORWARD_START, Holdout(gl.FORWARD_START), gl.LEAGUE_SEASONS
    )
    out["history"] = gl.bench_tests(rows, gl.LEVEL_LEAGUE)
    _print_bench(args.league, out["history"])
    if args.rows:
        Path(args.rows).parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(args.rows, index=False)
    if args.open_forward:
        fh = gl.forward_holdout(args.open_forward)
        hi = feats["kickoff"].max() + pd.Timedelta(days=1)
        fr = gl.scored_rows(feats, args.league, gl.FORWARD_START, hi, fh)
        fr = fr[pd.to_datetime(fr["kickoff"], utc=True) >= gl.FORWARD_START]
        out["forward_log"] = fh.events
        if args.rows:
            fr.to_csv(Path(args.rows).with_name(f"forward_{args.league}.csv.gz"), index=False)
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def _print_bench(name: str, res: dict) -> None:
    import json

    a, b = res.get("all_before_lineups") or {}, res.get("starters_lineup_known") or {}
    if not a:
        print(f"{name}: no rows")
        return
    va, vb = a["vs"], b["vs"]
    print(
        f"{name}: {a['rows']} appearances, {a['matches']} matches | A before lineups: log loss "
        f"{a['model']['log_loss']}, gain vs season goals {va['season_goals']['gain']} "
        f"{va['season_goals']['range']}, vs season xG {va['season_xg']['gain']} "
        f"{va['season_xg']['range']} -> beats both: {a['beats_both']}"
    )
    print(
        f"{name}: {b['rows']} starters | B lineup known: log loss {b['model']['log_loss']}, "
        f"vs goals {vb['season_goals']['gain']} {vb['season_goals']['range']}, vs xG "
        f"{vb['season_xg']['gain']} {vb['season_xg']['range']}, vs A {b['vs_A']['gain']}, "
        f"AUC {b['model']['auc']}, 30%+ {b['model']['share_30plus']:.1%}, "
        f"tail {json.dumps(b['model']['tail'])}"
    )


def _print_bcal(res: dict, prefix: str = "B-cal") -> None:
    import json

    for key, c in (res.get("coefficients") or {}).items():
        print(f"{prefix} {key}: {json.dumps(c)}")
    for name, v in [("Pooled", res["pooled"]), *res["leagues"].items()]:
        if not v.get("rows"):
            continue
        b, bc = v["b"], v
        print(
            f"{prefix} {name}: {v['rows']} starters | log loss B {b['model']['log_loss']} -> "
            f"B-cal {bc['model']['log_loss']}, B-cal vs B {bc['vs_B']['gain']} "
            f"{bc['vs_B']['range']}, vs xG B {b['vs']['season_xg']['gain']} -> B-cal "
            f"{bc['vs']['season_xg']['gain']}, 30%+ B {b['model']['share_30plus']:.1%} -> "
            f"B-cal {bc['model']['share_30plus']:.1%}"
        )
        print(f"{prefix} {name}: tail B {json.dumps(b['model']['tail'])}")
        print(f"{prefix} {name}: tail B-cal {json.dumps(bc['model']['tail'])}")


def cmd_goal_pool(args: argparse.Namespace) -> None:
    """Pool the leagues' rows: the historical answer, and the forward check if present."""
    import json

    from soccer_stats import player_goal_lab as gl
    from soccer_stats.publish import _clean

    d = Path(args.rows_dir)
    hist = {
        p.name.split("_")[1].split(".")[0]: pd.read_csv(p) for p in sorted(d.rglob("rows_*.csv.gz"))
    }
    for r in hist.values():
        r["started"] = r["started"].astype(bool)
    out = {"history": gl.history_report(hist)}
    for lg, res in out["history"]["leagues"].items():
        _print_bench(lg, res)
    if "pooled_new_leagues" in out["history"]:
        _print_bench("Pooled SP1+D1+I1+F1", out["history"]["pooled_new_leagues"])
    print(
        "Beats both benchmarks (A, all appearances, 99.375%): "
        + json.dumps(out["history"]["answer"])
    )
    allh = pd.concat(list(hist.values()), ignore_index=True) if hist else pd.DataFrame()
    if not allh.empty:  # §12: B-cal on the seen seasons, descriptive
        allh["season"] = allh["season"].astype(str)
        out["b_cal_development"] = gl.bcal_development(allh)
        _print_bcal(out["b_cal_development"])
    fwd = sorted(d.rglob("forward_*.csv.gz"))
    if fwd:
        fr = pd.concat([pd.read_csv(p) for p in fwd], ignore_index=True)
        fr["started"] = fr["started"].astype(bool)
        fr["season"] = fr["season"].astype(str)
        if not allh.empty:  # B-cal for the window is fitted on the locked history only
            fr, out["b_cal_forward_coefficients"] = gl.add_bcal(fr, allh)
        out["forward"] = gl.forward_report(fr)
        fo = out["forward"]
        # The window opens once, so the whole report goes to the log (artifacts may expire).
        print(f"Forward window: {fo['matches']} matches, enough for the gate: {fo['enough']}")
        if "pooled" in fo:
            _print_bench("Forward pooled (95%)", fo["pooled"])
            for lg, res in fo["leagues"].items():
                _print_bench(f"Forward {lg} (95%, not gated)", res)
        for key, c in (out.get("b_cal_forward_coefficients") or {}).items():
            print(f"Forward B-cal fit {key}: {json.dumps(c)}")
        if "b_cal" in fo:
            _print_bcal(fo["b_cal"], prefix="Forward B-cal")
        print("Forward check: " + json.dumps(fo.get("gate"), default=str))
        if "b_cal" in fo:
            print("Forward check, B-cal: " + json.dumps(fo["b_cal"]["gate"]))
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def cmd_goal_lab(args: argparse.Namespace) -> None:
    """Goalscorer model improvements (docs/player_props.md §8), print-only."""
    import json

    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goal_lab as gl
    from soccer_stats import player_goals as pg
    from soccer_stats.factors import build_features
    from soccer_stats.lab.harness import Holdout
    from soccer_stats.player_data import load_appearances
    from soccer_stats.publish import _clean

    years = range(2021, current_season() + 1 if args.open_forward else 2026)
    apps, missing = load_appearances(args.league, years)
    print(f"{len(apps)} appearances ({missing} match files missing)")
    matches, err = with_xg(load_matches([args.league], years))
    preds = backtest.walk_forward(
        matches,
        start="2022-07-01",
        model_factory=functools.partial(DixonColes, xg_weight=0.7 if not err else 0.0),
    )
    feats = gl.extra_features(pg.goal_features(build_features(apps, pb.match_info(preds, apps))))
    fwd = feats["kickoff"] >= gl.FORWARD_START
    if not args.open_forward:
        feats = feats[~fwd]  # the forward window is never computed on while locked
    feats = feats.reset_index(drop=True)
    out = {"pre_registration": "docs/player_props.md section 8"}

    print("\n=== Development (2023/24-2024/25), starters, lineup known ===")
    dev, tuned = gl.predict_dev(feats, Holdout(gl.SEEN_START))
    res = gl.compare(dev, feats)
    out.update(development=res, gbm_tuning=tuned)
    for c, d in res["candidates"].items():
        t = res["tests"].get(c, {})
        print(
            f"  {c}: log loss {d['log_loss']} (season-xG {d.get('log_loss_season_xg')}), "
            f"Brier {d['brier']}, resolution {d['resolution']}, AUC {d['auc']}, "
            f"30%+ {d['share_30plus']:.1%}, tail ok {d['tail']['ok']}"
            + (
                f" | vs {t['vs']}: gain {t['gain']} range {t['range']} -> "
                f"{'PASS' if t['passes'] else 'no'}"
                if t
                else ""
            )
        )
    for c in ("A", "B"):
        print(f"  {c} tail: {json.dumps(res['candidates'][c]['tail'])}")
    chosen = res["chosen"]
    print(f"Chosen: {chosen} (B if none of C-H passed)")

    names = sorted({"A", "B", chosen})
    seen = Holdout(gl.SEEN_START)
    seen.unlock(
        "goal-lab: 2025/26 reported as 'seen' after selection (pre-registered in "
        "docs/player_props.md section 8); it chooses nothing"
    )
    slo, shi = gl.SEEN_START, pd.Timestamp("2026-07-01", tz="UTC")
    sp = pd.DataFrame({n: gl.predict(feats, n, slo, shi, seen, _gbm_cfg(tuned, n)) for n in names})
    out["seen_2526"] = gl.score_window(sp, feats, names)
    out["seen_2526"]["holdout_log"] = seen.events
    for c, d in out["seen_2526"]["candidates"].items():
        print(
            f"  seen 2025/26 {c}: log loss {d['log_loss']}, AUC {d['auc']}, "
            f"tail {json.dumps(d['tail'])}"
        )
    print("  seen 2025/26 vs B: " + json.dumps(out["seen_2526"]["vs_ref"], default=str))

    if args.pilot_log and Path(args.pilot_log).exists():
        out["pilot"] = _goal_pilot_describe(
            gl.parse_pilot_log(Path(args.pilot_log).read_text()), apps, feats, sp, names
        )
        print("Pilot (5 matches, descriptive only): " + json.dumps(out["pilot"]["summary"]))

    if args.open_forward:
        fh = gl.forward_holdout(args.open_forward)
        flo = gl.FORWARD_START
        fhi = feats["kickoff"].max() + pd.Timedelta(days=1)
        fp = pd.DataFrame(
            {n: gl.predict(feats, n, flo, fhi, fh, _gbm_cfg(tuned, n)) for n in names}
        )
        out["forward"] = gl.score_window(fp, feats, names)
        out["forward"]["matches"] = int(feats.loc[fp.index, "match_id"].nunique())
        out["forward"]["holdout_log"] = fh.events
        print("Forward check: " + json.dumps(out["forward"], default=str)[:2000])
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def _gbm_cfg(tuned: dict, name: str):
    """H's settings for a later window: the ones chosen for the last development season."""
    if name != "H" or not tuned:
        return None
    return tuned[max(tuned)]["config"]


def _goal_pilot_describe(prices, apps, feats, sp, names) -> dict:
    """Model vs the best price per starter in the round-5 pilot matches (descriptive)."""
    from soccer_stats.odds_feed import _team
    from soccer_stats.player_data import match_in_fixture

    known = set(apps["team"])
    rows = []
    for (home, away), g in prices.groupby(["home", "away"]):
        h, a = _team(home, known), _team(away, known)
        game = feats[(feats["team"] == h) & (feats["opponent"] == a) & (feats["season"] == "2526")]
        if game.empty:
            continue
        rosters = {
            t: dict(
                game[game["team"] == t][["player_id", "player"]].itertuples(index=False, name=None)
            )
            for t in (h, a)
        }
        found, _ = match_in_fixture(g["player"].unique(), rosters)
        best = g.groupby("player")["yes"].max()
        for name, odds in best.items():
            if name not in found:
                continue
            pid, team = found[name]
            r = game[(game["player_id"] == pid)]
            if r.empty or not bool(r["started"].iloc[0]):
                continue
            i = r.index[0]
            row = {
                "match": f"{h} v {a}",
                "player": name,
                "best_odds": float(odds),
                "implied": round(1 / float(odds), 4),
                "scored": int(r["goals"].iloc[0] > 0),
            }
            for n in names:
                v = sp[n].get(i, np.nan) if n in sp else np.nan
                row[f"p_{n}"] = None if pd.isna(v) else round(float(v), 4)
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return {"summary": {"starters": 0}, "rows": []}
    summary = {
        "starters": len(df),
        "matches": int(df["match"].nunique()),
        "implied": round(float(df["implied"].mean()), 4),
        "scored": round(float(df["scored"].mean()), 4),
    }
    for n in names:
        c = f"p_{n}"
        d = df.dropna(subset=[c])
        ev = d[c] * d["best_odds"] - 1
        summary[n] = {
            "mean_p": round(float(d[c].mean()), 4),
            "model_above_price": int((d[c] > d["implied"]).sum()),
            "of_those_scored": int(d.loc[d[c] > d["implied"], "scored"].sum()),
            "edge_12pct": int((ev >= 0.12).sum()),
            "edge_12pct_scored": int(d.loc[ev >= 0.12, "scored"].sum()),
        }
    return {"summary": summary, "rows": df.to_dict("records")}


def _goal_predictions(league: str, holdout_reason: str):
    """Understat appearances (2022/23-2025/26) and the goalscorer model's walk-forward
    chances for 2025/26 with the lineup known (the pilot is priced at the close)."""
    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goals as pg
    from soccer_stats.factors import build_features
    from soccer_stats.player_data import load_appearances

    years = range(2022, 2026)
    apps, missing = load_appearances(league, years)
    if apps.empty:
        raise SystemExit("No Understat appearances loaded: nothing to match the prices to.")
    matches, err = with_xg(load_matches([league], years))
    preds = backtest.walk_forward(
        matches,
        start="2023-07-01",
        model_factory=functools.partial(DixonColes, xg_weight=0.7 if not err else 0.0),
    )
    feats = pg.goal_features(build_features(apps, pb.match_info(preds, apps)))
    feats = feats[feats["kickoff"] < pd.Timestamp("2026-07-01", tz="UTC")]
    hold = pg.stage1_holdout(holdout_reason)
    gp = pg.walk_forward(feats, "2025-07-01", lineup_known=True, holdout=hold)
    print(f"{len(apps)} appearances ({missing} match files missing); {len(gp)} 2025/26 chances")
    return apps, gp


def cmd_corner_history_probe(args: argparse.Namespace) -> None:
    """Does The Odds API's history carry Pinnacle's team corners? Never past --cap."""
    from soccer_stats.edge import corner_history

    corner_history.cli(args.cap, args.json)


def cmd_goalscorer_probe(args: argparse.Namespace) -> None:
    """Priced goalscorer test, step 0: who prices anytime goalscorer in the five leagues,
    live and in history (2025/26, 2026/27), and how many names match; within --cap."""
    import json

    from soccer_stats import player_goal_probe as gp
    from soccer_stats.publish import _clean

    res = gp.run(args.cap)
    for line in res["log"]:
        print(f"  {line}")
    for line in gp.summary_lines(res):
        print(line)
    print(f"Credits spent: {res['spent']} of {args.cap}; credits left {res.get('left')}")
    body = json.dumps(_clean({k: v for k, v in res.items() if k != "log"}), default=str)
    print("GOALSCORER_PROBE_JSON " + body)
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def cmd_market_probe(args: argparse.Namespace) -> None:
    """Player-prop market probe (lead, 26 Nov): who prices shots, shots on target, assists,
    cards and any goal-or-assist market, at which lines and margins; within --cap."""
    import json

    from soccer_stats import player_market_probe as mp
    from soccer_stats.publish import _clean

    follow = getattr(args, "shots_alternates", False)
    if follow:
        res = mp.run(args.cap, markets=mp.ALT_MARKETS, books=mp.ALT_BOOKS)
    else:
        res = mp.run(args.cap)
    for line in res["log"]:
        print(f"  {line}")
    for line in mp.summary_lines(res):
        print(line)
    if follow:
        res["shots_report"] = _shots_alternates_report(mp, res)
    print(f"Credits spent: {res['spent']} of {args.cap}; credits left {res.get('left')}")
    body = json.dumps(_clean({k: v for k, v in res.items() if k != "log"}), default=str)
    print("MARKET_PROBE_JSON " + body)
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def _shots_alternates_report(mp, res: dict) -> dict:
    """The follow-up probe's report: per league and line each book's Over-sum against the
    players per match who went over (E0's Understat 2023/24-2025/26, starters and all), and
    each book against FanDuel's price on the same player and line (FanDuel at 2.0 or
    shorter); the live FanDuel bodies are the first probe's, the same matches."""
    from soccer_stats.player_data import load_appearances

    actual = {}
    try:
        apps, _ = load_appearances("E0", range(2023, 2026), max_new=0)
        actual = mp.shot_rates(apps)
    except Exception as exc:  # noqa: BLE001  (no Understat files: no actual rates)
        print(f"Shot rates: none ({type(exc).__name__})")
    print("Shot rates, E0 2023/24-2025/26 (players per match over the line, all / starters): "
          + ", ".join(f"{k[0][7:]} {k[1]}: {v}/{actual.get((k[0], k[1], 'starters'))}"
                      for k, v in actual.items() if len(k) == 2))  # fmt: skip
    out = {}
    base = mp.probe_dir()
    parts = {lg: (r.get("event_id"), "live_") for lg, r in res.get("leagues", {}).items()}
    parts["E0 history"] = (None, "")
    for name, (eid, prefix) in parts.items():
        lg = name.split()[0]
        r = mp.load_bodies(base / lg, prefix if prefix else "*_hist_")
        if r.empty:
            continue
        r = r[r["event_id"] == eid] if eid else r[r["stamp"] == "hist"]
        rep = mp.line_report(r, actual if lg == "E0" else None)
        vs = mp.vs_fanduel(r)
        out[name] = {"lines": rep, "vs_fanduel": vs}
        for x in rep:
            if x["line"] <= 2.5:
                mk = "shots" if x["market"] == "player_shots" else "on target"
                tail = (
                    f", actual {x['actual_per_match']}, markup {x['markup']:+.0%}"
                    if x["markup"] is not None
                    else ""
                )
                print(f"  {name} {mk} {x['line']} {x['book']}: {x['players']} players, "
                      f"avg Over {x['avg_over']}, {x['share_2_or_shorter']:.0%} at 2.0 or shorter, "
                      f"Over-sum {x['over_sum']}{tail}")  # fmt: skip
        for v in vs:
            print(f"  {name} vs FanDuel (FanDuel 2.0 or shorter) {v['market']} {v['book']}: "
                  f"{v['pairs']} pairs, implied {v['implied_vs_fanduel']:.3f} of FanDuel's, "
                  f"{v['longer_than_fanduel']:.0%} longer")  # fmt: skip
    return out


def cmd_assist_lab(args: argparse.Namespace) -> None:
    """Assists and score-or-assist against season baselines (lead, 26 Nov; development
    2023/24-2024/25, 2025/26 described apart, 2026/27 never touched; no prices, no key)."""
    import json

    from soccer_stats import player_assist_lab as al
    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goals as pg
    from soccer_stats.factors import build_features
    from soccer_stats.models.player_goals import FIT_OPTIONS
    from soccer_stats.player_data import load_appearances
    from soccer_stats.publish import _clean

    lg = args.league
    years = range(2021, 2026)
    apps, missing = load_appearances(lg, years, max_new=0)  # cached files only
    print(f"{lg}: {len(apps)} appearances ({missing} match files not held)")
    for s, n in apps.groupby("season")["match_id"].nunique().items():
        print(f"  season {s}: {n} matches with player files")
    matches, err = with_xg(load_matches([lg], years))
    preds = backtest.walk_forward(
        matches,
        start="2022-07-01",
        model_factory=functools.partial(
            DixonColes, xg_weight=0.7 if not err else 0.0, options=FIT_OPTIONS
        ),
    )
    feats = al.assist_features(pg.goal_features(build_features(apps, pb.match_info(preds, apps))))
    feats = feats[feats["kickoff"] < pg.FORWARD_START].reset_index(drop=True)
    rows = al.scored_rows(
        feats, pd.Timestamp("2023-07-01", tz="UTC"), pg.FORWARD_START, al.holdout()
    )
    out = {"league": lg, "report": al.report(rows), "base_rates": al.base_rates(apps)}
    for part, r in out["report"].items():
        for what in ("assists", "score_or_assist"):
            c = r.get(what) or {}
            if c.get("rows"):
                print(
                    f"{lg} {part} {what}: {c['rows']} starters, {c['matches']} matches, rate "
                    f"{c['rate']:.3f}, log loss model {c['ll_model']:.5f} vs season baseline "
                    f"{c['ll_bench']:.5f}, gain {c['gain']:+.5f} {c['range']} "
                    f"{'beats' if c['beats'] else 'does not beat'}"
                )
    print(f"{lg} base rates: {out['base_rates']}")
    print("ASSIST_LAB_JSON " + json.dumps(_clean(out), default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def cmd_espn_players(args: argparse.Namespace) -> None:
    """ESPN as a player-data fallback for Understat (lead, 26 Nov; free, no key): which
    per-player fields ESPN's match summaries hold, by league and season."""
    import json

    from soccer_stats import espn_players as ep
    from soccer_stats.publish import _clean

    res = ep.fields(out_dir=Path(args.out) if args.out else None)
    for line in ep.summary_lines(res):
        print(line)
    for lg, by in res["leagues"].items():
        for season, r in by.items():
            ex = next((m["example"] for m in r.get("matches", []) if m.get("example")), None)
            if ex:
                print(f"ESPN_PLAYER_EXAMPLE {lg} {season} " + json.dumps(ex, default=str)[:600])
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def cmd_espn_b(args: argparse.Namespace) -> None:
    """ESPN as an Understat fallback, part 2 (owner-approved full E0 pull, 26 Nov; free):
    every E0 match 2021/22-2025/26 from ESPN, mapped to Understat by name, and B-espn
    (shots and goals, no xG) beside B and season goals on the same starter rows."""
    import json

    from soccer_stats import espn_players as ep
    from soccer_stats import player_backtest as pb
    from soccer_stats import player_goal_lab as gl
    from soccer_stats import player_goals as pg
    from soccer_stats.factors import build_features
    from soccer_stats.lab.harness import Holdout
    from soccer_stats.models.player_goals import FIT_OPTIONS
    from soccer_stats.player_data import load_appearances
    from soccer_stats.publish import _clean

    lg = args.league
    years = range(2021, 2026)
    espn, cover = ep.pull(lg, seasons=tuple(years))
    print(f"ESPN {lg}: {len(espn)} appearance rows; coverage {cover}")
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        espn.to_csv(Path(args.out) / f"espn_{lg}.csv.gz", index=False)
    apps, missing = load_appearances(lg, years, max_new=0)
    print(f"Understat {lg}: {len(apps)} appearances ({missing} match files not held)")
    matches, err = with_xg(load_matches([lg], years))
    preds = backtest.walk_forward(
        matches,
        start="2022-07-01",
        model_factory=functools.partial(
            DixonColes, xg_weight=0.7 if not err else 0.0, options=FIT_OPTIONS
        ),
    )
    lo, hi = pd.Timestamp("2023-07-01", tz="UTC"), pg.FORWARD_START
    fu = gl.extra_features(pg.goal_features(build_features(apps, pb.match_info(preds, apps))))
    fu = fu[fu["kickoff"] < hi].reset_index(drop=True)
    p_b = gl.predict(fu, "B", lo, hi, Holdout(hi))
    fe = ep.b_espn_predict(espn, preds, lo, hi, Holdout(hi))
    fu = fu.assign(p_B=p_b)
    mp = ep.map_to_understat(fe, fu)
    starters_e = fe[fe["started"]]
    mapped = mp.merge(
        fe[["match_id", "player_id", "started", "goals", "p_B_espn"]], on=["match_id", "player_id"]
    )
    mapped = mapped.merge(
        fu[["match_id", "player_id", "season", "p_B", "season_avg_goals"]].rename(
            columns={"player_id": "us_player_id"}
        ),
        on=["match_id", "us_player_id"],
    )
    agree = float((mapped["goals"] == mapped["us_goals"]).mean()) if len(mapped) else None
    rows = mapped[mapped["started"] & mapped["us_started"]].dropna(subset=["p_B", "p_B_espn"])
    rows = rows.assign(
        scored=(rows["us_goals"] > 0).astype(int),
        bench_goals=1 - np.exp(-rows["season_avg_goals"].clip(lower=1e-4)),
    )
    out = {
        "league": lg,
        "coverage": cover,
        "espn_rows": len(espn),
        "minutes_known": round(float(espn["minutes_known"].mean()), 4) if len(espn) else None,
        "understat_matches_joined": int(
            espn.loc[~espn["match_id"].astype(str).str.startswith("fd:"), "match_id"].nunique()
        ),
        "starters_mapped_share": round(len(mapped[mapped["started"]]) / max(len(starters_e), 1), 4),
        "goals_agree_mapped": round(agree, 4) if agree is not None else None,
        "compare": ep.b_espn_compare(rows),
    }
    for k, v in out.items():
        if k != "coverage":
            print(f"ESPN-B {lg} {k}: {v}")
    print("ESPN_B_JSON " + json.dumps(_clean(out), default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def cmd_espn_b_check(args: argparse.Namespace) -> None:
    """The §16 amendment's check (26 Nov): B-espn vs B on one league's rescued 2025/26
    development rows (`--judged`, judged_<L>.csv.gz). ESPN and the match model use
    2021/22-2025/26 only; nothing from 2026/27 is pulled, fitted or scored."""
    import json

    from soccer_stats import espn_players as ep
    from soccer_stats.lab.harness import Holdout
    from soccer_stats.models.player_goals import FIT_OPTIONS
    from soccer_stats.publish import _clean

    lg = args.league
    years = range(2021, 2026)
    end = pd.Timestamp("2026-07-01", tz="UTC")  # 2025/26 ends; 2026/27 never enters
    judged = pd.read_csv(args.judged, dtype={"match_id": str, "player_id": str})
    print(f"Rescued {lg}: {len(judged)} rows in {args.judged}")
    espn, cover = ep.pull(lg, seasons=tuple(years))
    print(f"ESPN {lg}: {len(espn)} appearance rows")
    matches, err = with_xg(load_matches([lg], years))
    # xG per season, as the live model loads it (publish.league_fixtures): weight 0.7 when any
    # match has xG; a season without xG costs only its own matches (lead, 26 Nov: the first I1
    # run dropped xG for every season because one season had none).
    weight = ep.match_xg_weight(matches)
    print(f"Match model xG weight {lg}: {weight} (xG on {matches['home_xg'].notna().mean():.1%} "
          f"of matches; {err or 'no load errors'})")  # fmt: skip
    preds = backtest.walk_forward(
        matches,
        start="2022-07-01",
        model_factory=functools.partial(DixonColes, xg_weight=weight, options=FIT_OPTIONS),
    )
    fe = ep.b_espn_predict(espn, preds, pd.Timestamp("2025-07-01", tz="UTC"), end, Holdout(end))
    rows, counts = ep.check_rows(fe, judged, lg)
    res = {
        "league": lg,
        **ep.check_verdict(rows, counts),
        "xg_weight": weight,
        "xg_error": err or None,
    }
    res["coverage"] = {k: v for k, v in cover.items() if k != "requests"}
    print(f"ESPN-B CHECK {lg}: " + ", ".join(f"{k} {v}" for k, v in res.items() if k != "coverage"))
    print("ESPN_B_CHECK_JSON " + json.dumps(_clean(res), default=str))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        rows.assign(model_source=ep.MODEL_SOURCE, feature_source=ep.FEATURE_SOURCE).to_csv(
            Path(args.out) / f"check_{lg}.csv.gz", index=False
        )
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def cmd_xg_weight(args: argparse.Namespace) -> None:
    """Load-only (lead, 26 Nov): the match model's xG weight and xG share for one league on the
    B-espn checks' seasons (2021/22-2025/26), as `espn-b`/`espn-b-check` load them. No scoring."""
    from soccer_stats import espn_players as ep

    matches, err = with_xg(load_matches([args.league], range(2021, 2026)))
    weight = ep.match_xg_weight(matches)
    share = matches["home_xg"].notna().groupby(matches["season"]).mean().round(3).to_dict()
    print(f"XG_WEIGHT {args.league}: weight {weight}, xG on "
          f"{matches['home_xg'].notna().mean():.1%} of {len(matches)} matches, by season {share}; "
          f"load errors: {err or 'none'}")  # fmt: skip


def cmd_goalscorer_backfill(args: argparse.Namespace) -> None:
    """Priced goalscorer test (docs/player_props.md §16): historical anytime-goalscorer prices
    at the entry and close for the dev (2025/26), forward (2026/27 from 10 Oct) or gaps (what
    the live log lacks since 1 Nov) design."""
    import json

    from soccer_stats import player_goal_backfill as gb
    from soccer_stats import player_goal_live as live
    from soccer_stats.publish import _clean

    live_calls = None
    if args.design == "gaps":
        if not args.live_calls:
            raise SystemExit("--design gaps needs --live-calls (data-log's odds_log copy)")
        live_calls = live.load_calls(Path(args.live_calls))
        if not live_calls:  # an empty record would make every snapshot since 1 Nov a gap
            raise SystemExit("--design gaps: no live goalscorer calls found; nothing bought")
        print(f"Live goalscorer call record: {len(live_calls)} calls")
    res = gb.run(args.design, args.cap, minutes=args.minutes or None, live_calls=live_calls)
    for line in res["log"][-15:]:
        print(f"  {line}")
    for line in gb.summary_lines(res):
        print(line)
    body = json.dumps(_clean({k: v for k, v in res.items() if k != "log"}), default=str)
    print("GOALSCORER_BACKFILL_JSON " + body)
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def cmd_espn_seed(args: argparse.Namespace) -> None:
    """The ESPN appearance cache for the goalscorer paper track's B-espn (§16 amendment,
    27 Nov): every settled football-data match of one league from 2021/22 (free, resumable)."""
    import json

    from soccer_stats import espn_players as ep
    from soccer_stats.data import current_season
    from soccer_stats.publish import _clean

    years = range(2021, current_season() + 1)
    if args.seed_dir:  # the league's seed shard in, best copy of each file wins
        got = ep.merge_dirs(args.seed_dir, ep.cache_dir(args.league).parent, [args.league])
        print(f"ESPN seed {args.league}: from the seed shard {json.dumps(got)}")
    refetch = [c.strip() for c in (args.refetch or "").split(",") if c.strip()]
    if refetch:
        print(f"ESPN seed {args.league}: refetching not-found matches of {refetch}")
    res = ep.fill_cache(args.league, years, seconds=args.minutes * 60, refetch=refetch)
    _rows, counts = ep.load_cache(args.league, years)
    print(f"ESPN seed {args.league}: {json.dumps(_clean(res), default=str)}")
    for season, c in sorted(counts.items()):
        print(f"  {args.league} {season}: {c['matches']} matches held, {c['not_found']} not found")
    if res.get("left"):
        print(f"  {res['left']} matches left for the next run (time budget)")
    for season, clubs in ep.not_found_clubs(args.league, years).items():
        print(f"  {args.league} {season} not found, by club: {clubs}")
    unmapped = ep.unmapped_board_names(args.league, years)
    if unmapped:
        print(f"  {args.league} ESPN names on not-found days that map to no club: {unmapped}")
    if args.seed_dir:  # and back out, for the shard's save
        got = ep.merge_dirs(ep.cache_dir(args.league).parent, args.seed_dir, [args.league])
        print(f"ESPN seed {args.league}: to the seed shard {json.dumps(got)}")


def cmd_espn_diagnose(args: argparse.Namespace) -> None:
    """Why the ESPN cache's not-found matches are missing (free, reads only): each marker's
    nearby scoreboard events and whether the summary had player rows."""
    import json

    from soccer_stats import espn_players as ep

    years = [int(y) for y in args.seasons.split(",") if y.strip()]
    res = ep.diagnose(args.league, years, seconds=args.minutes * 60)
    print(
        f"ESPN diagnose {args.league}: {res['markers']} not-found markers, causes {res['causes']}"
    )
    for s, c in res["by_season"].items():
        print(f"  {args.league} {s}: {c}")
    for r in res["rows"]:
        ev = "; ".join(
            f"{e['id']} {e['espn_home']} v {e['espn_away']} ({e['offset_days']:+} d, {e['status']})"
            for e in r.get("events", [])
            if e.get("offset_days") is not None
        )
        print(
            f"  {r['season']} {r['kickoff'][:16]} {r['home']} v {r['away']}: {r['cause']}"
            + (f", players {r.get('summary_players')}" if "summary_players" in r else "")
            + (f" | {ev}" if ev else "")
        )
    print("ESPN_DIAGNOSE_JSON " + json.dumps({k: v for k, v in res.items() if k != "rows"}))


def cmd_espn_merge(args: argparse.Namespace) -> None:
    """Fold the ESPN seed shards into the appearance cache, file by file (the better copy of
    each match file wins; publish.yml, after raw-data)."""
    import json

    from soccer_stats import espn_players as ep

    print(f"ESPN merge {args.src} -> {args.dst}: {json.dumps(ep.merge_dirs(args.src, args.dst))}")


def cmd_shots_gate_a(args: argparse.Namespace) -> None:
    """§17 gate (a) (docs/player_props.md): the best US book's markup on E0 2025/26 starters'
    shot lines at entry, from the bought shots17 bodies and ESPN's appearances (free)."""
    import json

    from soccer_stats import espn_players as ep
    from soccer_stats import player_shots_priced as sp
    from soccer_stats.publish import _clean

    pr = sp.price_rows()
    print(f"Shots price rows: {len(pr)} ({pr['event_id'].nunique()} events)")
    apps, cover = ep.pull("E0", seasons=(2025,), understat_ids=lambda lg, s: {})
    print(f"ESPN E0 2025/26: {json.dumps(_clean(cover), default=str)}")
    j, counts = sp.join(apps, pr)
    res = {"counts": counts, "espn": cover}
    res["gate"] = sp.gate_a(j) if len(j) else None
    for line in sp.summary_lines(res):
        print(line)
    print("SHOTS_GATE_A_JSON " + json.dumps(_clean(res), default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(res), indent=1, default=str))


def cmd_goalscorer_dev(args: argparse.Namespace) -> None:
    """Priced goalscorer test, step 3 (docs/player_props.md §16): one league's 2025/26
    starters with B's walk-forward chance joined to the cached prices; volume per T only."""
    import json

    from soccer_stats import player_goal_lab as gl
    from soccer_stats import player_goal_priced as gp
    from soccer_stats.lab.harness import Holdout

    feats = _goal_league_feats(args.league, "")
    rows = gl.scored_rows(
        feats,
        args.league,
        pd.Timestamp("2025-07-01", tz="UTC"),
        gl.FORWARD_START,
        Holdout(gl.FORWARD_START),
        ("2526",),
    )
    pr = gp.price_rows(args.league)
    j, counts = gp.join(rows, pr)
    vol = gp.t_volume(j)
    print(f"{args.league} 2025/26: {len(rows)} scored appearances; prices for "
          f"{pr['event_id'].nunique() if len(pr) else 0} events")  # fmt: skip
    print(f"{args.league} join: " + json.dumps(counts))
    print(f"{args.league} volume (no result read): " + json.dumps(vol))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        j.to_csv(args.out, index=False)


def cmd_goalscorer_dev_pool(args: argparse.Namespace) -> None:
    """Pool the five leagues' development rows: T by the volume rule, then development-only
    descriptive numbers at that T (docs/player_props.md §16)."""
    import json

    from soccer_stats import player_goal_priced as gp
    from soccer_stats.publish import _clean

    files = sorted(Path(args.dir).rglob("judged_*.csv.gz"))
    j = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    print(f"Development rows: {len(j)} from {len(files)} files")
    vol = gp.t_volume(j)
    print("Volume by T (pooled, no result read): " + json.dumps(vol))
    print(f"T = {vol['T']} ({vol['rule']})")
    # §16 (1 Nov 2026): the five entry-price bands are the development rule bets' odds
    # quintiles at T (no result, no CLV); the fixed copy is gp.PRICE_BAND_EDGES.
    dev_edges = gp.band_edges(j, vol["T"]) if len(j) else []
    edges = list(gp.PRICE_BAND_EDGES) if gp.PRICE_BAND_EDGES else dev_edges
    print(f"Price-band edges (development rule bets' odds quintiles at T): {dev_edges}; "
          f"used: {edges}")  # fmt: skip
    out = {
        "volume": vol,
        "T": vol["T"],
        "band_edges_dev": dev_edges,
        "band_edges": edges,
        "describe": gp.describe(j, vol["T"], edges=edges) if len(j) else {},
    }
    if len(j):
        out["by_league"] = {
            lg: {"volume": gp.t_volume(g), "describe": gp.describe(g, vol["T"], edges=edges)}
            for lg, g in j.groupby("league")
        }
    print(
        "Development, descriptive only (cannot change §16): " + json.dumps(_clean(out["describe"]))
    )
    for lg, d in (out.get("by_league") or {}).items():
        print(f"Development {lg}: " + json.dumps(_clean(d["describe"])))
    print("GOALSCORER_DEV_JSON " + json.dumps(_clean(out), default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))


def cmd_log_goalscorer(args: argparse.Namespace) -> None:
    """Append a publish run's live goalscorer rows and calls to data-log (§16 step 2)."""
    from soccer_stats import player_goal_live

    rows, calls = player_goal_live.log(Path(args.pending), Path(args.log_dir))
    print(f"Goalscorer log: {rows} rows and {calls} calls appended")


def cmd_goalscorer_paper(args: argparse.Namespace) -> None:
    """The goalscorer paper track (player_goal_paper) on a data-log checkout: decide, close
    and settle, then print every decision. The paper step runs it inside `paper`; this is
    the dry run on a copy (odds-check.yml task=goalscorer-paper)."""
    import time

    from soccer_stats import player_goal_paper as pgp

    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    t0 = time.monotonic()
    res = pgp.run(Path(args.log_dir), now)
    print(pgp.summary_line(res) + f" ({time.monotonic() - t0:.0f} s)")
    for lg, c in res["counts"].items():
        print(f"  {lg}: {c}")
    for r in pgp.load_checked(Path(args.log_dir)).values():
        print(
            f"  decided {r['league']} {r['home']} v {r['away']} ({r['kickoff'][:16]}): "
            f"bets {r.get('bets')}, starters {r.get('starters_matched')}/{r.get('starters')}, "
            f"priced {r.get('priced_matched')}/{r.get('priced_names')}, "
            f"chances {r.get('chances')}, features through {r.get('features_through')}"
            + (f", {r['why']}" if r.get("why") else "")
        )
    for t in sorted(res["trades"], key=lambda t: t["opened_at"]):
        print(
            f"  {t['strategy']} {t['home']} v {t['away']}: {t['player']} @ {t['odds']} "
            f"({t['book']}), B {t['model_p']:.3f}, edge {t['edge']:+.1%}, {t['status']}"
            + (f", CLV {t['clv_best']:+.1%}" if t.get("clv_best") is not None else "")
            + (" [backcast]" if t.get("backcast") else "")
        )


def cmd_goalscorer_pilot(args: argparse.Namespace) -> None:
    """Stage 0 (live) and the 5-match pilot for anytime goalscorer odds, within --cap."""
    import json

    from soccer_stats import player_goal_odds as go
    from soccer_stats.publish import _clean

    events = go.pilot_events(args.league)
    print(f"Pilot matches (cached FanDuel closes): {len(events)}")
    for e in events:
        print(f"  {e['kickoff']:%Y-%m-%d %H:%M} {e['home']} v {e['away']} (close {e['requested']})")
    if len(events) < 5:
        print("WARNING: fewer than the 5 pre-registered pilot matches are cached.")
    # Free part first, so a broken pipeline spends nothing.
    apps, gp = _goal_predictions(
        args.league,
        "goalscorer pilot: the 2025/26 stage-1 chances (pre-registered in "
        "docs/player_props.md, reported on every weekly run) for the 5 pilot matches",
    )
    res = go.run_calls(args.cap, events, args.league)
    print(f"\n=== Calls (cap {args.cap}) ===")
    for line in res["log"]:
        print("  " + line)
    print(f"Credits spent: {res['spent']} (left on the shared key: {res['left']})")
    print(f"Books found live: {res.get('books_found_live')}")
    print(f"Books requested for the pilot: {res.get('books_requested')}")
    live_books = [r for x in res["live"] for r in go.book_summary(x["prices"])]
    for x in res["live"]:
        print(f"  live {x['event']}: {go.book_summary(x['prices']) or 'no goalscorer prices'}")
    allp = (
        pd.concat([x["prices"] for x in res["pilot"]], ignore_index=True)
        if res["pilot"]
        else pd.DataFrame(columns=["event_id", "book", "player", "yes", "no"])
    )
    # Paid data first, to the log and the JSON, before anything that could fail.
    for x in res["pilot"]:
        print(f"  pilot {x['home']} v {x['away']}: {len(x['prices'])} prices")
        for r in x["prices"].itertuples(index=False):
            print(f"    {r.book:>14} {r.player:<28} yes {r.yes} no {r.no}")
    raw = {
        "spent": res["spent"],
        "left": res["left"],
        "log": res["log"],
        "books_found_live": res.get("books_found_live"),
        "books_requested": res.get("books_requested"),
        "live_prices": [
            {"event": x["event"], "prices": x["prices"].to_dict("records")} for x in res["live"]
        ],
        "pilot_prices": [
            {
                "event": f"{x['home']} v {x['away']}",
                "kickoff": str(x["kickoff"]),
                "prices": x["prices"].to_dict("records"),
            }
            for x in res["pilot"]
        ],
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).with_name("goalscorer_prices.json").write_text(
            json.dumps(_clean(raw), indent=1)
        )
    books = go.book_summary(allp)
    print("Pilot books: " + json.dumps(books))
    known = set(apps["team"])
    m = go.match_players(res["pilot"], apps, gp, known)
    ev = go.evaluate(m)
    print("Pilot measures (starters, best price): " + json.dumps(ev, default=str))
    v = go.verdict(books, ev)
    print("Verdict (pre-registered rules, docs/player_props.md §5): " + json.dumps(v))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(
                _clean(
                    {
                        "spent": res["spent"],
                        "left": res["left"],
                        "log": res["log"],
                        "books_found_live": res.get("books_found_live"),
                        "books_requested": res.get("books_requested"),
                        "live_books": live_books,
                        "live_prices": [
                            {"event": x["event"], "prices": x["prices"].to_dict("records")}
                            for x in res["live"]
                        ],
                        "pilot_books": books,
                        "pilot_events": [{k: str(v) for k, v in e.items()} for e in events],
                        "measures": ev,
                        "verdict": v,
                        "lines": m.astype(str).to_dict("records") if not m.empty else [],
                    }
                ),
                indent=1,
            )
        )


def cmd_player_lab(args: argparse.Namespace) -> None:
    """Player shot lines through the lab's metrics, development seasons only."""
    import json

    from soccer_stats import player_lab as pl

    res = pl.run(pl.load_lines(args.lines))
    if args.players_json:
        res["backtest_dev"] = pl.backtest_dev_summary(
            json.loads(Path(args.players_json).read_text())
        )
    for name, st in res["strategies"].items():
        for mk, x in st.items() if isinstance(st, dict) and "fair_market" in st else []:
            b, bl = x.get("bets") or {}, x.get("blend") or {}
            print(
                f"{name:>13} {mk:>19}: {x.get('rows')} lines, log loss {x.get('log_loss')} vs "
                f"{x.get('market_log_loss')}, blend c {bl.get('c')} {bl.get('c_range')}, "
                f"{b.get('bets')} bets, CLV {b.get('clv')} {b.get('clv_range')}, "
                f"ROI {b.get('roi')} {b.get('roi_range')}, passes {x.get('passes')}"
            )
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=str))


def cmd_player_segments(args: argparse.Namespace) -> None:
    import json

    from soccer_stats import player_segments as ps

    lines = ps.load_lines(args.lines)
    a, b = args.train, args.test
    results = []
    for train, test in ((a, b), (b, a)):  # the reverse split is the robustness check
        res = ps.out_of_sample(lines, train, test, min_bets=args.min_bets)
        print(ps.format_report(res) + "\n")
        results.append(res)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, default=str))


def _fmt(v, kind="num"):
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v:+.1%}"
    if kind == "usd":
        return f"${v:+,.2f}"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _print_report(out: dict) -> None:
    s = out["summary"]
    print(f"\n=== DraftKings backtest, {out['seasons']}, edge >= {out['threshold']:.0%} ===")
    print(f"Trades: {s.get('trades', 0)} ({s.get('settled', 0)} settled, {s.get('void', 0)} void)")
    if s.get("settled"):
        ci = s.get("roi_ci95")
        print(
            f"Staked ${s['staked']:,.0f}, profit {_fmt(s['profit'], 'usd')}, ROI "
            f"{_fmt(s['roi'], 'pct')} (se {s['roi_se'] or 0:.1%}"
            + (f", 95% interval {ci[0]:+.1%} to {ci[1]:+.1%})" if ci else ")")
        )
        print(
            f"Win rate {s['win_rate']:.1%} vs break-even {s['breakeven']:.1%}; "
            f"average claimed edge {s['avg_edge']:+.1%}"
        )
        print(
            f"Closing line value: DraftKings {_fmt(s.get('clv_dk'), 'pct')} "
            f"(beat close {s.get('beat_close_dk') or 0:.0%}), "
            f"Pinnacle {_fmt(s.get('clv_pinnacle'), 'pct')}"
        )
        print(f"Max drawdown ${s['max_drawdown']:,.2f}")
        c = out["summary_capped"]
        if c.get("settled"):
            print(f"With a 6.0 odds cap: {c['trades']} trades, ROI {_fmt(c['roi'], 'pct')}")
    ll = out.get("log_loss") or {}
    if ll:
        print(
            f"Log loss on {ll['matches']} matches: model {ll['model']:.4f}, "
            f"DraftKings {ll['draftkings']:.4f}"
        )
    for key, rows in out["breakdowns"].items():
        if not rows:
            continue
        print(f"\nBy {key.replace('_', ' ')}:")
        for r in rows:
            print(
                f"  {r['group']:>12}: {r['trades']:>4} trades, ROI {_fmt(r.get('roi'), 'pct')}, "
                f"CLV {_fmt(r.get('clv_dk'), 'pct')}"
            )
    print("\nThreshold sweep (trades / ROI / CLV vs DraftKings close):")
    for r in out["sweep"]:
        cap = f"cap {r['max_odds']:g}" if r["max_odds"] else "no cap"
        print(
            f"  {r['threshold']:>4.0%} {cap:>7}: {r['trades']:>4} / {_fmt(r.get('roi'), 'pct')} "
            f"/ {_fmt(r.get('clv_dk'), 'pct')}"
        )


def _pct(v) -> str:
    return "–" if v is None else f"{v:.1%}"


def _print_strategies(out: dict) -> None:
    print(f"\nLooks with a DraftKings over/under 2.5 price: {_pct(out.get('totals_priced'))}")
    ll = out.get("log_loss") or {}
    for key, name in (("h2h", "Home/draw/away"), ("totals", "Over/under 2.5")):
        x = ll if key == "h2h" else ll.get("totals") or {}
        if x.get("blend_matches"):
            print(
                f"{name} log loss on {x['blend_matches']} matches: model "
                f"{x['model_on_blend']:.4f}, blend {x['blend']:.4f}, "
                f"DraftKings close {x['draftkings_on_blend']:.4f}"
            )
    blend = out.get("blend") or {}
    for g, fits in blend.get("fits", {}).items():
        if fits:
            print(f"Blend fits ({g}): {len(fits)}, latest {fits[-1]}")
    for g, f in blend.get("live", {}).items():
        print(f"Live blend ({g}): {f}")
    for name, st in out.get("strategies", {}).items():
        print(f"\nStrategy {name}: {st['label']}")
        print("  edge   cap   bets     ROI        95% range  CLV DK  avg p    won")
        for r in st["sweep"]:
            ci = r.get("roi_ci95")
            rng = f"{ci[0]:+.0%} to {ci[1]:+.0%}" if ci else "-"
            cap = f"{r['max_odds']:g}" if r["max_odds"] else "none"
            print(
                f"  {r['threshold']:>4.0%} {cap:>5} {r['trades']:>5} "
                f"{_fmt(r.get('roi'), 'pct'):>7} {rng:>16} {_fmt(r.get('clv_dk'), 'pct'):>7} "
                f"{_pct(r.get('avg_p')):>6} {_pct(r.get('win_rate')):>6}"
            )


def cmd_match_markets(args: argparse.Namespace) -> None:
    """Asian handicap, O/U 2.5 and 1X2 against Pinnacle (football-data), out of sample."""
    import json

    from soccer_stats import match_markets as mm
    from soccer_stats.data import download, season_code
    from soccer_stats.publish import _clean

    years = _years(args.seasons)
    matches = load_matches([args.league], range(years[0] - args.burn_in, years[-1] + 1))
    matches, err = with_xg(matches)
    has_xg = matches["home_xg"].notna().any()
    print(err or f"xG attached to {matches['home_xg'].notna().mean():.0%} of matches")
    weight = args.xg_weight if has_xg else 0.0
    preds = backtest.walk_forward(
        matches,
        start=f"{years[0]}-07-01",
        model_factory=functools.partial(DixonColes, xg_weight=weight),
        keep_matrix=True,
    )
    print(f"{len(preds)} out-of-sample predictions (xg_weight {weight})")
    frames = []
    for y in years:
        raw = pd.read_csv(download(args.league, y), encoding="latin-1", on_bad_lines="skip")
        frames.append(mm.load_prices(raw, season=season_code(y)))
    joined = mm.join(preds, pd.concat(frames, ignore_index=True))
    if has_xg:
        feats = mm.xg_features(matches)
        feats["date"] = pd.to_datetime(feats["date"]).dt.normalize()
        joined = joined.merge(feats, on=["date", "home", "away"], how="left")
    print(f"{len(joined)} predictions matched to football-data prices")
    out = mm.run(joined)
    print("\nPrice check (rows blanked as implausible):")
    print(pd.DataFrame(out["price_check"]).round(4).to_string(index=False))
    for g in mm.GROUPS:
        _print_market(g, out[g])
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(_clean(out), indent=1, default=str))
        print(f"\nJSON written to {args.json}")


def _rng(ci) -> str:
    return f"{ci[0]:+.1%} to {ci[1]:+.1%}" if ci else "-"


def _rng4(ci) -> str:
    return f"{ci[0]:+.4f} to {ci[1]:+.4f}" if ci else "-"


def _print_market(group: str, r: dict) -> None:
    print(f"\n==================== {group} ====================")
    print(f"Matches priced: close {r['matches_close']}, early {r['matches_early']}")
    if "ah_line_moved" in r:
        print(
            f"AH line moved early -> close: {r['ah_line_moved']:.1%}; "
            f"matches with a push or half stake: {r['ah_push_share']:.1%}"
        )
    for key in ("log_loss", "log_loss_early_pinnacle"):
        if r.get(key):
            print(
                f"{key}: "
                + ", ".join(
                    f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                    for k, v in r[key].items()
                )
            )
    for k, f in (r.get("fits") or {}).items():
        print(f"{k}: {f['refits']} refits, model weight c range {f['c_range']}, last {f['last']}")
    print(f"Fit on every match (live): {r.get('live')}")
    for k, sig in (r.get("signals") or {}).items():
        d = sig["loss_diff_vs_blend"]
        print(
            f"{k} {sig['features']}: log loss vs blend "
            f"{d.get('diff', float('nan')):+.4f} (95% {_rng4(d.get('ci95'))}) "
            f"on {d['matches']} matches (negative = signal helps)"
        )
    print("source          strategy   edge  bets     ROI        95% range      CLV       CLV range")
    for s in r.get("sweep", []):
        if not s["bets"]:
            print(f"{s['source']:<15} {s['strategy']:<9} {s['threshold']:>4.0%} {0:>5}")
            continue
        clv = f"{s['clv']:+.1%}" if s.get("clv") is not None else "-"
        print(
            f"{s['source']:<15} {s['strategy']:<9} {s['threshold']:>4.0%} {s['bets']:>5} "
            f"{s['roi']:>+7.1%} {_rng(s['roi_ci95']):>18} {clv:>7} {_rng(s.get('clv_ci95')):>18}"
        )
    if r.get("by_season"):
        print("By season, Pinnacle early, 12% edge:")
        for s in r["by_season"]:
            clv = f"{s['clv']:+.1%}" if s.get("clv") is not None else "-"
            print(f"  {s['strategy']:<9} {s['season']} {s['bets']:>4} {s['roi']:>+7.1%} CLV {clv}")


def main(argv: list[str] | None = None) -> None:
    pd.set_option("display.width", 120)
    parser = argparse.ArgumentParser(prog="soccer-stats")
    sub = parser.add_subparsers(required=True)

    bt = sub.add_parser("backtest", help="walk-forward backtest against Pinnacle odds")
    bt.add_argument("--league", nargs="+", default=["E0"])
    bt.add_argument("--seasons", default="2019-2024", help="start years, e.g. 2019-2024")
    bt.add_argument("--burn-in", type=int, default=2, help="seasons of training before predicting")
    bt.add_argument("--start", help="first prediction date (overrides --burn-in)")
    bt.add_argument("--lookback", type=int, default=730, help="training window in days")
    bt.add_argument("--min-edge", type=float, default=0.03)
    bt.add_argument("--xg", action="store_true", help="load Understat xG (implied by --xg-weight)")
    bt.add_argument(
        "--xg-weight",
        type=float,
        nargs="+",
        default=[0.0],
        help="weight on xG vs goals; pass several to compare, e.g. 0 0.5 0.7 1",
    )
    bt.add_argument("--out", help="CSV path for predictions")
    bt.set_defaults(func=cmd_backtest)

    pub = sub.add_parser("publish", help="build the phone web app into a folder")
    pub.add_argument("--out", default="_site")
    pub.add_argument("--league", default="E0")
    pub.set_defaults(func=cmd_publish)

    log = sub.add_parser("log-news", help="append team-news changes to a history folder")
    log.add_argument("--snapshot", default="_site/news_snapshot.json")
    log.add_argument("--log-dir", required=True)
    log.set_defaults(func=cmd_log_news)

    lo = sub.add_parser("log-odds", help="append the build's DraftKings prices to odds_log/")
    lo.add_argument("--site", default="_site", help="folder written by publish")
    lo.add_argument("--log-dir", required=True, help="data-log checkout")
    lo.add_argument("--league", default="E0")
    lo.set_defaults(func=cmd_log_odds)

    up = sub.add_parser("understat-probe", help="Understat endpoints and the cached xG files")
    up.set_defaults(func=cmd_understat_probe)

    ub = sub.add_parser("understat-backfill", help="Understat seasons into the good-copy cache")
    ub.add_argument("--leagues", default="", help="comma-separated codes (blank = the five)")
    ub.add_argument("--seasons", default="2017-2026", help="start years, e.g. 2017-2023")
    ub.set_defaults(func=cmd_understat_backfill)

    uw = sub.add_parser(
        "understat-wayback", help="missing Understat seasons in the Wayback Machine"
    )
    uw.add_argument("--leagues", default="", help="comma-separated codes (blank = every wanted)")
    uw.add_argument("--seasons", default="", help="start years, e.g. 2017-2023 (blank = wanted)")
    uw.add_argument("--out", default="", help="folder for the decoded captures (never xg-good)")
    uw.add_argument("--minutes", type=float, default=40, help="time budget")
    uw.add_argument(
        "--mode",
        choices=["probe", "compare", "load", "goals"],
        default="probe",
        help="probe, compare (vs held files), load, or goals (loaded vs football-data)",
    )
    uw.set_defaults(func=cmd_understat_wayback)

    ur = sub.add_parser("understat-repair", help="good Understat files from an older raw cache")
    ur.add_argument("--old", required=True, help="older raw-data folder")
    ur.add_argument("--raw", default="data/raw", help="the current raw folder")
    ur.set_defaults(func=cmd_understat_repair)

    ep = sub.add_parser("espn-probe", help="ESPN league slugs, team names and summary shape")
    ep.add_argument("--leagues", default="", help="comma-separated codes (blank = every slug)")
    ep.add_argument("--back", type=int, default=7, help="days of past scoreboards to read")
    ep.set_defaults(func=cmd_espn_probe)

    ltn = sub.add_parser("log-team-news", help="append the build's ESPN team news to team_news/")
    ltn.add_argument("--site", default="_site", help="folder written by publish")
    ltn.add_argument("--log-dir", required=True, help="data-log checkout")
    ltn.set_defaults(func=cmd_log_team_news)

    ltt = sub.add_parser("log-team-totals", help="append team-total rows and calls to odds_log/")
    ltt.add_argument("--pending", required=True, help="folder publish wrote rows/calls to")
    ltt.add_argument("--log-dir", required=True, help="data-log checkout")
    ltt.set_defaults(func=cmd_log_team_totals)

    lco = sub.add_parser("log-corners", help="append Pinnacle team-corner rows and calls")
    lco.add_argument("--pending", required=True, help="folder publish wrote rows/calls to")
    lco.add_argument("--log-dir", required=True, help="data-log checkout")
    lco.set_defaults(func=cmd_log_corners)

    lip = sub.add_parser(
        "log-inplay", help="half-time in-play h2h snapshots (inplay.yml; 1 credit a league)"
    )
    lip.add_argument("--log-dir", required=True, help="data-log's odds_log files (read)")
    lip.add_argument("--pending", required=True, help="folder for the new rows and calls")
    lip.set_defaults(func=cmd_log_inplay)

    lie = sub.add_parser(
        "log-inplay-events",
        help="free events lists of the odds-only in-play competitions (0 credits)",
    )
    lie.add_argument("--log-dir", required=True, help="data-log's odds_log folder (read, append)")
    lie.set_defaults(func=cmd_log_inplay_events)

    eco = sub.add_parser("estimate-corners", help="credits to log team corners (no key)")
    eco.add_argument("--months", default="2026-10,2026-11,2026-12", help="YYYY-MM,YYYY-MM")
    eco.add_argument(
        "--extra-leagues",
        default="",
        help="leagues outside the live corner test to price, e.g. E2,E3",
    )
    eco.set_defaults(func=cmd_estimate_corners)

    ecu = sub.add_parser(
        "estimate-cups", help="cost of the UEFA cups on ESPN's calendar (no key, 0 credits)"
    )
    ecu.add_argument("--seasons", default="2024,2025", help="start years, e.g. 2024,2025")
    ecu.add_argument("--every-day", action="store_true", help="ask ESPN for every day")
    ecu.add_argument("--no-teams", action="store_true", help="skip football-data coverage")
    ecu.add_argument("--json", help="write the full result (calendars included) here")
    ecu.set_defaults(func=cmd_estimate_cups)

    ccn = sub.add_parser(
        "cup-corners",
        help="cross-league team-corner model for the UEFA cups: coverage, walk-forward "
        "evaluation and cost (no key, 0 credits, prints only)",
    )
    ccn.add_argument(
        "--coverage-only", action="store_true", help="counts and the cost estimate only"
    )
    ccn.add_argument("--workers", type=int, default=6, help="parallel ESPN summary requests")
    ccn.add_argument("--json", help="write the result here")
    ccn.set_defaults(func=cmd_cup_corners)

    bco = sub.add_parser(
        "backfill-cup-odds",
        help="a UEFA cup's historical Pinnacle/DraftKings closes (capped; --cap 0 = dry run)",
    )
    bco.add_argument("--cup", default="UCL", choices=["UCL", "UEL", "UECL"])
    bco.add_argument("--seasons", default="2024,2025", help="start years, e.g. 2024,2025")
    bco.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = dry run)")
    bco.add_argument("--state", help="folder with data-log's closes and call record (skip held)")
    bco.add_argument("--pending", help="write this run's new rows and calls here")
    bco.add_argument("--json", help="write the full result here")
    bco.add_argument("--no-retry", action="store_true", help="never ask a previous snapshot")
    bco.set_defaults(func=cmd_backfill_cup_odds)

    lcu = sub.add_parser("log-cup-odds", help="append cup closes and calls to odds_history/")
    lcu.add_argument("--cup", default="UCL", choices=["UCL", "UEL", "UECL"])
    lcu.add_argument("--pending", required=True, help="a backfill-cup-odds --pending folder")
    lcu.add_argument("--log-dir", required=True, help="data-log checkout")
    lcu.set_defaults(func=cmd_log_cup_odds)

    ttr = sub.add_parser("team-totals-report", help="team-total CLV vs FanDuel's close (no key)")
    ttr.add_argument("--log-dir", required=True, help="data-log checkout")
    ttr.add_argument("--min-matches", type=int, default=50)
    ttr.add_argument("--after", default="", help="confirmation: only kickoffs after this time")
    ttr.add_argument(
        "--rule", default="", help="confirmation: the frozen rule, e.g. fanduel_anchor:0.05"
    )
    ttr.set_defaults(func=cmd_team_totals_report)

    ec = sub.add_parser(
        "estimate-credits", help="Odds API credits per league for a month (refresh rules)"
    )
    ec.add_argument("--month", default=pd.Timestamp.now(tz="UTC").strftime("%Y-%m"))
    ec.set_defaults(func=cmd_estimate_credits)

    ett = sub.add_parser(
        "estimate-team-totals", help="credits to log team-total prices (estimate, no key)"
    )
    ett.add_argument("--months", default="2026-10,2026-11,2026-12", help="YYYY-MM,YYYY-MM")
    ett.add_argument("--since", default="2026-10-09", help="start for the 4/8-week counts")
    ett.set_defaults(func=cmd_estimate_team_totals)

    cp = sub.add_parser("close-plan", help="when to dispatch publish for close snapshots")
    cp.add_argument("--log-dir", required=True, help="folder of data-log odds_log files")
    cp.add_argument("--out", help="write the plan as JSON (closes.yml reads it)")
    cp.add_argument("--now", help="plan from this time (default: now)")
    cp.add_argument("--horizon-hours", type=float, default=5.5)
    cp.set_defaults(func=cmd_close_plan)

    hb = sub.add_parser(
        "publish-heartbeat", help="is a publish run overdue? prints due or ok (closes.yml)"
    )
    hb.add_argument("--last", default="", help="created_at of the newest run checked")
    hb.add_argument(
        "--workflow",
        choices=["publish", "caches"],
        default="publish",
        help="publish (75 min) or caches (84 h, runs not cancelled)",
    )
    hb.add_argument("--own", default="", help="when this planner last dispatched publish.yml (UTC)")
    hb.add_argument("--now", help="check at this time (default: now)")
    hb.set_defaults(func=cmd_publish_heartbeat)

    nr = sub.add_parser(
        "newest-run", help="the newest created_at in a JSON list of runs (closes.yml heartbeats)"
    )
    nr.add_argument("--runs", required=True, help="JSON list of runs {created_at, conclusion}")
    nr.add_argument("--skip-cancelled", action="store_true", help="leave cancelled runs out")
    nr.add_argument(
        "--also",
        action="append",
        default=[],
        help="a time that always counts (the newest seen, own dispatches); repeatable",
    )
    nr.set_defaults(func=cmd_newest_run)

    wd = sub.add_parser(
        "close-watchdog", help="did a close or settle dispatch start a publish run? (closes.yml)"
    )
    wd.add_argument("--kind", required=True, help="close or settle")
    wd.add_argument("--dispatched", required=True, help="when the run was dispatched (UTC)")
    wd.add_argument("--kickoff", default="", help="the cluster's first kickoff (UTC)")
    wd.add_argument("--runs", default="", help="JSON file of publish.yml runs")
    wd.add_argument("--runs-again", default="", help="the same list read about 60 s later")
    wd.add_argument("--now", help="check at this time (default: now)")
    wd.set_defaults(func=cmd_close_watchdog)

    lc = sub.add_parser("lineup-check", help="send or skip a lineup-window run? (closes.yml)")
    lc.add_argument("--busy", required=True, help='publish runs running or waiting, or "?"')
    lc.add_argument("--at", required=True, help="when the lineup run is due (epoch or UTC)")
    lc.add_argument("--plan", default="", help="the planner's JSON plan")
    lc.set_defaults(func=cmd_lineup_check)

    pap = sub.add_parser("paper", help="update the paper-trade ledger and the app's portfolio")
    pap.add_argument("--site", default="_site", help="folder written by publish")
    pap.add_argument("--log-dir", help="data-log checkout holding paper_trades/")
    pap.add_argument("--league", default="E0")
    pap.set_defaults(func=cmd_paper)

    ba = sub.add_parser(
        "bet-alerts",
        help="send a phone alert for each new lead-strategy paper trade (needs ALERT_URL "
        "and ALERT_TOKEN; never fails)",
    )
    ba.add_argument("--log-dir", help="data-log checkout, after `paper`")
    ba.add_argument(
        "--test", action="store_true", help="send one test alert to every subscribed phone"
    )
    ba.add_argument("--state", help="sent-ids file outside the checkout, kept across retries")
    ba.set_defaults(func=cmd_bet_alerts)

    bf = sub.add_parser("backfill-odds", help="download historical DraftKings odds (paid plan)")
    bf.add_argument("--league", default="E0")
    bf.add_argument("--seasons", default="2025", help="start years, e.g. 2023-2025")
    bf.add_argument(
        "--looks",
        type=float,
        nargs="+",
        default=[48.0, 3.0],
        help="look times in hours before kickoff",
    )
    bf.add_argument("--max-credits", type=int, default=0, help="stop before spending more")
    bf.add_argument(
        "--keep-credits",
        type=int,
        default=1500,
        help="never let credits left fall below this (live refreshes)",
    )
    bf.add_argument("--dry-run", action="store_true", help="print the plan; no API calls")
    bf.add_argument(
        "--books",
        choices=["draftkings", "ten"],
        default="draftkings",
        help="draftkings: DraftKings h2h and totals (the original E0 run); ten: h2h at the "
        "live call's ten books, football-data's kickoffs (the multi-league backfill; a call "
        "billed over 10 credits stops the run)",
    )
    bf.add_argument(
        "--guard",
        type=int,
        default=0,
        help="stop a season after this many snapshots without DraftKings (0 = off)",
    )
    bf.set_defaults(func=cmd_backfill)

    dk = sub.add_parser("backtest-dk", help="replay the trade rule on historical DraftKings odds")
    dk.add_argument("--league", default="E0")
    dk.add_argument("--seasons", default="2023-2025", help="seasons to predict (start years)")
    dk.add_argument("--burn-in", type=int, default=2, help="seasons of training data before")
    dk.add_argument("--looks", type=float, nargs="+", default=[48.0, 3.0])
    dk.add_argument("--threshold", type=float, default=0.12)
    dk.add_argument("--max-odds", type=float, default=None)
    dk.add_argument("--xg-weight", type=float, default=0.7)
    dk.add_argument(
        "--blend-seasons",
        type=int,
        default=3,
        help="seasons of Pinnacle closing odds before the first one to fit the blend on",
    )
    dk.add_argument("--out", help="CSV path, one row per trade")
    dk.add_argument("--json", help="path for the app's backtest data")
    dk.add_argument("--log-dir", help="data-log checkout: writes backtest/<league>_dk.json")
    dk.set_defaults(func=cmd_backtest_dk)

    mb = sub.add_parser(
        "fit-match-blends",
        help="fit each league's h2h blend and sigma for the Blend Lean strategy (no key)",
    )
    mb.add_argument("--leagues", nargs="+", help="football-data codes (default: every live one)")
    mb.add_argument(
        "--from-season",
        type=int,
        default=2022,
        help="first season of blend rows (start year; E0's backtest-dk blend starts 2022)",
    )
    mb.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    mb.add_argument("--fit-date", help="fit on matches before this date (default: today)")
    mb.add_argument(
        "--cup-closes",
        help="the Champions League's bought closes (data-log odds_history/UCL_closes.jsonl)",
    )
    mb.add_argument("--json", help="path for the fits")
    mb.add_argument("--log-dir", help="data-log checkout: writes backtest/match_blends.json")
    mb.set_defaults(func=cmd_fit_match_blends)

    dpk = sub.add_parser(
        "backtest-dk-prices",
        help="both live match rules at DraftKings' own historical prices (no key)",
    )
    dpk.add_argument(
        "--leagues", nargs="+", help="football-data codes (default: every league bought)"
    )
    dpk.add_argument("--from-season", type=int, default=2019, help="as backtest-lean")
    dpk.add_argument("--burn-in", type=int, default=2, help="as backtest-lean")
    dpk.add_argument("--json", help="path for the Lean file (Model 12%%'s goes beside it)")
    dpk.add_argument(
        "--log-dir",
        help="data-log checkout: writes backtest/lean_backtest_dk.json and edge12_backtest_dk.json",
    )
    dpk.set_defaults(func=cmd_backtest_dk_prices)

    lbk = sub.add_parser(
        "backtest-lean",
        help="replay Blend Lean walk-forward on Pinnacle's early prices per league (no key)",
    )
    lbk.add_argument("--leagues", nargs="+", help="football-data codes (default: every live one)")
    lbk.add_argument(
        "--from-season",
        type=int,
        default=2019,
        help="first season of blend rows and bets (start year; the live fit starts 2022)",
    )
    lbk.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    lbk.add_argument("--dk-file", help="E0_dk.json, for the DraftKings tiers beside the replay")
    lbk.add_argument(
        "--cup-closes",
        help="the Champions League's bought closes (data-log odds_history/UCL_closes.jsonl)",
    )
    lbk.add_argument("--json", help="path for the results")
    lbk.add_argument("--log-dir", help="data-log checkout: writes backtest/lean_backtest.json")
    lbk.set_defaults(func=cmd_backtest_lean)

    e12b = sub.add_parser(
        "backtest-edge12",
        help="replay Model 12%% on Pinnacle's early prices per league (no key)",
    )
    e12b.add_argument("--leagues", nargs="+", help="football-data codes (default: every live one)")
    e12b.add_argument("--from-season", type=int, default=2019, help="first season of bets")
    e12b.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    e12b.add_argument("--dk-file", help="E0_dk.json, named beside the replay")
    e12b.add_argument(
        "--cup-closes",
        help="the Champions League's bought closes (data-log odds_history/UCL_closes.jsonl)",
    )
    e12b.add_argument("--json", help="path for the results")
    e12b.add_argument("--log-dir", help="data-log checkout: writes backtest/edge12_backtest.json")
    e12b.set_defaults(func=cmd_backtest_edge12)

    dkh = sub.add_parser(
        "dk-history",
        help="DraftKings historical coverage probe (capped) and backfill estimate",
    )
    dkh.add_argument("--leagues", nargs="+", help="football-data codes (default: the eight)")
    dkh.add_argument("--cap", type=int, default=0, help="credits for the probe (0 = estimate only)")
    dkh.add_argument("--json", help="path for the results")
    dkh.set_defaults(func=cmd_dk_history)

    dnbp = sub.add_parser(
        "backtest-dnb",
        help="draw no bet beside the 1X2 rules on Pinnacle's early prices (no key)",
    )
    dnbp.add_argument("--leagues", nargs="+", help="football-data codes (default: the eight)")
    dnbp.add_argument("--from-season", type=int, default=2019, help="first season of bets")
    dnbp.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    dnbp.add_argument("--json", help="path for the results")
    dnbp.add_argument("--log-dir", help="data-log checkout: writes backtest/dnb_backtest.json")
    dnbp.set_defaults(func=cmd_backtest_dnb)

    e12 = sub.add_parser(
        "backtest-edge12-filters",
        help="the live 12%% rule and two filters on Pinnacle's early prices (no key)",
    )
    e12.add_argument("--leagues", nargs="+", help="football-data codes (default: the eight)")
    e12.add_argument("--from-season", type=int, default=2019, help="first season of bets")
    e12.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    e12.add_argument("--no-dk", action="store_true", help="skip the DraftKings E0 check")
    e12.add_argument("--json", help="path for the results")
    e12.set_defaults(func=cmd_backtest_edge12_filters)

    bnd = sub.add_parser(
        "backtest-band-edges",
        help="research: a minimum edge per price band on Pinnacle early (pre-registered)",
    )
    bnd.add_argument("--leagues", nargs="+", help="football-data codes (default: the eight)")
    bnd.add_argument("--from-season", type=int, default=2019, help="first season of bets")
    bnd.add_argument("--burn-in", type=int, default=2, help="seasons of model training before")
    bnd.add_argument("--json", help="path for the results")
    bnd.set_defaults(func=cmd_backtest_band_edges)

    bp = sub.add_parser("backtest-players", help="walk-forward test of the player shot model")
    bp.add_argument("--league", default="E0")
    bp.add_argument(
        "--seasons",
        default="2023-now",
        help="seasons to predict (start years; 'now' = the season in progress)",
    )
    bp.add_argument("--burn-in", type=int, default=1, help="seasons of data before")
    bp.add_argument("--out", help="CSV of priced player trades (stage 2)")
    bp.add_argument("--json", help="path for the results (the gate the app reads)")
    bp.add_argument("--log-dir", help="data-log checkout: writes backtest/<league>_players.json")
    bp.add_argument(
        "--goal-forward-reason",
        default="",
        help="opens the goalscorer forward window (from 2026-10-10) in E0_goals.json; "
        "blank uses the recorded opening (player_goals.FORWARD_OPENED, 1 Nov 2026), "
        "or keeps a window with no record locked (docs/player_props.md §10b, §14)",
    )
    bp.set_defaults(func=cmd_backtest_players)

    bfp = sub.add_parser("backfill-player-odds", help="historical FanDuel player shot odds")
    bfp.add_argument("--league", default="E0")
    bfp.add_argument("--seasons", default="2025")
    bfp.add_argument("--max-credits", type=int, default=0)
    bfp.add_argument("--keep-credits", type=int, default=1500)
    bfp.add_argument("--dry-run", action="store_true")
    bfp.set_defaults(func=cmd_backfill_players)

    poc = sub.add_parser("player-odds-check", help="diagnose player-prop coverage (~40-80 credits)")
    poc.add_argument("--league", default="E0")
    poc.set_defaults(func=cmd_player_odds_check)

    glg = sub.add_parser("goal-league", help="one league's goalscorer rows (round 8)")
    glg.add_argument("--league", required=True)
    glg.add_argument("--rows", help="CSV(.gz) of scored rows")
    glg.add_argument("--open-forward", default="", help="reason to open the forward window")
    glg.add_argument("--json", help="write the results as JSON")
    glg.set_defaults(func=cmd_goal_league)

    gpl = sub.add_parser("goal-pool", help="pool the leagues' goalscorer rows (round 8)")
    gpl.add_argument("--rows-dir", required=True)
    gpl.add_argument("--json", help="write the results as JSON")
    gpl.set_defaults(func=cmd_goal_pool)

    gl_ = sub.add_parser("goal-lab", help="goalscorer model improvements (pre-registered)")
    gl_.add_argument("--league", default="E0")
    gl_.add_argument("--pilot-log", help="the round-5 pilot's job log, for the description")
    gl_.add_argument(
        "--open-forward", default="", help="reason to open the locked forward window (once)"
    )
    gl_.add_argument("--json", help="write the results as JSON")
    gl_.set_defaults(func=cmd_goal_lab)

    chp = sub.add_parser(
        "corner-history-probe",
        help="historical Pinnacle team-corner prices: probe and backtest cost (capped)",
    )
    chp.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = dry run)")
    chp.add_argument("--json", help="write the results as JSON")
    chp.set_defaults(func=cmd_corner_history_probe)

    gp_ = sub.add_parser(
        "goalscorer-pilot", help="anytime goalscorer odds: live probe + 5-match pilot (capped)"
    )
    gp_.add_argument("--league", default="E0")
    gp_.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = none)")
    gp_.add_argument("--json", help="write the results as JSON")
    gp_.set_defaults(func=cmd_goalscorer_pilot)

    lgs = sub.add_parser("log-goalscorer", help="append live goalscorer prices to data-log")
    lgs.add_argument("--pending", required=True, help="the publish run's goalscorer folder")
    lgs.add_argument("--log-dir", required=True, help="data-log checkout")
    lgs.set_defaults(func=cmd_log_goalscorer)
    gpp = sub.add_parser("goalscorer-paper", help="the goalscorer paper track on a data-log copy")
    gpp.add_argument("--log-dir", required=True, help="data-log checkout (written to)")
    gpp.add_argument("--now", help="ISO time to run as (default: now)")
    gpp.set_defaults(func=cmd_goalscorer_paper)
    gdv = sub.add_parser("goalscorer-dev", help="priced goalscorer step 3: one league's rows")
    gdv.add_argument("--league", default="E0")
    gdv.add_argument("--out", help="CSV(.gz) of the joined starters")
    gdv.set_defaults(func=cmd_goalscorer_dev)
    gdp = sub.add_parser("goalscorer-dev-pool", help="priced goalscorer step 3: T and description")
    gdp.add_argument("--dir", default="out", help="folder with judged_<league>.csv.gz files")
    gdp.add_argument("--json", help="write the results as JSON")
    gdp.set_defaults(func=cmd_goalscorer_dev_pool)

    gbf = sub.add_parser(
        "goalscorer-backfill",
        help="priced goalscorer test: historical prices at the entry and close (dev or forward)",
    )
    gbf.add_argument("--design", choices=["dev", "forward", "gaps", "shots17"], default="dev")
    gbf.add_argument(
        "--live-calls", help="gaps: folder holding data-log's goalscorer_calls_*.jsonl"
    )
    gbf.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = dry run)")
    gbf.add_argument("--minutes", type=float, default=0, help="time budget (0 = none); resumable")
    gbf.add_argument("--json", help="write the results as JSON")
    gbf.set_defaults(func=cmd_goalscorer_backfill)

    ese = sub.add_parser("espn-seed", help="the ESPN appearance cache for B-espn (free)")
    ese.add_argument("--league", default="E0")
    ese.add_argument("--minutes", type=float, default=110)
    ese.add_argument(
        "--refetch", default="", help="comma-separated clubs whose not-found matches to refetch"
    )
    ese.add_argument("--seed-dir", default="", help="the seed shards' folder (merged in and out)")
    edg = sub.add_parser("espn-diagnose", help="why ESPN cache matches are missing (free)")
    edg.add_argument("--league", default="F1")
    edg.add_argument("--seasons", default="2026,2025", help="start years, comma-separated")
    edg.add_argument("--minutes", type=float, default=20)
    edg.set_defaults(func=cmd_espn_diagnose)
    eme = sub.add_parser("espn-merge", help="fold the ESPN seed shards into the cache (free)")
    eme.add_argument("--src", default="data/espn_seed")
    eme.add_argument("--dst", default="data/raw/espn_players")
    eme.set_defaults(func=cmd_espn_merge)
    ese.set_defaults(func=cmd_espn_seed)

    sga = sub.add_parser("shots-gate-a", help="§17 gate (a): best-book markup on shot lines")
    sga.add_argument("--json", help="write the results as JSON")
    sga.set_defaults(func=cmd_shots_gate_a)

    gpr = sub.add_parser(
        "goalscorer-probe",
        help="priced goalscorer step 0: books and names in five leagues, live and history",
    )
    gpr.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = none)")
    gpr.add_argument("--json", help="write the results as JSON")
    gpr.set_defaults(func=cmd_goalscorer_probe)
    mpr = sub.add_parser(
        "market-probe", help="player-prop markets: books, lines, sides and margins (capped)"
    )
    mpr.add_argument("--cap", type=int, default=0, help="most credits to spend (0 = none)")
    mpr.add_argument("--json", help="write the results as JSON")
    mpr.add_argument(
        "--shots-alternates",
        action="store_true",
        help="the follow-up: shots and on-target alternates at six books, against FanDuel",
    )
    mpr.set_defaults(func=cmd_market_probe)
    epl = sub.add_parser("espn-players", help="ESPN summaries as a player-data fallback")
    epl.add_argument("--out", help="folder for the summaries read (the artifact)")
    epl.add_argument("--json", help="write the results as JSON")
    epl.set_defaults(func=cmd_espn_players)
    ebp = sub.add_parser("espn-b", help="full ESPN pull for one league and B-espn vs B")
    ebp.add_argument("--league", default="E0")
    ebp.add_argument("--out", help="folder for the ESPN appearance rows (the artifact)")
    ebp.add_argument("--json", help="write the results as JSON")
    ebp.set_defaults(func=cmd_espn_b)
    ebc = sub.add_parser("espn-b-check", help="the §16 amendment's check: B-espn vs B, 2025/26")
    ebc.add_argument("--league", required=True)
    ebc.add_argument("--judged", required=True, help="the rescued judged_<league>.csv.gz")
    ebc.add_argument("--out", help="folder for the joined check rows (the artifact)")
    ebc.add_argument("--json", help="write the result as JSON")
    ebc.set_defaults(func=cmd_espn_b_check)
    xgw = sub.add_parser("xg-weight", help="load-only: the match model's xG weight and share")
    xgw.add_argument("--league", required=True)
    xgw.set_defaults(func=cmd_xg_weight)
    alb = sub.add_parser("assist-lab", help="assists and score-or-assist vs season baselines")
    alb.add_argument("--league", default="E0")
    alb.add_argument("--json", help="write the results as JSON")
    alb.set_defaults(func=cmd_assist_lab)

    pl_ = sub.add_parser("player-lab", help="player shot lines through the lab's metrics")
    pl_.add_argument("--lines", required=True, help="E0_player_lines.csv(.gz) from data-log")
    pl_.add_argument("--players-json", help="E0_players.json, for the backtest's own numbers")
    pl_.add_argument("--json", help="write the results as JSON")
    pl_.set_defaults(func=cmd_player_lab)

    seg = sub.add_parser(
        "player-segments", help="out-of-sample segment search on the priced player lines"
    )
    seg.add_argument("--lines", required=True, help="E0_player_lines.csv(.gz) from data-log")
    seg.add_argument("--train", type=int, default=2024, help="season to pick on (2024 = 24/25)")
    seg.add_argument("--test", type=int, default=2025, help="season to report on")
    seg.add_argument("--min-bets", type=int, default=100)
    seg.add_argument("--out", help="write the results as JSON")
    seg.set_defaults(func=cmd_player_segments)

    mk = sub.add_parser(
        "match-markets", help="Asian handicap, O/U 2.5 and 1X2 vs Pinnacle (football-data)"
    )
    mk.add_argument("--league", default="E0")
    mk.add_argument("--seasons", default="2017-2025", help="seasons to predict (start years)")
    mk.add_argument("--burn-in", type=int, default=2, help="seasons of training data before")
    mk.add_argument("--xg-weight", type=float, default=0.7)
    mk.add_argument("--json", help="write the results as JSON")
    mk.set_defaults(func=cmd_match_markets)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
