"""When to start an extra publish run so each match's close snapshot lands in its window.

GitHub throttles scheduled workflows: from 10 to 12 Oct 2026 there were 18 scheduled
publish runs instead of about 120, with gaps of up to 6.5 hours, so only 12 of 41 matches
with a team-total look got a close (team_totals.due_snapshot wants a run within
CLOSE_MINUTES of kickoff), and 2 of 10 corner matches.

closes.yml reads the coming kickoffs from data-log's logs, sleeps until each time planned
here and dispatches publish.yml (workflow_dispatch runs aren't throttled like cron). The
dispatched run is an ordinary publish: the call records still never fetch a snapshot twice
and every cap and reserve applies, so a close costs what it always did. Only the timing
moves.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from soccer_stats.team_totals import CLOSE_MINUTES, _read_jsonl, _ts

# A dispatched run reaches the snapshot fetch about 1–3 minutes after it is requested
# (more if it queues behind a running publish), so ask LEAD_MINUTES before the first
# kickoff of a cluster and let one run cover kickoffs up to SPAN_MINUTES after it: the
# fetch then lands 9–27 minutes before each of them, inside the 30-minute close window,
# with a few minutes to spare for a slow start.
LEAD_MINUTES = 15
SPAN_MINUTES = 12
# A planner that starts late still dispatches while this much time is left before the
# kickoff; any closer and the run would reach the fetch after it.
MIN_LEFT_MINUTES = 6
# One planner run plans this far ahead (a GitHub job may run for 6 hours at most) ...
HORIZON_HOURS = 5.5
# ... and hands over to a new planner run when a kickoff is due within this many hours.
CONTINUE_HOURS = 30.0

assert LEAD_MINUTES + SPAN_MINUTES < CLOSE_MINUTES

# Settlement runs (18 Oct): one more dispatch SETTLE_AFTER after the last kickoff of each
# cluster, when every match in it should be final (90 minutes, half time and stoppages
# take about 1 h 55 min), so the paper step settles its trades from ESPN at once instead
# of waiting for a throttled scheduled run. Kickoffs within SPAN_MINUTES share one, and a
# planned close run starting within SETTLE_MERGE after that time does the job instead.
SETTLE_AFTER = pd.Timedelta(hours=2, minutes=15)
SETTLE_MERGE = pd.Timedelta(minutes=20)

# Half-time in-play snapshots (lead brief 2, 28 Oct; inplay_log.py): inplay.yml is
# dispatched for each cluster at its first kickoff + INPLAY[kind] + INPLAY_SHIFT, so the
# call (1-3 minutes after the dispatch) lands within about 8 minutes before and 6 after
# the target for every kickoff of the cluster (it spans SPAN_MINUTES): well inside
# inplay_log.WINDOWS. A planner that starts late still dispatches while INPLAY_LATE is left.
INPLAY = {"inplay55": 55, "inplay75": 75}
INPLAY_SHIFT = pd.Timedelta(minutes=3)
INPLAY_LATE = pd.Timedelta(minutes=6)

# Goalscorer entry runs (lead, 7 Nov; player_goal_live, §16 step 2): the live entry snapshot
# wants a publish 20-30 minutes before kickoff (ENTRY_LATEST takes it then even without
# confirmed lineups), which the -15 close run misses, so 9 of the first 26 matches had no
# entry. One more publish at the first kickoff of each cluster in GOALSCORER_LEAGUES minus
# GOALSCORER_LEAD, the cluster spanning GOALSCORER_SPAN: with the usual 1-3 minute start
# the fetch lands 22-29 minutes before every kickoff it covers. A publish already planned
# from GOALSCORER_MERGE[0] before to GOALSCORER_MERGE[1] after that time takes the entry
# instead (a later one would land too near kickoff). It never replaces a close run. A late
# planner still dispatches while GOALSCORER_MIN_LEFT is left before the first kickoff.
GOALSCORER_LEAGUES = ("E0", "SP1", "D1", "I1", "F1")  # player_goal_live.LEAGUES
GOALSCORER_LEAD = pd.Timedelta(minutes=25)
GOALSCORER_SPAN = pd.Timedelta(minutes=5)
GOALSCORER_MERGE = (pd.Timedelta(minutes=5), pd.Timedelta(minutes=2))
GOALSCORER_MIN_LEFT = pd.Timedelta(minutes=23)

# Lineup-window runs (lead, 16 Nov; the late-team-news test): ESPN's step first sees the
# confirmed XIs a median of 29 minutes before kickoff (10th-90th percentile 14-44), and
# without these the -15 close run is usually the only logged moment after that, so neither
# DraftKings' reaction speed nor a news-time entry can be measured. One more publish at each
# kickoff cluster's first kickoff minus every LINEUP_OFFSETS, in every live league (the
# clusters span LINEUP_SPAN). A publish already planned within LINEUP_MERGE either side of
# that time (a close, settle or goalscorer run, or a lineup run for an overlapping cluster)
# takes its place: the -25 goalscorer run stands in for -30, and the -15 close run is never
# moved or dropped. A time already past when the planner starts is skipped (the next offset
# covers it). closes.yml passes each publish run's kind, and lineup and goalscorer runs take
# no team-total or corner close snapshot (team_totals.NO_CLOSE_KINDS; from 7 Nov to the fix
# the -25 goalscorer run took most of them in its five leagues). closes.yml sends a lineup
# run only while no publish is running or waiting, so it can never displace a queued close
# or settle run (publish's concurrency group keeps just the newest pending run).
LINEUP_OFFSETS = tuple(pd.Timedelta(minutes=m) for m in (75, 60, 45, 30))
LINEUP_SPAN = pd.Timedelta(minutes=5)
LINEUP_MERGE = pd.Timedelta(minutes=5)

# Publish heartbeat (lead, 9 Nov): GitHub's cron skipped publish.yml from 06:03 to 12:39
# UTC on 9 Nov, a Monday with no kickoff, so no close or settle run filled the gap and E0's
# hourly refresh and settlements stalled. While a planner run sleeps it checks every
# HEARTBEAT_POLL how long ago the last publish.yml run on the default branch was created
# (queued and running ones count, so they never pile up) and dispatches one when that is
# HEARTBEAT or more, or when there is none. The dispatched run is an ordinary publish: its
# call records and refresh floors keep it to the normal refresh's credits. A planner run now
# always hands over to the next one at its horizon, so the heartbeat never stops.
HEARTBEAT = pd.Timedelta(minutes=75)
HEARTBEAT_POLL = pd.Timedelta(minutes=5)


def heartbeat_due(last_created, now, every: pd.Timedelta = HEARTBEAT) -> bool:
    """True when publish.yml needs a heartbeat dispatch: no run on record (None or blank),
    an unreadable time, or the newest run created `every` or more before `now`."""
    if last_created is None or not str(last_created).strip():
        return True
    try:
        last = pd.Timestamp(last_created)
    except (TypeError, ValueError):
        return True
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    return pd.Timestamp(now) - last >= every


# A stale first entry (lead, 17 Dec): on 16-17 Dec GitHub's publish runs list, read with
# per_page=1, three times put an old run first (49144513483, created 13 Dec 18:05) while
# newer runs existed. The own-dispatch guard below caught each one, but a planner that had
# just taken over, with no dispatch of its own yet, would have sent an extra publish. So both
# heartbeats read RUNS_READ runs and take the newest created_at (`newest_created`); the caches
# heartbeat still leaves cancelled runs out.
RUNS_READ = 10


# A stale list (lead, 18 Dec): at 17:38 on 17 Dec even the newest of the ten runs GitHub
# returned was 4.5 h old (13:12; the true newest was a 16:39 cron run), so the heartbeat
# dispatched an extra publish. So the planner's "last run" never goes backwards: each read is
# taken with the newest time it has already seen and its own dispatches (`also`). A freshly
# started planner has no memory yet, so its first read is the only exposure (accepted).
def newest_created(runs, skip_cancelled: bool = False, also=()) -> str:
    """The latest created_at among `runs` (dicts with created_at and, optionally,
    conclusion) and the times in `also` (the newest already seen, own dispatches; blanks
    ignored), as given, or "" when there is none. With `skip_cancelled`, cancelled runs
    don't count. Unreadable times are ignored; the list's order is not trusted."""
    best, best_t = "", None
    extra = [{"created_at": a} for a in also or () if a is not None and str(a).strip()]
    for r in list(runs or []) + extra:
        if not isinstance(r, dict):
            continue
        if skip_cancelled and r.get("conclusion") == "cancelled":
            continue
        raw = r.get("created_at")
        if raw is None or not str(raw).strip():
            continue
        try:
            t = pd.Timestamp(raw)
        except (TypeError, ValueError):
            continue
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        if best_t is None or t > best_t:
            best, best_t = str(raw), t
    return best


# A lagging runs list (lead, 3 Dec): on 2 Dec 17:45-18:18 GitHub's list of publish runs was
# about 80 minutes behind ("last run 16:25" while runs went every few minutes), so the
# heartbeat dispatched publish.yml eight times and the close watchdog re-sent two closes whose
# runs had started. An extra dispatch can push a pending goalscorer or lineup run out of
# publish's concurrency group. So the planner keeps its own record of when it last dispatched
# publish.yml (any kind) and the heartbeat skips while that is under HEARTBEAT ago
# (`heartbeat_check`), and the watchdog reads the runs list once more after WATCH_RETRY before
# re-sending (`watchdog_verdict`). Each logs a line when it skips on its own record.
WATCH_RETRY = pd.Timedelta(seconds=60)


def heartbeat_check(last_created, own_dispatched, now, every: pd.Timedelta = HEARTBEAT) -> str:
    """ "due", "ok" or "own": "own" when the runs list says due but this planner itself
    dispatched publish.yml less than `every` ago (the list is lagging), so no heartbeat."""
    if not heartbeat_due(last_created, now, every):
        return "ok"
    if own_dispatched is not None and str(own_dispatched).strip():
        try:
            own = pd.Timestamp(own_dispatched)
        except (TypeError, ValueError):
            return "due"
        if own.tzinfo is None:
            own = own.tz_localize("UTC")
        if pd.Timestamp(now) - own < every:
            return "own"
    return "due"


# Caches heartbeat (lead, 12 Nov): GitHub never started the 04:23 scheduled caches.yml run on
# Thu 12 Nov (Player props dispatched it by hand, run 43160278267). caches.yml is the twice-
# weekly keep-alive against GitHub's 7-day cache eviction, so two dropped crons in a row could
# lose a paid or Understat cache. While a planner run sleeps it checks about every
# CACHES_HEARTBEAT_POLL the newest caches.yml run on the default branch that was not cancelled
# (any event: schedule, dispatch or a paid run's archive dispatch) and dispatches caches.yml
# with its defaults when that run was created CACHES_HEARTBEAT or more ago, or there is none.
# 84 h covers the Thursday-to-Monday gap of 4 days (any run between resets the clock) and
# still leaves more than 3 days before eviction. 0 credits.
CACHES_HEARTBEAT = pd.Timedelta(hours=84)
CACHES_HEARTBEAT_POLL = pd.Timedelta(hours=1)


def caches_due(last_created, now, every: pd.Timedelta = CACHES_HEARTBEAT) -> bool:
    """True when caches.yml needs a heartbeat dispatch: no run on record (None or blank), an
    unreadable time, or the newest run that was not cancelled created `every` or more ago."""
    return heartbeat_due(last_created, now, every)


PUBLISH_KINDS = ("close", "settle", "goalscorer", "lineup")
# Close watchdog (lead, 16 Nov): GitHub sometimes starts no job for a dispatched run (twice
# on 9-10 Nov), and lineup and goalscorer runs no longer stand in for a lost close. About
# WATCH_AFTER after each close or settle dispatch, closes.yml lists publish.yml's runs on its
# branch; with none created since the dispatch (WATCH_SKEW allowed for the two clocks) that
# is queued, running or completed without being cancelled, it dispatches publish.yml once
# more (kind "close"), at most once per dispatch. A close is re-sent only while its first
# kickoff is WATCH_MIN_LEFT or more away; a settle run always.
WATCH_KINDS = ("close", "settle")
WATCH_AFTER = pd.Timedelta(minutes=4)
WATCH_MIN_LEFT = pd.Timedelta(minutes=4)
WATCH_SKEW = pd.Timedelta(seconds=60)
LIVE_STATUSES = ("queued", "pending", "waiting", "requested", "in_progress")


def watchdog_due(kind, dispatched_at, first_kickoff, runs, now) -> bool:
    """True when the watched close or settle dispatch should be sent again: no publish run
    created at or after `dispatched_at` - WATCH_SKEW is live (LIVE_STATUSES) or completed
    without being cancelled, and (for a close) its first kickoff is WATCH_MIN_LEFT or more
    after `now`. `runs` = [{created_at, status, conclusion}]; None (unreadable) counts as no
    run, since one extra publish costs nothing a call record would not stop."""
    if kind not in WATCH_KINDS:
        return False
    now, since = _ts(now), _ts(dispatched_at) - WATCH_SKEW
    if kind == "close" and (first_kickoff is None or _ts(first_kickoff) - now < WATCH_MIN_LEFT):
        return False
    for r in runs or []:
        try:
            created = _ts(r.get("created_at"))
        except (TypeError, ValueError):
            continue
        if created < since:
            continue
        status, conclusion = r.get("status"), r.get("conclusion")
        if status in LIVE_STATUSES or (status == "completed" and conclusion != "cancelled"):
            return False
    return True


# Lineup runs and a busy publish queue (lead, 25 Nov): closes.yml sends a lineup run only
# while no publish run on the branch is running or waiting (publish's concurrency group keeps
# just the newest pending run, so a lineup dispatch could cancel a queued close or settle run).
# On 24 Nov all four lineup runs for the 17:45 kickoffs were skipped as busy although no
# publish run was going: the runs list was unreadable, and that counted as busy. closes.yml
# now reads the list again after LINEUP_RETRY when it can't, and if it is still unreadable it
# sends the lineup run anyway when no close or settle dispatch is planned within LINEUP_CLEAR
# either side, since a lineup run can then displace nothing.
LINEUP_RETRY = pd.Timedelta(seconds=30)
LINEUP_CLEAR = pd.Timedelta(minutes=10)


def lineup_decision(busy, at, planned) -> tuple[bool, str]:
    """(send, reason) for a lineup run due at `at`. `busy` = the number of publish runs on the
    branch running or waiting, or None when the list was unreadable after the retry;
    `planned` = the planner's dispatches as (time, kind). The reason is empty when sent
    normally."""
    if busy is None:
        at = _ts(at)
        near = [
            t for t, kind in planned if kind in WATCH_KINDS and abs(_ts(t) - at) <= LINEUP_CLEAR
        ]
        if near:
            return False, (
                "runs list unreadable after retry; a close or settle run is planned within "
                f"{int(LINEUP_CLEAR.total_seconds() // 60)} min"
            )
        return True, (
            "runs list unreadable after retry; no close or settle run within "
            f"{int(LINEUP_CLEAR.total_seconds() // 60)} min, sent anyway"
        )
    if busy > 0:
        return False, f"busy ({busy} running or waiting)"
    return True, ""


def watchdog_verdict(kind, dispatched_at, first_kickoff, first, again, now) -> str:
    """ "redispatch", "ok" or "found": the watchdog's answer on the first runs list, and when
    that says re-send, on a second list read WATCH_RETRY later (`again`; None = not read yet).
    "found" = the second read shows the run (the first list lagged), so nothing is re-sent; "ok"
    also when the run is still missing but the re-send would now land under WATCH_MIN_LEFT."""
    if not watchdog_due(kind, dispatched_at, first_kickoff, first, now):
        return "ok"
    if again is None:
        return "redispatch"
    if not watchdog_due(kind, dispatched_at, first_kickoff, again, now):
        return "found"  # the second read shows the run
    # Still missing: re-send only while the kickoff is far enough off at the re-send time.
    later = _ts(now) + WATCH_RETRY
    return "redispatch" if watchdog_due(kind, dispatched_at, first_kickoff, again, later) else "ok"


WORKFLOWS = dict.fromkeys(PUBLISH_KINDS, "publish.yml") | dict.fromkeys(INPLAY, "inplay.yml")


def kickoffs(log_dir) -> list[pd.Timestamp]:
    """Every distinct kickoff in data-log's odds_log files (the DraftKings log lists each
    priced match, the team-total and corner logs the matches they snapshot). The odds-only
    competitions' events files are left out: they get in-play runs only (inplay_kickoffs)."""
    from soccer_stats.inplay_events import EVENTS_RE

    d = Path(log_dir)
    files = (
        [p for p in sorted(d.glob("*.jsonl")) if not EVENTS_RE.match(p.name)] if d.is_dir() else []
    )
    rows = _read_jsonl(files)
    out = set()
    for r in rows:
        k = r.get("kickoff") if isinstance(r, dict) else None
        if not k:
            continue
        try:
            out.add(_ts(k))
        except (ValueError, TypeError):
            continue
    return sorted(out)


def goalscorer_kickoffs(log_dir) -> list[pd.Timestamp]:
    """Kickoffs in the goalscorer leagues: the DraftKings logs <code>_<YYYY-MM>.jsonl of
    GOALSCORER_LEAGUES (every priced match there)."""
    import re

    d = Path(log_dir)
    if not d.is_dir():
        return []
    name = re.compile(rf"^({'|'.join(GOALSCORER_LEAGUES)})_\d{{4}}-\d{{2}}\.jsonl$")
    out = set()
    for r in _read_jsonl([p for p in sorted(d.glob("*.jsonl")) if name.match(p.name)]):
        k = r.get("kickoff") if isinstance(r, dict) else None
        if not k:
            continue
        try:
            out.add(_ts(k))
        except (ValueError, TypeError):
            continue
    return sorted(out)


def inplay_kickoffs(log_dir) -> list[pd.Timestamp]:
    """The odds-only competitions' kickoffs (inplay_events): in-play runs only, never a
    close or settlement run."""
    from soccer_stats.inplay_events import kickoffs as event_kickoffs

    d = Path(log_dir)
    return sorted({k for ks in event_kickoffs(d).values() for k in ks}) if d.is_dir() else []


def plan(
    ks,
    now,
    horizon_hours: float = HORIZON_HOURS,
    inplay_ks=(),
    goalscorer_ks=(),
    lineup_ks=(),
) -> dict:
    """The dispatch times for kickoffs whose close falls in the next `horizon_hours`.

    Greedy over sorted kickoffs: a dispatch at the first uncovered kickoff minus
    LEAD_MINUTES (or now, if the planner started late) covers every kickoff up to
    SPAN_MINUTES after that one. `continue` says whether a later kickoff is due within
    CONTINUE_HOURS, so the workflow starts the next planner run itself instead of waiting
    for a throttled cron. `inplay_ks` (the odds-only competitions' kickoffs) get in-play
    runs and keep the planner going, but no close or settlement run. `goalscorer_ks` (the
    goalscorer leagues' kickoffs, also in `ks`) get an entry publish GOALSCORER_LEAD before
    each cluster unless a planned publish starts close enough to that time. `lineup_ks`
    (every live league's kickoffs, also in `ks`) get lineup-window runs at LINEUP_OFFSETS
    before each cluster, each dropped when a planned publish starts within LINEUP_MERGE.
    """
    now = _ts(now)
    end = now + pd.Timedelta(hours=horizon_hours)
    lead = pd.Timedelta(minutes=LEAD_MINUTES)
    span = pd.Timedelta(minutes=SPAN_MINUTES)
    soon = now + pd.Timedelta(minutes=MIN_LEFT_MINUTES)
    ks = sorted({_ts(k) for k in ks})
    every = sorted(set(ks) | {_ts(k) for k in inplay_ks})
    due = [k for k in ks if k >= soon and k - lead < end]
    dispatch = []
    i = 0
    while i < len(due):
        first = due[i]
        covered = [k for k in due[i:] if k <= first + span]
        dispatch.append({"at": max(first - lead, now), "kickoffs": covered, "kind": "close"})
        i += len(covered)
    # Settlement runs: kickoffs whose settle time falls in this window.
    settle = [k for k in ks if now <= k + SETTLE_AFTER < end]
    i = 0
    while i < len(settle):
        first = settle[i]
        covered = [k for k in settle[i:] if k <= first + span]
        at = covered[-1] + SETTLE_AFTER
        i += len(covered)
        if any(at <= d["at"] <= at + SETTLE_MERGE for d in dispatch if d["kind"] == "close"):
            continue
        dispatch.append({"at": at, "kickoffs": covered, "kind": "settle"})
    # In-play snapshots: kickoffs grouped as the close runs are, from every kickoff whose
    # snapshot time falls in this window (a late planner still sends one INPLAY_LATE late).
    for kind, minutes in INPLAY.items():
        after = pd.Timedelta(minutes=minutes) + INPLAY_SHIFT
        live = [k for k in every if now - INPLAY_LATE <= k + after < end]
        i = 0
        while i < len(live):
            first = live[i]
            covered = [k for k in live[i:] if k <= first + span]
            i += len(covered)
            dispatch.append({"at": max(first + after, now), "kickoffs": covered, "kind": kind})
    # Goalscorer entry runs: clusters of GOALSCORER_SPAN, merged into a nearby publish.
    gks = sorted({_ts(k) for k in goalscorer_ks})
    gdue = [k for k in gks if k - now >= GOALSCORER_MIN_LEFT and k - GOALSCORER_LEAD < end]
    i = 0
    while i < len(gdue):
        first = gdue[i]
        covered = [k for k in gdue[i:] if k <= first + GOALSCORER_SPAN]
        i += len(covered)
        at = max(first - GOALSCORER_LEAD, now)
        lo, hi = at - GOALSCORER_MERGE[0], at + GOALSCORER_MERGE[1]
        if any(lo <= d["at"] <= hi for d in dispatch if d["kind"] in PUBLISH_KINDS):
            continue
        dispatch.append({"at": at, "kickoffs": covered, "kind": "goalscorer"})
    # Lineup-window runs, earliest first, each merged into any publish within LINEUP_MERGE.
    wanted = []
    lks = sorted({_ts(k) for k in lineup_ks})
    lks = [k for k in lks if k > now and k - LINEUP_OFFSETS[0] < end]
    i = 0
    while i < len(lks):
        first = lks[i]
        covered = [k for k in lks[i:] if k <= first + LINEUP_SPAN]
        i += len(covered)
        for off in LINEUP_OFFSETS:
            at = first - off
            if now <= at < end:
                wanted.append({"at": at, "kickoffs": covered, "kind": "lineup", "offset": off})
    for w in sorted(wanted, key=lambda d: d["at"]):
        near = [
            d
            for d in dispatch
            if d["kind"] in PUBLISH_KINDS and abs(d["at"] - w["at"]) <= LINEUP_MERGE
        ]
        if near:
            continue
        dispatch.append(w)
    dispatch.sort(key=lambda d: d["at"])
    later = [k for k in every if k - lead >= end and k <= now + pd.Timedelta(hours=CONTINUE_HOURS)]
    # A cluster whose settlement falls after this window hands over to the next planner too.
    unsettled = [k for k in ks if end <= k + SETTLE_AFTER and k - lead < end]
    return {
        "now": now,
        "horizon_end": end,
        "dispatch": dispatch,
        "continue": bool(later or unsettled),
        "settle_pending": bool(unsettled),
        "next_kickoff": later[0] if later else None,
    }


def to_json(p: dict) -> dict:
    """The plan for the workflow: ISO times plus epoch seconds for `sleep`."""

    def t(x):
        return (
            None
            if x is None
            else {"iso": x.isoformat(timespec="seconds"), "epoch": int(x.timestamp())}
        )

    return {
        "now": t(p["now"]),
        "horizon_end": t(p["horizon_end"]),
        "continue": p["continue"],
        "next_kickoff": t(p["next_kickoff"]),
        "dispatch": [
            {
                **t(d["at"]),
                "kind": d.get("kind", "close"),
                "workflow": WORKFLOWS[d.get("kind", "close")],
                "kickoffs": [k.isoformat(timespec="minutes") for k in d["kickoffs"]],
            }
            for d in p["dispatch"]
        ],
    }


def describe(p: dict) -> str:
    lines = [f"Close runs planned from {p['now']:%Y-%m-%d %H:%M} to {p['horizon_end']:%H:%M} UTC:"]
    for d in p["dispatch"]:
        ks = ", ".join(f"{k:%H:%M}" for k in d["kickoffs"])
        kind = d.get("kind", "close")
        if kind in INPLAY:
            lines.append(
                f"  in-play snapshot at {d['at']:%Y-%m-%d %H:%M} UTC "
                f"(+{INPLAY[kind]} min) for kickoffs {ks}"
            )
            continue
        why = {"settle": "settle kickoffs", "goalscorer": "goalscorer entry for kickoffs"}.get(
            kind, "for kickoffs"
        )
        if kind == "lineup":
            why = f"lineup window (-{int(d['offset'].total_seconds() // 60)} min) for kickoffs"
        lines.append(f"  publish at {d['at']:%Y-%m-%d %H:%M} UTC {why} {ks}")
    if not p["dispatch"]:
        lines.append("  none (no kickoff in this window)")
    if p["continue"] and p["next_kickoff"] is not None:
        lines.append(
            f"Next kickoff {p['next_kickoff']:%Y-%m-%d %H:%M} UTC: a new planner run follows"
        )
    elif p["continue"]:
        lines.append("A settlement run falls after this window: a new planner run follows")
    else:
        lines.append(
            f"No kickoff within {CONTINUE_HOURS:g} h after this window: "
            "a new planner run follows for the publish heartbeat"
        )
    return "\n".join(lines)
