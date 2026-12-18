import json

import pandas as pd

from soccer_stats import close_runs as cr
from soccer_stats.team_totals import due_snapshot


def T(s):
    return pd.Timestamp(s, tz="UTC")


def closes(p):
    return [d for d in p["dispatch"] if d["kind"] == "close"]


def publishes(p):
    """The publish runs (closes and settlements), without the in-play snapshots."""
    return [d for d in p["dispatch"] if d["kind"] not in cr.INPLAY]


def test_one_run_per_cluster_of_kickoffs():
    now = T("2026-10-17 10:00")
    ks = [
        T("2026-10-17 14:00"),
        T("2026-10-17 14:00"),
        T("2026-10-17 14:05"),
        T("2026-10-17 15:30"),
    ]
    p = cr.plan(ks, now)
    assert [d["at"] for d in publishes(p)] == [T("2026-10-17 13:45"), T("2026-10-17 15:15")]
    assert publishes(p)[0]["kickoffs"] == [T("2026-10-17 14:00"), T("2026-10-17 14:05")]


def test_kickoffs_too_far_apart_get_their_own_run():
    now = T("2026-10-17 10:00")
    p = cr.plan([T("2026-10-17 14:00"), T("2026-10-17 14:13")], now)
    assert [d["at"] for d in publishes(p)] == [T("2026-10-17 13:45"), T("2026-10-17 13:58")]


def test_every_covered_kickoff_gets_a_close_from_the_dispatched_run():
    """The run's fetch lands up to a few minutes after the dispatch; each kickoff it
    covers must then still be due a close (not a look, not past kickoff)."""
    now = T("2026-10-17 08:00")
    ks = [
        T("2026-10-17 11:30"),
        T("2026-10-17 11:42"),
        T("2026-10-17 12:00"),
        T("2026-10-17 13:30"),
    ]
    for d in closes(cr.plan(ks, now)):
        for delay in (0, 3, 6):
            for k in d["kickoffs"]:
                assert due_snapshot(k, d["at"] + pd.Timedelta(minutes=delay), runs=[]) == "close"


def test_late_planner_dispatches_now_or_skips():
    k = T("2026-10-17 15:00")
    p = cr.plan([k], T("2026-10-17 14:52"))  # 8 minutes left: still worth a run
    assert [d["at"] for d in closes(p)] == [T("2026-10-17 14:52")]
    assert closes(cr.plan([k], T("2026-10-17 14:56"))) == []  # too close
    assert closes(cr.plan([k], T("2026-10-17 15:30"))) == []  # already kicked off


def test_horizon_and_handover():
    now = T("2026-10-17 06:00")
    inside = T("2026-10-17 11:44")  # dispatch at 11:29, before 11:30
    outside = T("2026-10-17 11:46")  # dispatch at 11:31: the next planner's job
    p = cr.plan([inside, outside], now)
    assert [d["kickoffs"] for d in p["dispatch"]] == [[inside]]
    assert p["horizon_end"] == T("2026-10-17 11:30")
    assert p["continue"] is True and p["next_kickoff"] == outside

    far = T("2026-10-18 13:00")  # 31 h away: no close run planned
    q = cr.plan([far], now)
    assert q["dispatch"] == [] and q["continue"] is False


def test_kickoffs_read_from_every_log_file(tmp_path):
    (tmp_path / "E0_2026-10.jsonl").write_text(
        json.dumps({"league": "E0", "kickoff": "2026-10-17T14:00:00+00:00"})
        + "\n"
        + json.dumps({"league": "E0", "kickoff": "2026-10-17T14:00:00+00:00"})
        + "\nnot json\n"
    )
    (tmp_path / "team_totals_calls_2026-10.jsonl").write_text(
        json.dumps({"league": "SP1", "kickoff": "2026-10-17T16:30:00Z", "snapshot": "look"})
        + "\n"
        + json.dumps({"league": "SP1", "kickoff": None})
        + "\n"
        + json.dumps({"league": "SP1", "kickoff": "not a time"})
        + "\n"
    )
    (tmp_path / "notes.txt").write_text("ignored")
    assert cr.kickoffs(tmp_path) == [T("2026-10-17 14:00"), T("2026-10-17 16:30")]
    assert cr.kickoffs(tmp_path / "missing") == []


def test_plan_json_for_the_workflow():
    p = cr.plan([T("2026-10-17 14:00")], T("2026-10-17 10:00"))
    j = cr.to_json(p)
    assert j["dispatch"][0]["epoch"] == int(T("2026-10-17 13:45").timestamp())
    assert j["dispatch"][0]["kickoffs"] == ["2026-10-17T14:00+00:00"]
    assert j["horizon_end"]["epoch"] == int(T("2026-10-17 15:30").timestamp())
    assert j["dispatch"][0]["kind"] == "close"
    # Its settlement run (16:15) falls after the window: the next planner dispatches it.
    assert j["continue"] is True and j["next_kickoff"] is None
    assert "13:45" in cr.describe(p) and "settlement run" in cr.describe(p)


def test_a_settlement_run_after_each_cluster_of_kickoffs():
    now = T("2026-10-17 12:00")  # window to 17:30
    ks = [T("2026-10-17 11:00"), T("2026-10-17 14:00"), T("2026-10-17 14:05")]
    p = cr.plan(ks, now)
    settles = [d for d in p["dispatch"] if d["kind"] == "settle"]
    # 11:00 kicked off before the planner started: still settled at 13:15; the 14:00 and
    # 14:05 kickoffs share one run 2 h 15 min after the later one.
    assert [d["at"] for d in settles] == [T("2026-10-17 13:15"), T("2026-10-17 16:20")]
    assert settles[1]["kickoffs"] == [T("2026-10-17 14:00"), T("2026-10-17 14:05")]
    assert [d["at"] for d in p["dispatch"]] == sorted(d["at"] for d in p["dispatch"])
    assert p["continue"] is False  # nothing left for a later planner
    j = cr.to_json(p)
    kinds = [d["kind"] for d in j["dispatch"] if d["kind"] not in cr.INPLAY]
    assert kinds == ["settle", "close", "settle"]
    assert "settle kickoffs 14:00, 14:05" in cr.describe(p)
    # A settlement already past is skipped (the scheduled runs have it).
    late = cr.plan([T("2026-10-17 09:00")], now)
    assert late["dispatch"] == [] and late["continue"] is False


def test_a_close_run_just_after_full_time_does_the_settling():
    now = T("2026-10-17 12:00")
    # 13:00 settles at 15:15; the 15:30 kickoff's close run at 15:15 covers it.
    p = cr.plan([T("2026-10-17 13:00"), T("2026-10-17 15:30")], now)
    assert [(d["at"], d["kind"]) for d in publishes(p)] == [
        (T("2026-10-17 12:45"), "close"),
        (T("2026-10-17 15:15"), "close"),
    ]
    assert p["continue"] is True  # 15:30's own settlement (17:45) is after the window


def test_cli_writes_the_plan(tmp_path, capsys):
    from soccer_stats.cli import main

    logs = tmp_path / "odds_log"
    logs.mkdir()
    (logs / "E0_2026-10.jsonl").write_text(json.dumps({"kickoff": "2026-10-17T14:00:00Z"}) + "\n")
    out = tmp_path / "plan.json"
    main(["close-plan", "--log-dir", str(logs), "--out", str(out), "--now", "2026-10-17T10:00Z"])
    assert json.loads(out.read_text())["dispatch"][0]["kickoffs"] == ["2026-10-17T14:00+00:00"]
    assert "publish at 2026-10-17 13:45 UTC" in capsys.readouterr().out


def test_in_play_snapshots_at_55_and_75_minutes_per_cluster():
    """Lead brief 2 (28 Oct): inplay.yml at each cluster's first kickoff + 55 and + 75
    minutes (+ INPLAY_SHIFT), so the call lands inside inplay_log's window for every
    kickoff of the cluster."""
    from soccer_stats import inplay_log as il

    now = T("2026-10-17 12:00")
    ks = [T("2026-10-17 14:00"), T("2026-10-17 14:12"), T("2026-10-17 16:30")]
    p = cr.plan(ks, now)
    inplay = [d for d in p["dispatch"] if d["kind"] in cr.INPLAY]
    assert [(d["at"], d["kind"]) for d in inplay] == [
        (T("2026-10-17 14:58"), "inplay55"),
        (T("2026-10-17 15:18"), "inplay75"),
        (T("2026-10-17 17:28"), "inplay55"),
    ]  # 16:30's +75 (17:48) falls after the window: the next planner's
    assert inplay[0]["kickoffs"] == [T("2026-10-17 14:00"), T("2026-10-17 14:12")]
    for d in inplay:
        for delay in (1, 3):
            at = d["at"] + pd.Timedelta(minutes=delay)
            for k in d["kickoffs"]:
                assert il.kind_of((at - k) / pd.Timedelta(minutes=1)) == d["kind"]
    j = cr.to_json(p)
    assert {d["workflow"] for d in j["dispatch"] if d["kind"] in cr.INPLAY} == {"inplay.yml"}
    assert {d["workflow"] for d in j["dispatch"] if d["kind"] not in cr.INPLAY} == {"publish.yml"}
    assert "in-play snapshot at 2026-10-17 14:58 UTC (+55 min) for kickoffs 14:00, 14:12" in (
        cr.describe(p)
    )
    # A planner starting late still sends one within INPLAY_LATE; later, none.
    assert [
        d["at"]
        for d in cr.plan([T("2026-10-17 14:00")], T("2026-10-17 15:02"))["dispatch"]
        if d["kind"] == "inplay55"
    ] == [T("2026-10-17 15:02")]
    assert not [
        d
        for d in cr.plan([T("2026-10-17 14:00")], T("2026-10-17 15:05"))["dispatch"]
        if d["kind"] == "inplay55"
    ]


def goalscorers(p):
    return [d for d in p["dispatch"] if d["kind"] == "goalscorer"]


def test_a_goalscorer_entry_run_25_minutes_before_each_cluster():
    """Lead, 7 Nov: the live goalscorer entry needs a publish 20-30 minutes before
    kickoff; the -15 close run stays as it is."""
    from soccer_stats import player_goal_live as gl

    assert cr.GOALSCORER_LEAGUES == gl.LEAGUES
    now = T("2026-10-17 10:00")
    ks = [T("2026-10-17 14:00"), T("2026-10-17 14:05"), T("2026-10-17 14:10")]
    p = cr.plan(ks, now, goalscorer_ks=ks)
    g = goalscorers(p)
    # 14:00 and 14:05 share 13:35; 14:10 is past the 5-minute span, so its own 13:45 run
    # would fall on the 13:45 close run, which takes the entry instead.
    assert [(d["at"], d["kickoffs"]) for d in g] == [
        (T("2026-10-17 13:35"), [T("2026-10-17 14:00"), T("2026-10-17 14:05")])
    ]
    assert [d["at"] for d in closes(p)] == [T("2026-10-17 13:45")]  # unchanged
    card = {"team_news": {}}
    for d in g + closes(p):
        for k in d["kickoffs"] if d["kind"] == "goalscorer" else [T("2026-10-17 14:10")]:
            for delay in (1, 3):
                at = d["at"] + pd.Timedelta(minutes=delay)
                assert gl.due_snapshot({**card, "kickoff": k.isoformat()}, at) == "entry"
    j = cr.to_json(p)
    gj = [d for d in j["dispatch"] if d["kind"] == "goalscorer"]
    assert gj[0]["workflow"] == "publish.yml"
    assert gj[0]["epoch"] == int(T("2026-10-17 13:35").timestamp())
    assert "publish at 2026-10-17 13:35 UTC goalscorer entry for kickoffs 14:00, 14:05" in (
        cr.describe(p)
    )
    # Without goalscorer kickoffs the plan is as before.
    assert goalscorers(cr.plan(ks, now)) == []


def test_goalscorer_runs_merge_only_into_a_publish_just_before():
    now = T("2026-10-17 10:00")
    g = T("2026-10-17 15:00")  # entry run wanted at 14:35
    # A close run at 14:31 (a 14:46 kickoff elsewhere) starts 4 minutes before: it serves.
    assert goalscorers(cr.plan([g, T("2026-10-17 14:46")], now, goalscorer_ks=[g])) == []
    # One at 14:40 (a 14:55 kickoff) would land too near 15:00: the entry run stays.
    p = cr.plan([g, T("2026-10-17 14:55")], now, goalscorer_ks=[g])
    assert [d["at"] for d in goalscorers(p)] == [T("2026-10-17 14:35")]


def test_a_late_planner_still_sends_the_goalscorer_run_or_skips_it():
    k = T("2026-10-17 15:00")
    assert [
        d["at"] for d in goalscorers(cr.plan([k], T("2026-10-17 14:36"), goalscorer_ks=[k]))
    ] == [T("2026-10-17 14:36")]
    assert goalscorers(cr.plan([k], T("2026-10-17 14:40"), goalscorer_ks=[k])) == []


def test_goalscorer_kickoffs_come_from_the_five_leagues_draftkings_logs(tmp_path):
    row = lambda k: json.dumps({"kickoff": k}) + "\n"  # noqa: E731
    (tmp_path / "E0_2026-11.jsonl").write_text(row("2026-11-08T14:00:00Z"))
    (tmp_path / "SP1_2026-11.jsonl").write_text(row("2026-11-08T15:15:00Z") + "bad\n")
    (tmp_path / "E1_2026-11.jsonl").write_text(row("2026-11-08T12:30:00Z"))  # not a goal league
    (tmp_path / "E0_corners_2026-11.jsonl").write_text(row("2026-11-08T17:30:00Z"))
    (tmp_path / "UEL_events_2026-11.jsonl").write_text(row("2026-11-08T20:00:00Z"))
    assert cr.goalscorer_kickoffs(tmp_path) == [T("2026-11-08 14:00"), T("2026-11-08 15:15")]
    assert cr.goalscorer_kickoffs(tmp_path / "missing") == []


def test_cli_plans_the_goalscorer_runs(tmp_path, capsys):
    from soccer_stats.cli import main

    logs = tmp_path / "odds_log"
    logs.mkdir()
    (logs / "D1_2026-10.jsonl").write_text(json.dumps({"kickoff": "2026-10-17T14:00:00Z"}) + "\n")
    out = tmp_path / "plan.json"
    main(["close-plan", "--log-dir", str(logs), "--out", str(out), "--now", "2026-10-17T10:00Z"])
    kinds = [d["kind"] for d in json.loads(out.read_text())["dispatch"]]
    # Lineup runs at -75/-60/-45 (the goalscorer run takes -30), then the entry and close.
    assert kinds[:5] == ["lineup", "lineup", "lineup", "goalscorer", "close"]
    text = capsys.readouterr().out
    assert "goalscorer entry for kickoffs 14:00" in text
    assert "lineup window (-45 min) for kickoffs 14:00" in text


def test_heartbeat_due_after_75_minutes_without_a_publish():
    now = T("2026-11-09 12:39")
    assert cr.heartbeat_due("2026-11-09T06:03:27Z", now)  # the 9 Nov gap
    assert cr.heartbeat_due("2026-11-09T11:24:00Z", now)  # exactly 75 min
    assert not cr.heartbeat_due("2026-11-09T11:25:00Z", now)
    assert not cr.heartbeat_due("2026-11-09T12:38:00+00:00", now)  # a queued run counts


def test_heartbeat_due_with_no_run_or_a_bad_time():
    now = T("2026-11-09 12:39")
    assert cr.heartbeat_due(None, now)
    assert cr.heartbeat_due("", now)
    assert cr.heartbeat_due("not a time", now)
    assert not cr.heartbeat_due("2026-11-09 12:00", now)  # naive = UTC


def test_publish_heartbeat_cli(capsys):
    from soccer_stats import cli

    for last, want in (
        ("2026-11-09T06:03:27Z", "due"),
        ("2026-11-09T12:30:00Z", "ok"),
        ("", "due"),
    ):
        cli.main(["publish-heartbeat", "--last", last, "--now", "2026-11-09T12:39:00Z"])
        assert capsys.readouterr().out.strip() == want


def test_caches_due_after_84_hours():
    now = pd.Timestamp("2026-11-12T05:00:00Z")
    assert cr.CACHES_HEARTBEAT == pd.Timedelta(hours=84)
    assert cr.caches_due("2026-11-08T17:00:00Z", now)  # exactly 84 h
    assert not cr.caches_due("2026-11-08T17:01:00Z", now)  # 83 h 59 min
    assert cr.caches_due("2026-11-06T04:23:00Z", now)  # Thursday's run, a week back
    assert not cr.caches_due("2026-11-09T04:23:00Z", now)  # Monday's run, 72.6 h


def test_caches_due_with_no_run_or_a_bad_time():
    now = pd.Timestamp("2026-11-12T05:00:00Z")
    assert cr.caches_due(None, now)
    assert cr.caches_due("", now)
    assert cr.caches_due("  ", now)
    assert cr.caches_due("not a time", now)
    assert not cr.caches_due("2026-11-10 12:00", now)  # naive = UTC


def test_caches_heartbeat_cli(capsys):
    from soccer_stats import cli

    for last, want in (
        ("2026-11-08T17:00:00Z", "due"),
        ("2026-11-09T04:23:00Z", "ok"),
        ("", "due"),
    ):
        args = ["publish-heartbeat", "--workflow", "caches", "--last", last]
        cli.main(args + ["--now", "2026-11-12T05:00:00Z"])
        assert capsys.readouterr().out.strip() == want


def lineups(p):
    return [d for d in p["dispatch"] if d["kind"] == "lineup"]


def test_lineup_window_runs_at_75_60_45_30_before_each_cluster():
    """Lead, 16 Nov: publish runs at kickoff -75, -60, -45 and -30 so the logged prices
    straddle the lineup news; -30 falls to the -25 goalscorer run where there is one, and
    the -15 close run is unchanged. Lineup runs take no close (team_totals.NO_CLOSE_KINDS)."""
    from soccer_stats import team_totals as tt

    assert cr.LINEUP_OFFSETS == tuple(pd.Timedelta(minutes=m) for m in (75, 60, 45, 30))
    now = T("2026-10-17 10:00")
    ks = [T("2026-10-17 14:00"), T("2026-10-17 14:03")]
    p = cr.plan(ks, now, lineup_ks=ks)
    assert [(d["at"], d["kickoffs"]) for d in lineups(p)] == [
        (T("2026-10-17 12:45"), ks),
        (T("2026-10-17 13:00"), ks),
        (T("2026-10-17 13:15"), ks),
        (T("2026-10-17 13:30"), ks),
    ]
    assert [d["at"] for d in closes(p)] == [T("2026-10-17 13:45")]
    # The -30 run, started 1-3 minutes late, is inside the close window: as a lineup run it
    # takes no close; the close run (1-3 minutes after 13:45) does.
    for k in ks[:1]:
        for delay in (1, 3):
            at = T("2026-10-17 13:30") + pd.Timedelta(minutes=delay)
            assert tt.due_snapshot(k, at, kind="settle") == "close"
            assert tt.due_snapshot(k, at) is None  # a cron run leaves it too (23 Nov)
            assert tt.due_snapshot(k, at, kind="lineup") is None
            at = T("2026-10-17 13:45") + pd.Timedelta(minutes=delay)
            assert tt.due_snapshot(k, at, kind="close") == "close"
    p = cr.plan(ks, now, goalscorer_ks=ks, lineup_ks=ks)
    assert [d["at"] for d in lineups(p)] == [
        T("2026-10-17 12:45"),
        T("2026-10-17 13:00"),
        T("2026-10-17 13:15"),
    ]
    assert [d["at"] for d in goalscorers(p)] == [T("2026-10-17 13:35")]
    assert [d["at"] for d in closes(p)] == [T("2026-10-17 13:45")]
    j = cr.to_json(p)
    lj = [d for d in j["dispatch"] if d["kind"] == "lineup"]
    assert {d["workflow"] for d in lj} == {"publish.yml"}
    assert lj[0]["epoch"] == int(T("2026-10-17 12:45").timestamp())
    assert "publish at 2026-10-17 12:45 UTC lineup window (-75 min) for kickoffs 14:00, 14:03" in (
        cr.describe(p)
    )


def test_overlapping_clusters_share_lineup_runs():
    now = T("2026-10-17 10:00")
    # 14:00 and 14:30 (two leagues): 14:30's -75 (13:15) and -60 (13:30) are 14:00's -45
    # and -30, its -45 (13:45) is 14:00's close run; only its -30 (14:00) stands alone.
    ks = [T("2026-10-17 14:00"), T("2026-10-17 14:30")]
    p = cr.plan(ks, now, lineup_ks=ks)
    assert [d["at"] for d in lineups(p)] == [
        T("2026-10-17 12:45"),
        T("2026-10-17 13:00"),
        T("2026-10-17 13:15"),
        T("2026-10-17 13:30"),
        T("2026-10-17 14:00"),
    ]
    assert [d["at"] for d in closes(p)] == [T("2026-10-17 13:45"), T("2026-10-17 14:15")]
    # A dense afternoon: close and settle runs are exactly those planned without lineup
    # runs, and no lineup run is within 5 minutes of another publish.
    many = [T(f"2026-10-17 {h}") for h in ("11:30", "12:00", "12:20", "13:00", "14:00", "14:30")]
    p = cr.plan(many, now, lineup_ks=many)
    without = cr.plan(many, now)
    assert [d for d in p["dispatch"] if d["kind"] != "lineup"] == without["dispatch"]
    lin = [d["at"] for d in lineups(p)]
    others = [d["at"] for d in without["dispatch"] if d["kind"] in cr.PUBLISH_KINDS]
    assert lin and all(abs(a - b) > cr.LINEUP_MERGE for a in lin for b in others)
    assert len(lin) == len(set(lin))


def test_every_kickoff_keeps_a_close_run_that_takes_its_close():
    """Close never lost (Corners, 16 Nov): with lineup and goalscorer runs planned, every
    kickoff still has a close-kind run whose start (1-3 minutes after dispatch) is a close
    snapshot for it, so the runs that skip the close never leave a match without one."""
    from soccer_stats import team_totals as tt

    now = T("2026-10-17 10:00")
    ks = [T(f"2026-10-17 {h}") for h in ("11:30", "12:00", "12:05", "12:20", "13:00", "14:00")]
    p = cr.plan(ks, now, goalscorer_ks=ks, lineup_ks=ks)
    for k in ks:
        runs = [d for d in closes(p) if k in d["kickoffs"]]
        assert len(runs) == 1
        for delay in (1, 3):
            at = runs[0]["at"] + pd.Timedelta(minutes=delay)
            assert tt.due_snapshot(k, at, kind="close") == "close"


def test_lineup_runs_leave_the_rest_of_the_plan_alone():
    now = T("2026-10-17 10:00")
    ks = [T("2026-10-17 11:00"), T("2026-10-17 13:00"), T("2026-10-17 15:10")]
    p = cr.plan(ks, now, goalscorer_ks=ks[:1], lineup_ks=ks)
    rest = [(d["at"], d["kind"]) for d in p["dispatch"] if d["kind"] != "lineup"]
    without = cr.plan(ks, now, goalscorer_ks=ks[:1])
    assert rest == [(d["at"], d["kind"]) for d in without["dispatch"]]
    assert {k: v for k, v in p.items() if k != "dispatch"} == {
        k: v for k, v in without.items() if k != "dispatch"
    }
    assert [d["at"] for d in closes(p)] == [
        T("2026-10-17 10:45"),
        T("2026-10-17 12:45"),
        T("2026-10-17 14:55"),
    ]


def test_a_late_planner_skips_lineup_times_already_past():
    k = T("2026-10-17 15:00")
    assert [d["at"] for d in lineups(cr.plan([k], T("2026-10-17 13:50"), lineup_ks=[k]))] == [
        T("2026-10-17 14:00"),
        T("2026-10-17 14:15"),
        T("2026-10-17 14:30"),
    ]
    # Lineup times past the horizon wait for the next planner run.
    early = T("2026-10-17 08:00")
    assert lineups(cr.plan([k], early, horizon_hours=5.5, lineup_ks=[k])) == []
    assert [d["at"] for d in lineups(cr.plan([k], early, horizon_hours=6.0, lineup_ks=[k]))] == [
        T("2026-10-17 13:45")
    ]
    # Without lineup kickoffs nothing changes.
    assert lineups(cr.plan([k], T("2026-10-17 10:00"))) == []


def test_close_watchdog_decision():
    """Lead, 16 Nov: about 4 minutes after a close or settle dispatch, send it once more
    when no publish run created since then is queued, running or completed (not cancelled);
    a close only while its first kickoff is 4 minutes or more away."""
    sent = T("2026-11-21 14:45")
    kick = T("2026-11-21 15:00")
    now = sent + cr.WATCH_AFTER

    def run(created, status, conclusion=None):
        return {"created_at": created, "status": status, "conclusion": conclusion}

    # No run at all (or an unreadable list): re-send.
    assert cr.watchdog_due("close", sent, kick, [], now)
    assert cr.watchdog_due("close", sent, kick, None, now)
    # Only an older run (before the dispatch): re-send.
    assert cr.watchdog_due(
        "close", sent, kick, [run("2026-11-21T14:30:00Z", "completed", "success")], now
    )
    # Cancelled (GitHub kept a newer pending run, or never started it): re-send.
    assert cr.watchdog_due(
        "close", sent, kick, [run("2026-11-21T14:45:05Z", "completed", "cancelled")], now
    )
    # Queued, pending, running or completed since the dispatch: fine.
    for status, conclusion in (
        ("queued", None),
        ("pending", None),
        ("in_progress", None),
        ("completed", "success"),
        ("completed", "failure"),
    ):
        runs = [run("2026-11-21T14:45:05Z", status, conclusion)]
        assert not cr.watchdog_due("close", sent, kick, runs, now)
    # A run created a few seconds before the dispatch time (two clocks) counts.
    assert not cr.watchdog_due("close", sent, kick, [run("2026-11-21T14:44:30Z", "queued")], now)
    # Too close to kickoff: a close is not re-sent with under 4 minutes left.
    assert cr.watchdog_due("close", sent, kick, [], kick - pd.Timedelta(minutes=4))
    assert not cr.watchdog_due("close", sent, kick, [], kick - pd.Timedelta(minutes=3))
    assert not cr.watchdog_due("close", sent, None, [], now)
    # A settle run has no kickoff limit; other kinds are never watched.
    late = T("2026-11-21 17:20")
    assert cr.watchdog_due("settle", late - cr.WATCH_AFTER, kick, [], late)
    assert not cr.watchdog_due("lineup", sent, kick, [], now)
    assert not cr.watchdog_due("goalscorer", sent, kick, [], now)


def test_close_watchdog_cli(tmp_path, capsys):
    from soccer_stats import cli

    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([{"created_at": "2026-11-21T14:45:20Z", "status": "in_progress"}]))
    base = ["close-watchdog", "--kind", "close", "--dispatched", "2026-11-21T14:45:00Z"]
    base += ["--kickoff", "2026-11-21T15:00+00:00", "--now", "2026-11-21T14:49:00Z"]
    cli.main(base + ["--runs", str(runs)])
    assert capsys.readouterr().out.strip() == "ok"
    runs.write_text("")  # gh api failed: no list
    cli.main(base + ["--runs", str(runs)])
    assert capsys.readouterr().out.strip() == "redispatch"
    cli.main(base + ["--runs", str(tmp_path / "missing.json")])
    assert capsys.readouterr().out.strip() == "redispatch"


# ---------- lineup runs and a busy publish queue (lead, 25 Nov) ----------


def test_lineup_run_is_sent_when_no_publish_run_is_going():
    at = T("2026-11-24 16:30")
    assert cr.lineup_decision(0, at, []) == (True, "")


def test_lineup_run_is_skipped_while_a_publish_run_is_going_or_waiting():
    at = T("2026-11-24 16:30")
    send, why = cr.lineup_decision(2, at, [])
    assert not send and why == "busy (2 running or waiting)"


def test_an_unreadable_runs_list_sends_the_lineup_run_with_no_close_or_settle_near():
    """24 Nov: the four lineup runs for the 17:45 kickoffs (16:30-17:15) were skipped on an
    unreadable runs list. With the 17:30 close run 15 min or more away from 16:30, 16:45 and
    17:00 they now go; 17:15 (a close 15 min later) does too; nothing planned is within 10."""
    planned = [(T("2026-11-24 17:30"), "close"), (T("2026-11-24 20:00"), "settle")]
    for at in ("16:30", "16:45", "17:00", "17:15"):
        send, why = cr.lineup_decision(None, T(f"2026-11-24 {at}"), planned)
        assert send and "sent anyway" in why and "unreadable after retry" in why


def test_an_unreadable_runs_list_skips_the_lineup_run_near_a_close_or_settle():
    planned = [(T("2026-11-24 17:30"), "close"), (T("2026-11-24 19:00"), "settle")]
    for at in ("17:20", "17:30", "17:40", "18:50", "19:10"):
        send, why = cr.lineup_decision(None, T(f"2026-11-24 {at}"), planned)
        assert not send and "a close or settle run is planned within 10 min" in why
    # Lineup, goalscorer and in-play dispatches nearby displace nothing.
    others = [
        (T("2026-11-24 17:25"), "goalscorer"),
        (T("2026-11-24 17:30"), "lineup"),
        (T("2026-11-24 17:28"), "inplay55"),
    ]
    assert cr.lineup_decision(None, T("2026-11-24 17:30"), others)[0]


def test_lineup_check_cli_reads_the_plan(tmp_path, capsys):
    import argparse
    import json

    from soccer_stats import cli

    plan = tmp_path / "plan.json"
    close = int(T("2026-11-24 17:30").timestamp())
    plan.write_text(json.dumps({"dispatch": [{"epoch": close, "kind": "close"}]}))

    def run(busy, at):
        a = argparse.Namespace(busy=busy, at=str(int(T(at).timestamp())), plan=str(plan))
        cli.cmd_lineup_check(a)
        return capsys.readouterr().out.rstrip("\n").split("\t")

    assert run("0", "2026-11-24 17:15") == ["send", ""]
    assert run("1", "2026-11-24 17:15") == ["skip", "busy (1 running or waiting)"]
    assert run("?", "2026-11-24 16:30")[0] == "send"
    assert run("?", "2026-11-24 17:25")[0] == "skip"
    # A missing plan file counts as nothing planned.
    a = argparse.Namespace(busy="?", at="2026-11-24T17:25Z", plan=str(tmp_path / "none.json"))
    cli.cmd_lineup_check(a)
    assert capsys.readouterr().out.startswith("send\t")


# ---------- a lagging runs list (lead, 3 Dec) ----------


def test_heartbeat_skips_on_its_own_recent_dispatch_when_the_runs_list_lags():
    """2 Dec 17:45-18:18: the runs list still said "last run 16:25" while publish ran every
    few minutes, and the heartbeat dispatched eight times. With the planner's own record
    (it dispatched the 17:45 close run) the heartbeat skips until 75 min after that."""
    lagging = "2026-12-02T16:25:41Z"
    own = "2026-12-02T17:45:00Z"
    for at in ("17:45:04", "17:49:04", "17:54:11", "18:08:10", "18:18:05", "18:59:00"):
        now = T(f"2026-12-02 {at}")
        assert cr.heartbeat_check(lagging, own, now) == "own"
    assert cr.heartbeat_check(lagging, own, T("2026-12-02 19:00")) == "due"  # 75 min on
    # No own record, or a bad one: the list alone decides, as before.
    assert cr.heartbeat_check(lagging, None, T("2026-12-02 17:49")) == "due"
    assert cr.heartbeat_check(lagging, "", T("2026-12-02 17:49")) == "due"
    assert cr.heartbeat_check(lagging, "not a time", T("2026-12-02 17:49")) == "due"
    # A fresh list says ok whatever the record holds.
    assert cr.heartbeat_check("2026-12-02T17:40:00Z", None, T("2026-12-02 17:49")) == "ok"


def test_watchdog_reads_the_list_again_before_resending():
    """2 Dec: the 17:45 close run (created 17:45:01) was missing from the lagging list at the
    17:49 watch, and the watchdog re-sent it. A second read a minute later that shows the
    run means nothing is re-sent ("found"); a second read still without it re-sends."""
    sent, kick, now = "2026-12-02T17:45:00Z", T("2026-12-02 18:00"), T("2026-12-02 17:49")
    stale = [{"created_at": "2026-12-02T16:25:41Z", "status": "completed", "conclusion": "success"}]
    caught_up = stale + [
        {"created_at": "2026-12-02T17:45:01Z", "status": "completed", "conclusion": "success"}
    ]
    assert cr.watchdog_verdict("close", sent, kick, stale, None, now) == "redispatch"
    assert cr.watchdog_verdict("close", sent, kick, stale, caught_up, now) == "found"
    assert cr.watchdog_verdict("close", sent, kick, stale, stale, now) == "redispatch"
    assert cr.watchdog_verdict("close", sent, kick, caught_up, None, now) == "ok"
    # A run created in the dispatch minute (WATCH_SKEW before it) counts as found.
    skew = [{"created_at": "2026-12-02T17:44:30Z", "status": "in_progress", "conclusion": None}]
    assert cr.watchdog_verdict("close", sent, kick, skew, None, now) == "ok"
    # Still missing on the second read, but the re-send would land under 4 min before
    # kickoff: nothing is re-sent ("ok"), and a late second read that shows it is "found".
    late = T("2026-12-02 17:55:30")
    assert cr.watchdog_verdict("close", sent, kick, stale, None, late) == "redispatch"
    assert cr.watchdog_verdict("close", sent, kick, stale, stale, late) == "ok"
    assert cr.watchdog_verdict("close", sent, kick, stale, caught_up, late) == "found"
    assert cr.watchdog_verdict("settle", sent, None, stale, stale, now) == "redispatch"


def test_heartbeat_and_watchdog_cli(tmp_path, capsys):
    import argparse
    import json

    from soccer_stats import cli

    hb = argparse.Namespace(
        workflow="publish",
        last="2026-12-02T16:25:41Z",
        own="2026-12-02T17:45:00Z",
        now="2026-12-02T17:54:00Z",
    )
    cli.cmd_publish_heartbeat(hb)
    assert capsys.readouterr().out.strip() == "own"
    hb.own = ""
    cli.cmd_publish_heartbeat(hb)
    assert capsys.readouterr().out.strip() == "due"

    stale, again = tmp_path / "runs.json", tmp_path / "again.json"
    stale.write_text(json.dumps([{"created_at": "2026-12-02T16:25:41Z", "status": "completed"}]))
    again.write_text(json.dumps([{"created_at": "2026-12-02T17:45:01Z", "status": "queued"}]))
    wd = argparse.Namespace(
        kind="close",
        dispatched="2026-12-02T17:45:00Z",
        kickoff="2026-12-02T18:00:00Z",
        runs=str(stale),
        runs_again="",
        now="2026-12-02T17:49:00Z",
    )
    cli.cmd_close_watchdog(wd)
    assert capsys.readouterr().out.strip() == "redispatch"
    wd.runs_again = str(again)
    cli.cmd_close_watchdog(wd)
    assert capsys.readouterr().out.strip() == "found"
    wd.runs_again = str(tmp_path / "missing.json")  # unreadable second read: still re-send
    cli.cmd_close_watchdog(wd)
    assert capsys.readouterr().out.strip() == "redispatch"


def test_newest_created_ignores_list_order():
    # 16-17 Dec: GitHub's list put the 13 Dec 18:05 run first while newer runs existed.
    runs = [
        {"created_at": "2026-12-13T18:05:02Z", "conclusion": "success"},
        {"created_at": "2026-12-17T07:21:26Z", "conclusion": "success"},
        {"created_at": "2026-12-17T06:06:06Z", "conclusion": "success"},
    ]
    assert cr.newest_created(runs) == "2026-12-17T07:21:26Z"


def test_stale_first_entry_with_a_newer_run_is_not_due():
    runs = [
        {"created_at": "2026-12-13T18:05:02Z", "conclusion": "success"},
        {"created_at": "2026-12-17T07:21:26Z", "conclusion": None},  # queued or running
    ]
    now = pd.Timestamp("2026-12-17T08:06:39Z")
    assert cr.heartbeat_due(runs[0]["created_at"], now)  # the old reading said due...
    last = cr.newest_created(runs)
    assert not cr.heartbeat_due(last, now)  # ...the newest run says not
    assert cr.heartbeat_check(last, None, now) == "ok"  # even with no own dispatch on record


def test_newest_created_skips_cancelled_runs_for_caches():
    runs = [
        {"created_at": "2026-12-10T04:23:00Z", "conclusion": "success"},
        {"created_at": "2026-12-11T04:23:00Z", "conclusion": "cancelled"},
        {"created_at": "2026-12-07T04:23:00Z", "conclusion": "success"},
    ]
    assert cr.newest_created(runs) == "2026-12-11T04:23:00Z"
    assert cr.newest_created(runs, skip_cancelled=True) == "2026-12-10T04:23:00Z"
    now = pd.Timestamp("2026-12-13T12:00:00Z")  # 80 h after the newest run not cancelled
    assert not cr.caches_due(cr.newest_created(runs, skip_cancelled=True), now)
    assert cr.caches_due(cr.newest_created(runs, skip_cancelled=True), now + pd.Timedelta(hours=5))


def test_newest_created_with_none_or_bad_rows():
    assert cr.newest_created([]) == ""
    assert cr.newest_created(None) == ""
    rows = [{"created_at": ""}, {"created_at": "not a time"}, "x", {"conclusion": "success"}]
    assert cr.newest_created(rows) == ""
    assert cr.newest_created([{"created_at": "2026-12-17 07:21"}, *rows]) == "2026-12-17 07:21"
    only_cancelled = [{"created_at": "2026-12-17T07:21:26Z", "conclusion": "cancelled"}]
    assert cr.newest_created(only_cancelled, skip_cancelled=True) == ""


def test_newest_run_cli(tmp_path, capsys):
    from soccer_stats import cli

    f = tmp_path / "runs.json"
    f.write_text(
        json.dumps(
            [
                {"created_at": "2026-12-13T18:05:02Z", "conclusion": "success"},
                {"created_at": "2026-12-17T07:21:26Z", "conclusion": "cancelled"},
            ]
        )
    )
    cli.main(["newest-run", "--runs", str(f)])
    assert capsys.readouterr().out.strip() == "2026-12-17T07:21:26Z"
    cli.main(["newest-run", "--runs", str(f), "--skip-cancelled"])
    assert capsys.readouterr().out.strip() == "2026-12-13T18:05:02Z"
    cli.main(["newest-run", "--runs", str(tmp_path / "missing.json")])
    assert capsys.readouterr().out.strip() == "?"
    f.write_text("{}")
    cli.main(["newest-run", "--runs", str(f)])
    assert capsys.readouterr().out.strip() == "?"


def test_stale_read_after_a_newer_one_is_not_due():
    # 17 Dec 17:38: GitHub's whole list was stale (newest 13:12) though a 16:39 run existed.
    seen = cr.newest_created([{"created_at": "2026-12-17T16:39:38Z", "conclusion": None}])
    stale = [
        {"created_at": "2026-12-17T13:12:15Z", "conclusion": "success"},
        {"created_at": "2026-12-17T11:53:31Z", "conclusion": "success"},
    ]
    now = pd.Timestamp("2026-12-17T17:38:09Z")
    assert cr.heartbeat_due(cr.newest_created(stale), now)  # the stale read alone is due
    last = cr.newest_created(stale, also=[seen, ""])
    assert last == "2026-12-17T16:39:38Z"
    assert cr.heartbeat_check(last, None, now) == "ok"


def test_own_dispatch_counts_as_seen_and_blanks_are_ignored():
    stale = [{"created_at": "2026-12-17T13:12:15Z"}]
    assert cr.newest_created(stale, also=["", None, "2026-12-17T15:47:13Z"]) == (
        "2026-12-17T15:47:13Z"
    )
    assert cr.newest_created([], also=[""]) == ""  # a new planner with no memory
    assert cr.newest_created([], also=["2026-12-17T15:47:13Z"]) == "2026-12-17T15:47:13Z"
    # Cancelled runs stay out for caches, but a time it dispatched itself always counts.
    runs = [{"created_at": "2026-12-14T04:23:00Z", "conclusion": "cancelled"}]
    assert cr.newest_created(runs, skip_cancelled=True, also=["2026-12-11T04:23:00Z"]) == (
        "2026-12-11T04:23:00Z"
    )


def test_newest_run_cli_also(tmp_path, capsys):
    from soccer_stats import cli

    f = tmp_path / "runs.json"
    f.write_text(json.dumps([{"created_at": "2026-12-17T13:12:15Z", "conclusion": "success"}]))
    cli.main(["newest-run", "--runs", str(f), "--also", "", "--also", "2026-12-17T16:39:38Z"])
    assert capsys.readouterr().out.strip() == "2026-12-17T16:39:38Z"
    cli.main(["newest-run", "--runs", str(f), "--also", ""])
    assert capsys.readouterr().out.strip() == "2026-12-17T13:12:15Z"
