import pandas as pd

from soccer_stats import close_gap as cg
from soccer_stats.odds_history import snapshot_path


def _csv(rows):
    return pd.DataFrame(rows, columns=["Date", "Time", "FTR", "PSCH", "PSCD", "PSCA"])


def test_matches_reads_kickoffs_and_close_presence():
    raw = _csv(
        [
            ["10/01/2026", "15:00", "H", 2.0, 3.4, 3.9],  # winter: UK = UTC
            ["10/08/2026", "15:00", "A", None, None, None],  # summer: UK = UTC + 1
            ["11/08/2026", "20:00", None, None, None, None],  # not played yet
        ]
    )
    ms = cg.matches(raw)
    assert len(ms) == 2
    assert ms["kickoff"].tolist() == [
        pd.Timestamp("2026-01-10T15:00Z"),
        pd.Timestamp("2026-08-10T14:00Z"),
    ]
    assert ms["pinnacle_close"].tolist() == [True, False]


def test_league_gap_counts_windows_groups_and_the_cache(tmp_path):
    raw = _csv(
        [
            ["03/01/2026", "15:00", "H", 2.0, 3.4, 3.9],  # has a close
            ["17/01/2026", "15:00", "H", None, None, None],
            ["17/01/2026", "15:00", "D", None, None, None],  # same group: one snapshot
            ["17/01/2026", "17:30", "A", None, None, None],
            ["15/08/2026", "15:00", "H", None, None, None],
            ["31/10/2026", "15:00", "H", None, None, None],  # after the log's start: not a gap
        ]
    )
    ms = cg.matches(raw)
    held_at = cg.plan([pd.Timestamp("2026-01-17T15:00Z")])["at"].iloc[0]
    path = snapshot_path("E0", held_at, tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    g = cg.league_gap("E0", [ms], tmp_path)
    assert g["played"] == 5 and g["missing"] == 4
    assert (g["snapshots"], g["held"], g["to_buy"]) == (3, 1, 2)
    assert g["credits"] == 2 * cg.TEN_BOOKS_COST
    by = {w["window"]: w for w in g["windows"]}
    assert by["Jan-Jun 2026"]["missing"] == 3 and by["Jan-Jun 2026"]["snapshots"] == 2
    assert by["Jul-27 Oct 2026"]["missing"] == 1
    assert g["last_with_close"].startswith("2026-01-03")


def test_timing_sample_plans_minus_25_and_minus_15():
    ks = [pd.Timestamp("2024-09-14T14:00Z"), pd.Timestamp("2024-09-14T14:10Z")]
    p = cg.plan(ks, cg.TIMING_MINUTES)
    ats = {kind: set(g["at"]) for kind, g in p.groupby("kind")}
    assert ats == {
        "m25": {pd.Timestamp("2024-09-14T13:35Z")},
        "m15": {pd.Timestamp("2024-09-14T13:45Z")},
    }
