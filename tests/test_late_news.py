"""Late team news counts: moments, the close run and triggers (no close or result read)."""

import json

from soccer_stats.lab import late_news as ln

KO = "2026-11-21T15:00:00+00:00"


def _book(book, dl, prices, fair):
    return {
        "league": "E0",
        "home": "A",
        "away": "B",
        "kickoff": KO,
        "market": "h2h",
        "book": book,
        "prices": prices,
        "fair": fair,
        "downloaded_at": dl,
    }


def _write(tmp_path, news, books):
    (tmp_path / "team_news").mkdir()
    (tmp_path / "odds_log").mkdir()
    (tmp_path / "team_news" / "E0_2026-11.jsonl").write_text("\n".join(json.dumps(r) for r in news))
    (tmp_path / "odds_log" / "E0_books_2026-11.jsonl").write_text(
        "\n".join(json.dumps(r) for r in books)
    )


def _news(side, at):
    return {
        "league": "E0",
        "home": "A",
        "away": "B",
        "kickoff": KO,
        "side": side,
        "first_confirmed_at": at,
    }


FAIR0 = {"home": 0.50, "draw": 0.25, "away": 0.25}
FAIR1 = {"home": 0.53, "draw": 0.24, "away": 0.23}
DK = {"home": 1.90, "draw": 3.6, "away": 3.6}


def _rows(dk_entry, fair_entry=FAIR1, close_dl="2026-11-21T14:45:30+00:00"):
    out = []
    for dl, fair, dk in (
        ("2026-11-21T14:00:30+00:00", FAIR0, DK),  # before the XI
        ("2026-11-21T14:30:30+00:00", fair_entry, dk_entry),  # entry
        (close_dl, fair_entry, dk_entry),  # the close run
    ):
        out.append(_book("pinnacle", dl, {"home": 1.9, "draw": 4, "away": 4}, fair))
        out.append(_book("draftkings", dl, dk, {}))
    return out


def test_usable_match_and_its_entry_moment(tmp_path):
    news = [_news("home", "2026-11-21T14:01:00+00:00"), _news("away", "2026-11-21T14:01:00+00:00")]
    _write(tmp_path, news, _rows(dict(DK)))
    res = ln.counts(tmp_path, "2026-11-20T00:00:00Z")
    assert res["usable"] == 1
    assert res["entry_moments"] == {"1": 1}  # the close run is never an entry
    assert res["lag_xi_to_entry_min"]["p50"] == 29.5
    assert res["pinnacle_moved_dk_unchanged"] == 1


def test_a_run_that_first_sees_the_xi_counts_as_before_it(tmp_path):
    # ESPN is checked after the run's odds download, so prices downloaded in that run are pre-news.
    news = [_news("home", "2026-11-21T14:30:40+00:00")]
    _write(tmp_path, news, _rows(dict(DK)))
    res = ln.counts(tmp_path, "2026-11-20T00:00:00Z")
    assert res["usable"] == 0  # only the close run comes after the XI


def test_trigger_needs_dk_at_or_above_pinnacle_fair(tmp_path):
    news = [_news("home", "2026-11-21T14:01:00+00:00")]
    _write(tmp_path, news, _rows(dict(DK)))  # 1.90 x 0.53 - 1 = +0.7%
    res = ln.counts(tmp_path, "2026-11-20T00:00:00Z")
    assert res["triggers"]["0.00"]["matches"] == 1
    assert res["triggers"]["0.01"]["matches"] == 0
    other = tmp_path / "moved"
    other.mkdir()
    # DraftKings moved from 1.90 to 1.80 after the XI: it reacted, so no trigger.
    _write(other, news, _rows(dict(DK, home=1.80)))
    assert ln.counts(other, "2026-11-20T00:00:00Z")["triggers"]["0.00"]["matches"] == 0


def test_no_close_or_result_field_is_read(tmp_path):
    news = [_news("home", "2026-11-21T14:01:00+00:00")]
    rows = _rows(dict(DK))
    for r in rows:
        r["clv"] = float("nan")
        r["result"] = "poison"
    _write(tmp_path, news, rows)
    assert ln.counts(tmp_path, "2026-11-20T00:00:00Z")["usable"] == 1
