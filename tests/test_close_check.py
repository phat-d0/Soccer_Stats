import numpy as np
import pandas as pd

from soccer_stats import close_check as cc


def _hist(rows):
    """dk_price_backtest.load_books' shape from (home, away, kickoff, snapshot_ts, pinnacle)."""
    out = []
    for home, away, ko, ts, pin in rows:
        books = {"pinnacle": {**pin, "last_update": ts}} if pin else {"draftkings": {}}
        out.append(
            {
                "at": pd.Timestamp(ts),
                "snapshot_ts": pd.Timestamp(ts),
                "kickoff": pd.Timestamp(ko),
                "home": home,
                "away": away,
                "books": books,
            }
        )
    return pd.DataFrame(out)


def _merged():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-09-02", "2023-09-02", "2021-09-04"]),
            "season": ["2324", "2324", "2122"],
            "home": ["A", "C", "A"],
            "away": ["B", "D", "B"],
            "home_goals": [1, 0, 2],
            "away_goals": [0, 0, 1],
            "p_home": [0.5, 0.4, 0.5],
            "p_draw": [0.25, 0.3, 0.25],
            "p_away": [0.25, 0.3, 0.25],
            "odds_home": [2.0, 2.4, 2.0],
            "odds_draw": [3.5, 3.2, 3.5],
            "odds_away": [3.8, 3.0, 3.8],
            "close_home": [1.95, np.nan, 2.0],
            "close_draw": [3.6, np.nan, 3.5],
            "close_away": [3.9, np.nan, 3.8],
        }
    )


def test_api_close_is_the_close_snapshot_quote_and_both_needs_both():
    pin = {"home": 1.9, "draw": 3.7, "away": 4.0}
    hist = _hist(
        [
            (
                "A",
                "B",
                "2023-09-02T14:00Z",
                "2023-08-31T14:00Z",
                {"home": 2.1, "draw": 3.4, "away": 3.5},
            ),
            ("A", "B", "2023-09-02T14:00Z", "2023-09-02T13:55Z", pin),
            ("A", "B", "2023-09-02T14:00Z", "2023-09-02T14:05Z", {"home": 9, "draw": 9, "away": 9}),
            ("C", "D", "2023-09-02T14:00Z", "2023-09-02T13:55Z", pin),  # A missing for C v D
        ]
    )
    api = cc.api_closes(_merged(), hist)
    assert len(api) == 2  # the 2021/22 match is outside SEASONS
    row = api[api["home"] == "A"].iloc[0]
    assert (row["api_home"], row["api_draw"], row["api_away"]) == (1.9, 3.7, 4.0)
    df = cc.both_closes(_merged(), api)
    assert len(df) == 1 and df.iloc[0]["home"] == "A"
    b = cc.with_close(df, "B")
    assert b.iloc[0]["close_home"] == 1.9 and df.iloc[0]["close_home"] == 1.95


def _rows(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    mk = rng.dirichlet([4, 3, 3], size=n)
    model = np.clip(mk + rng.normal(0, 0.02, size=(n, 3)), 0.02, None)
    model = model / model.sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in mk])
    mk2 = np.clip(mk + shift, 0.01, None)
    mk2 = mk2 / mk2.sum(1, keepdims=True)
    date = pd.date_range("2022-08-01", periods=n, freq="D")

    def frame(m):
        return pd.DataFrame(
            {
                "date": date,
                **{f"mkt_{k}": m[:, i] for i, k in enumerate(cc.H2H)},
                **{f"p_{k}": model[:, i] for i, k in enumerate(cc.H2H)},
                "y": y,
            }
        )

    return frame(mk), frame(mk2)


def test_identical_closes_agree_on_coefficients_and_sigma():
    ra, rb = _rows(600, 1)
    c = cc.coef_measures(ra, rb, n_boot=30)
    assert all(abs(c["diff"][k]["point"]) < 1e-9 for k in cc.COEF_NAMES)
    assert abs(c["sigma_ratio"]["point"] - 1) < 1e-9
    lean = {"common_share": 1.0, "clv_diff_ci95": [-0.001, 0.001]}
    assert cc.verdict(c, lean)["agree"]


def test_verdict_names_each_failed_condition():
    coef = {
        "diff": {
            "a_draw": {"point": 0.0, "ci95": [-0.1, 0.1]},
            "a_away": {"point": 0.0, "ci95": [-0.1, 0.1]},
            "b": {"point": 0.15, "ci95": [0.05, 0.25]},
            "c": {"point": 0.0, "ci95": [-0.1, 0.1]},
        },
        "sigma_ratio": {"point": 1.2, "ci95": [1.1, 1.3]},
    }
    v = cc.verdict(coef, {"common_share": 0.8, "clv_diff_ci95": [-0.01, 0.01]})
    assert not v["agree"]
    assert set(v["failed"]) == {
        "b_range_includes_0",
        "b_under_0.1",
        "sigma_range_includes_1",
        "sigma_within_band",
        "picks_common_0.9",
    }


def test_lean_measures_count_common_picks_and_pair_the_clv():
    def bets(rows):
        return pd.DataFrame(rows, columns=["key", "market", "clv"])

    a = bets([["k1", "home", 0.02], ["k2", "away", -0.01], ["k3", "draw", 0.0]])
    b = bets([["k1", "home", 0.02], ["k2", "away", -0.01], ["k4", "home", -0.05]])
    m = cc.lean_measures(a, b, ["k1", "k2", "k3", "k4", "k5"], n_boot=200)
    assert (m["picks_A"], m["picks_B"], m["common"], m["union"]) == (3, 3, 2, 4)
    assert m["common_share"] == 0.5
    assert m["clv_diff"] == m["clv_B"] - m["clv_A"]
    assert m["clv_diff_ci95"][0] <= m["clv_diff"] <= m["clv_diff_ci95"][1]
