"""Pinnacle's close: football-data's against our own (lead, 9 Dec; 0 credits, no key).

The method, the measures and the agreement rule were written into docs/leagues.md
("Pinnacle's close: football-data's against our own") before this code. In short: on the
eight domestic leagues' matches of 2022/23-2024/25 that hold both closes,

* (A) football-data's Pinnacle close (PSCH/PSCD/PSCA) and
* (B) the API close: Pinnacle's h2h in the bought ten-book history's close snapshot
  (1-5 min before the first kickoff of its 15-minute group), taken by
  dk_price_backtest.quote (at most 6 h old),

both made Shin-fair, are compared on (1) the prices (descriptive), (2) the blend
coefficients fitted on each (match_calibration.league_fit, fit date 2025-07-01), (3) sigma
and sigma_dnb, and (4) the Lean picks of lean_backtest.walk_forward at Pinnacle's early price
with every 28-day fit on A or on B, CLV judged against A for both. One match bootstrap
(N_BOOT draws, SEED) per comparison. The pooled agreement rule is `verdict`.

The model chances are fit-match-blends': backtest.walk_forward from 2022-07-01 (burn-in two
seasons, the league's live ratings ridge, xG weight 0.7, 0 for E1-E3), via cli._early_preds.

CLI: `python -m soccer_stats.close_check [--leagues ...] [--json PATH]`; `odds-check.yml`
`task=close-check`. Log line `CLOSE_CHECK_JSON`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soccer_stats import dk_price_backtest as dpb
from soccer_stats import lean_backtest as lb
from soccer_stats import match_calibration as mc
from soccer_stats.data import PIN_CLOSE
from soccer_stats.odds import devig_shin

H2H = mc.H2H
LEAGUES = ("E0", "SP1", "D1", "I1", "F1", "E1", "E2", "E3")
FROM_SEASON = 2022
BURN_IN = 2
SEASONS = ("2223", "2324", "2425")
FIT_DATE = "2025-07-01"
N_BOOT = 2000
SEED = 0
COEF_NAMES = ("a_draw", "a_away", "b", "c")
# The agreement rule (docs/leagues.md, written before any run).
COEF_TOL = 0.10  # b and c: |B - A| under this, and the range of B - A includes 0
SIGMA_BAND = (0.90, 1.10)  # sigma: B/A within this, and its range includes 1
COMMON_MIN = 0.90  # Lean: at least this share of the union of picks common to both


def api_closes(merged: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Per predicted match in SEASONS: Pinnacle's 1X2 in the history's close snapshot
    (`api_<side>`, quoted), as dk_price_backtest.candidates finds a match (both names, the
    kickoff within a day of football-data's date). Matches without one are left out."""
    cols = ["season", "home", "away", *[f"api_{m}" for m in H2H]]
    if merged.empty or hist.empty:
        return pd.DataFrame(columns=cols)
    by_pair = {k: g.sort_values("snapshot_ts") for k, g in hist.groupby(["home", "away"])}
    rows = []
    pool = merged[merged["season"].astype(str).isin(SEASONS)]
    for r in pool.to_dict("records"):
        g = by_pair.get((r["home"], r["away"]))
        if g is None:
            continue
        day = pd.Timestamp(r["date"]).date()
        near = g[(g["kickoff"].dt.date - day).abs() <= pd.Timedelta(days=1)]
        if near.empty:
            continue
        kickoff = near["kickoff"].mode().iloc[0]
        pin = dpb.quote(near, kickoff, dpb.SHARP)
        if pin is None:
            continue
        rows.append(
            {
                "season": str(r["season"]),
                "home": r["home"],
                "away": r["away"],
                **{f"api_{m}": pin[m] for m in H2H},
            }
        )
    return pd.DataFrame(rows, columns=cols)


def both_closes(merged: pd.DataFrame, api: pd.DataFrame) -> pd.DataFrame:
    """The matches in SEASONS with the model's chances, the result, football-data's
    Pinnacle close (close_<side>, A) and the API close (api_<side>, B), all priced."""
    if merged.empty or api.empty:
        return merged.iloc[0:0].assign(**{f"api_{m}": [] for m in H2H})
    m = merged.assign(season=merged["season"].astype(str))
    m = m[m["season"].isin(SEASONS)]
    df = m.merge(api.drop_duplicates(["season", "home", "away"]), on=["season", "home", "away"])
    keep = lb._priced(df, PIN_CLOSE) & lb._priced(df, [f"api_{x}" for x in H2H])
    keep &= df[[f"p_{x}" for x in H2H]].notna().all(axis=1).to_numpy()
    keep &= df[["home_goals", "away_goals"]].notna().all(axis=1).to_numpy()
    return df[keep].sort_values("date").reset_index(drop=True)


def with_close(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """`df` with close_<side> set to football-data's ("A", as is) or the API's ("B")."""
    if which == "A":
        return df
    out = df.copy()
    for m in H2H:
        out[f"close_{m}"] = out[f"api_{m}"]
    return out


def training(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """match_calibration.training_rows on close A or B, one row per match in df's order."""
    rows = mc.training_rows(with_close(df, which), "h2h")
    if len(rows) != len(df):
        raise ValueError(f"training rows dropped matches ({len(rows)} of {len(df)})")
    return rows


def _fair(df: pd.DataFrame, cols) -> np.ndarray:
    return np.vstack([devig_shin(r) for r in df[list(cols)].to_numpy(dtype=float)])


def _range(values: np.ndarray) -> list[float] | None:
    v = values[np.isfinite(values)]
    if len(v) < 2:
        return None
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


def price_measures(df: pd.DataFrame, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """Descriptive: mean |B - A| of each outcome's Shin-fair chance, mean B - A, and the 1X2
    log loss of A and B on the results with the paired difference's range."""
    if df.empty:
        return {"matches": 0}
    a = _fair(df, PIN_CLOSE)
    b = _fair(df, [f"api_{m}" for m in H2H])
    y = mc.outcome_index(df["home_goals"], df["away_goals"], "h2h")
    la, lbb = _ll(a, y), _ll(b, y)
    d = lbb - la
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    return {
        "matches": len(df),
        "mean_abs_diff": {
            m: round(float(np.abs(b - a)[:, i].mean()), 5) for i, m in enumerate(H2H)
        },
        "mean_diff": {m: round(float((b - a)[:, i].mean()), 5) for i, m in enumerate(H2H)},
        "log_loss": {"A": float(la.mean()), "B": float(lbb.mean())},
        "log_loss_diff": float(d.mean()),
        "log_loss_diff_ci95": _range(d[idx].mean(axis=1)),
    }


def _fit_all(rows: pd.DataFrame) -> tuple[list | None, float | None, float | None]:
    mk = rows[[f"mkt_{m}" for m in H2H]]
    pc = rows[[f"p_{m}" for m in H2H]]
    coef = mc.fit(mk, pc, rows["y"])
    return coef, mc.sigma(coef, mk, pc), mc.sigma_dnb(coef, mk, pc)


def coef_measures(
    ra: pd.DataFrame, rb: pd.DataFrame, seed: int = SEED, n_boot: int = N_BOOT
) -> dict:
    """league_fit on A and on B (fit date FIT_DATE), each coefficient's B - A and sigma's
    and sigma_dnb's B / A, with ranges from one match bootstrap shared by A and B."""
    fa, fb = mc.league_fit(ra, FIT_DATE), mc.league_fit(rb, FIT_DATE)
    out = {
        "matches": len(ra),
        "A": {k: fa.get(k) for k in ("coef", "sigma", "sigma_dnb", "matches")},
        "B": {k: fb.get(k) for k in ("coef", "sigma", "sigma_dnb", "matches")},
    }
    if fa.get("coef") is None or fb.get("coef") is None:
        out["error"] = "too few matches for a fit"
        return out
    cut = pd.Timestamp(FIT_DATE)
    ra = ra[pd.to_datetime(ra["date"]) < cut].reset_index(drop=True)
    rb = rb[pd.to_datetime(rb["date"]) < cut].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n = len(ra)
    diffs, ratios, ratios_dnb = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ca, sa, da = _fit_all(ra.iloc[idx])
        cb, sb, db = _fit_all(rb.iloc[idx])
        if ca is None or cb is None:
            continue
        diffs.append(np.array(cb[:4]) - np.array(ca[:4]))
        ratios.append(sb / sa if sa and sb else np.nan)
        ratios_dnb.append(db / da if da and db else np.nan)
    diffs = np.array(diffs)
    out["diff"] = {
        k: {
            "point": float(fb["coef"][i] - fa["coef"][i]),
            "ci95": _range(diffs[:, i]) if len(diffs) else None,
        }
        for i, k in enumerate(COEF_NAMES)
    }
    out["sigma_ratio"] = {
        "point": float(fb["sigma"] / fa["sigma"]),
        "ci95": _range(np.array(ratios, dtype=float)),
    }
    if fa.get("sigma_dnb") and fb.get("sigma_dnb"):
        out["sigma_dnb_ratio"] = {
            "point": float(fb["sigma_dnb"] / fa["sigma_dnb"]),
            "ci95": _range(np.array(ratios_dnb, dtype=float)),
        }
    out["draws"] = len(diffs)
    return out


def lean_bets(df: pd.DataFrame, league: str) -> dict:
    """Lean's walk-forward picks at Pinnacle's early price with every fit on A, then on B;
    the target (and so every CLV) is A's close."""
    target = lb.target_rows(df)
    out = {}
    for which in ("A", "B"):
        scored, fits = lb.walk_forward(training(df, which), target)
        b = lb.bets(scored, league)
        out[which] = b.assign(
            key=league + "|" + b["date"].astype(str) + "|" + b["home"] + "|" + b["away"]
        )
        out[f"fits_{which}"] = len(fits)
    out["targets"] = (
        league
        + "|"
        + pd.to_datetime(target["date"]).dt.date.astype(str)
        + "|"
        + target["home"]
        + "|"
        + target["away"]
    ).tolist()
    return out


def lean_measures(a: pd.DataFrame, b: pd.DataFrame, targets, seed=SEED, n_boot=N_BOOT) -> dict:
    """Picks under each, the share common to both (same match and side; common ÷ union),
    and each's mean CLV against A's close with the paired difference B - A, resampling the
    candidate matches."""
    pa = set(zip(a["key"], a["market"], strict=True)) if len(a) else set()
    pb = set(zip(b["key"], b["market"], strict=True)) if len(b) else set()
    union = pa | pb
    out = {
        "picks_A": len(pa),
        "picks_B": len(pb),
        "common": len(pa & pb),
        "union": len(union),
        "common_share": len(pa & pb) / len(union) if union else None,
    }
    ca = pd.to_numeric(a["clv"], errors="coerce") if len(a) else pd.Series(dtype=float)
    cb = pd.to_numeric(b["clv"], errors="coerce") if len(b) else pd.Series(dtype=float)
    out["clv_A"] = float(ca.mean()) if ca.notna().any() else None
    out["clv_B"] = float(cb.mean()) if cb.notna().any() else None
    keys = sorted(set(targets))
    if not keys or ca.notna().sum() < 2 or cb.notna().sum() < 2:
        return out
    pos = {k: i for i, k in enumerate(keys)}
    ia = np.array([pos[k] for k in a["key"]])[ca.notna().to_numpy()]
    ib = np.array([pos[k] for k in b["key"]])[cb.notna().to_numpy()]
    va, vb = ca.dropna().to_numpy(), cb.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
        wa, wb = w[ia], w[ib]
        if wa.sum() == 0 or wb.sum() == 0:
            continue
        d.append((vb * wb).sum() / wb.sum() - (va * wa).sum() / wa.sum())
    out["clv_diff"] = out["clv_B"] - out["clv_A"]
    out["clv_diff_ci95"] = _range(np.array(d))
    return out


def _covers(ci, x) -> bool:
    return bool(ci) and ci[0] <= x <= ci[1]


def verdict(coef: dict, lean: dict) -> dict:
    """The pooled agreement rule. Every condition must hold."""
    checks = {}
    d = coef.get("diff") or {}
    for k in ("b", "c"):
        v = d.get(k) or {}
        checks[f"{k}_range_includes_0"] = _covers(v.get("ci95"), 0.0)
        checks[f"{k}_under_{COEF_TOL:g}"] = (
            v.get("point") is not None and abs(v["point"]) < COEF_TOL
        )
    for k in ("a_draw", "a_away"):
        checks[f"{k}_range_includes_0"] = _covers((d.get(k) or {}).get("ci95"), 0.0)
    s = coef.get("sigma_ratio") or {}
    checks["sigma_range_includes_1"] = _covers(s.get("ci95"), 1.0)
    checks["sigma_within_band"] = s.get("point") is not None and (
        SIGMA_BAND[0] <= s["point"] <= SIGMA_BAND[1]
    )
    share = lean.get("common_share")
    checks[f"picks_common_{COMMON_MIN:g}"] = share is not None and share >= COMMON_MIN
    checks["clv_diff_range_includes_0"] = _covers(lean.get("clv_diff_ci95"), 0.0)
    return {
        "agree": all(checks.values()),
        "checks": checks,
        "failed": [k for k, v in checks.items() if not v],
        "rule": "docs/leagues.md \"Pinnacle's close: football-data's against our own\"",
    }


def league_frame(code: str):
    """(both_closes frame, unmatched feed names) for one league."""
    from soccer_stats.cli import _early_preds

    preds, pins, _ = _early_preds(code, FROM_SEASON, BURN_IN)
    merged = lb.with_pinnacle(preds, pins)
    known = set(preds["home"]) | set(preds["away"]) if len(preds) else set()
    hist = dpb.load_books(code, known)
    api = api_closes(merged, hist)
    return (
        both_closes(merged, api),
        dpb.unmatched_names(code, known),
        len(merged[merged["season"].astype(str).isin(SEASONS)]),
    )


def counts(leagues=LEAGUES) -> dict:
    """Counts only, for a dry run of the pipeline: per league the predicted matches in
    SEASONS, those with both closes, and the unmatched feed names. No price, fit or result
    is compared."""
    out = {}
    for code in leagues:
        try:
            df, unmatched, predicted = league_frame(code)
            out[code] = {"predicted": predicted, "both": len(df), "unmatched_names": unmatched}
        except Exception as exc:  # noqa: BLE001
            out[code] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def run(leagues=LEAGUES, n_boot: int = N_BOOT) -> dict:
    out = {"seasons": list(SEASONS), "fit_date": FIT_DATE, "draws": n_boot, "leagues": {}}
    frames, rows_a, rows_b, all_a, all_b, targets = [], [], [], [], [], []
    for code in leagues:
        try:
            df, unmatched, predicted = league_frame(code)
            ra, rb = training(df, "A"), training(df, "B")
            lean = lean_bets(df, code)
            out["leagues"][code] = {
                "predicted": predicted,
                "both": len(df),
                "unmatched_names": unmatched,
                "prices": price_measures(df, n_boot=n_boot),
                "coef": coef_measures(ra, rb, n_boot=n_boot),
                "lean": lean_measures(lean["A"], lean["B"], lean["targets"], n_boot=n_boot),
                "fits": {"A": lean["fits_A"], "B": lean["fits_B"]},
            }
            frames.append(df)
            rows_a.append(ra)
            rows_b.append(rb)
            all_a.append(lean["A"])
            all_b.append(lean["B"])
            targets += lean["targets"]
        except Exception as exc:  # one league failing never costs the others
            out["leagues"][code] = {"error": f"{type(exc).__name__}: {exc}"}
    if frames:
        pooled = pd.concat(frames, ignore_index=True)
        pa, pb = pd.concat(all_a, ignore_index=True), pd.concat(all_b, ignore_index=True)
        coef = coef_measures(
            pd.concat(rows_a, ignore_index=True),
            pd.concat(rows_b, ignore_index=True),
            n_boot=n_boot,
        )
        lean = lean_measures(pa, pb, targets, n_boot=n_boot)
        out["pooled"] = {
            "both": len(pooled),
            "prices": price_measures(pooled, n_boot=n_boot),
            "coef": coef,
            "lean": lean,
        }
        out["verdict"] = verdict(coef, lean)
    return out


def _fmt(v, nd=4):
    return "–" if v is None else f"{v:+.{nd}f}"


def _ci(ci, nd=4):
    return "–" if not ci else f"{ci[0]:+.{nd}f} to {ci[1]:+.{nd}f}"


def lines(res: dict) -> list[str]:
    out = []
    parts = [(c, v) for c, v in res["leagues"].items()]
    if res.get("pooled"):
        parts.append(("Pooled", res["pooled"]))
    for name, v in parts:
        if v.get("error"):
            out.append(f"{name}: failed ({v['error']})")
            continue
        p, c, le = v["prices"], v["coef"], v["lean"]
        out.append(
            f"{name}: {v['both']} matches with both closes"
            + (f" of {v['predicted']} predicted" if "predicted" in v else "")
            + f"; mean |B-A| home {p['mean_abs_diff']['home']:.4f} draw "
            f"{p['mean_abs_diff']['draw']:.4f} away {p['mean_abs_diff']['away']:.4f}; "
            f"log loss B-A {_fmt(p['log_loss_diff'], 5)} ({_ci(p['log_loss_diff_ci95'], 5)})"
        )
        if c.get("diff"):
            out.append(
                "  coefficients B-A: "
                + "; ".join(
                    f"{k} {_fmt(c['diff'][k]['point'])} ({_ci(c['diff'][k]['ci95'])})"
                    for k in COEF_NAMES
                )
                + f"; sigma B/A {c['sigma_ratio']['point']:.3f} ("
                + _ci(c["sigma_ratio"]["ci95"], 3)
                + ")"
                + (
                    f"; sigma_dnb B/A {c['sigma_dnb_ratio']['point']:.3f} "
                    f"({_ci(c['sigma_dnb_ratio']['ci95'], 3)})"
                    if c.get("sigma_dnb_ratio")
                    else ""
                )
            )
        else:
            out.append(f"  coefficients: {c.get('error')}")
        share = le.get("common_share")
        out.append(
            f"  Lean picks A {le['picks_A']}, B {le['picks_B']}, common {le['common']} of "
            f"{le['union']} ({'–' if share is None else f'{share:.1%}'}); CLV vs A's close "
            f"A {_fmt(le.get('clv_A'))} B {_fmt(le.get('clv_B'))}, B-A "
            f"{_fmt(le.get('clv_diff'))} ({_ci(le.get('clv_diff_ci95'))})"
        )
    if res.get("verdict"):
        v = res["verdict"]
        out.append(
            "Verdict: "
            + ("AGREE" if v["agree"] else "DO NOT AGREE")
            + ("" if v["agree"] else " (failed: " + ", ".join(v["failed"]) + ")")
        )
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--leagues", nargs="+", default=list(LEAGUES))
    ap.add_argument("--draws", type=int, default=N_BOOT)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument(
        "--counts-only", action="store_true", help="match counts only; nothing is compared"
    )
    args = ap.parse_args(argv)
    if args.counts_only:
        print("CLOSE_CHECK_COUNTS_JSON " + json.dumps(counts(args.leagues)))
        return
    res = run(args.leagues, args.draws)
    for line in lines(res):
        print(line)
    print("CLOSE_CHECK_JSON " + json.dumps(res, default=float))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
