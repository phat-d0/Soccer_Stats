# Research lab: rules and the match-model bake-off

Owner: the research-lab agent. This file holds the lab's rules, the pre-registration of each
experiment (written and committed before it runs) and the results. The research log for
signals and markets stays in `docs/edge.md`.

## The harness (`src/soccer_stats/lab/`)

- `harness.py`, generic: one row per event (a match or a player line) with a time.
  - `walk_forward`: refit on all earlier rows every 28 days and predict the next block.
  - `nested`: for each period (a season), pick the settings by running the same
    walk-forward over the previous period, trained only on rows before it (refits every
    84 days), and keep the lowest log loss. The scored period never chooses anything.
  - `Holdout`: the locked holdout. Predicting any row at or after its start raises
    `HoldoutLocked` unless `unlock(reason)` was called; opening prints a banner with the
    UTC time and the reason, and can append it to a log file.
- `metrics.py`, generic (any number of outcomes; player props use 2):
  - log loss, Brier score, a calibration table;
  - blend weight: `c` in `score_k = a_k + b·log(market_k) + c·log(model_k)` (the
    `match_calibration` blend), fitted on the out-of-sample rows, with a range from
    refits on bootstrap samples of whole matches;
  - CLV of the live rule (12% edge, one bet per match) at the market's price, against
    the margin-free close; ROI last;
  - every range resamples whole groups (matches).
- `features.py`, `models.py`, `run.py`: the match bake-off below.
- Tests: `tests/test_lab.py` (synthetic data): a leak test (no fit ever sees a row it
  predicts, tuning included), the locked holdout, a planted-edge test (a feature that
  carries information the market lacks passes; the market plus noise fails), and the
  features' no-look-ahead check.

For player markets: build rows with `time`, a group id (the match), `y`, features, the
market's chances at bet time, the bettable odds (NaN where a side isn't offered) and
the fair closing chances, then call `nested` and `metrics.evaluate` as `run.py` does.

## Bake-off 1: 1X2 models (pre-registered 2026-10-06, before any run)

**Question:** does any model, or a stack of a model with the opening price, add
information to Pinnacle's early 1X2 price out of sample?

**Data.** EPL, football-data (results, Pinnacle early and closing prices) and Understat xG,
2014/15–2025/26. 2014/15–2015/16 only warm up features and training. 2016/17 is
predicted but not scored: it gives the stack its first fits. **Development seasons:
2017/18–2024/25** (about 3,000 matches). **Holdout: 2025/26**, locked (its matches are
dropped before anything is computed until it is opened).

**Market.** Pinnacle's early price (football-data's pre-closing odds, one to three days
out), margin removed by Shin. Bets are taken at Pinnacle's early price; CLV is against
Pinnacle's Shin-fair close.

**Candidates** (1X2 only):

| # | Candidate | Inputs | Settings tuned (nested, per season) | Configs |
| --- | --- | --- | --- | --- |
| a | Dixon-Coles + xG (the live model), weekly refits, 730-day window | goals, xG | none | 1 |
| b | Hierarchical Poisson, MAP with Gaussian priors on attack/defence and team home edges (empirical Bayes: the prior scales are chosen on the previous season), time-decayed, target 0.7·xG + 0.3·goals, 730-day window | goals, xG | half-life {120, 365} days × prior sd {0.15, 0.4} × team home-edge sd {0, 0.1} | 8 |
| c | LightGBM multiclass | features below | leaves {4, 8} × min child {40, 160} × trees {150, 400} (learning rate 0.03) | 8 |
| d | Multinomial logistic, standardized, mean-imputed | features below | C {0.01, 0.1, 1} | 3 |
| e | Stack: the best of a–d by development log loss, blended with Pinnacle's early price (`score_k = a_k + b·log(early_k) + c·log(model_k)`), refitted every 28 days on earlier out-of-sample matches (first fit after 300) | a–d output, early price | none | 1 |

b–d refit every 28 days on all matches from 2015/16 up to the block (b uses its last 730
days). No neural nets.

**Features (c, d)**, from earlier matches only, fixed in advance:
- Elo going into the match (home, away, difference): K 20, home edge 60, goal-difference
  multiplier, new teams start at 1,420, 80% carried between seasons;
- xG for and against, goals for and against, per game over the last 6 and last 20
  league matches, home and away side (16 values);
- rest days since the last league match (capped at 14), each side.
- Home advantage is in every row's orientation (the intercepts).
- Team news: excluded. There is no history (FPL logging began 5 Oct 2026).
- No market prices: the market enters only in the stack (e) and in the scoring.

**Metrics** for each candidate, on the same development matches: log loss (with range)
and its gain over the early price, Brier score, a calibration table, the blend weight
`c` with its range, the live rule's CLV with its range, ROI with its range (last).

**Pass rule.** For a–d: the blend weight's range is above 0 **and** the CLV range is
above 0. For e (which contains the price): its log loss beats the early price's (gain
range above 0) **and** its CLV range is above 0. Profit alone never passes.

**Multiple testing.** 5 candidates × 2 pass metrics = 10 tests, so every range is
99.5% (Bonferroni). Tuning variants (8 + 8 + 3 configs) are chosen inside the training
years and not scored separately; I count them here: 21 configs in all, plus a and e.

**Holdout.** Opened once, after the development results are recorded in this file, for
these finalists:
1. every candidate that passes on development;
2. a (the live model, as the reference);
3. the best of b–d by development log loss, and e built on it.

On the holdout the pass rule is the same, at the Bonferroni level for the number of
finalists × 2. The run that opens it prints the time; I record it here.

**What would change things.** A pass on development and on the holdout means a handover
proposal to the moneyline agent (in this file). No pass means no change to the live
model, and a ranked list of next ideas.

**Run.** `odds-check.yml` with `task=lab` (development) or `task=lab-holdout` (with
`reason`, `finalists`, `stack_base`), print-only: it never pushes and never deploys. No
Odds API credits.

### Development results (run 37542756710, 2026-10-06 22:47 UTC, holdout locked)

2,934 matches (2017/18–2024/25) that every candidate a–d predicted and Pinnacle priced
early. Ranges are 99.5% (Bonferroni for 10 tests) and resample whole matches. Bets: the
live rule (12% edge, one per match) at Pinnacle's early price, 1 unit each. The stack's
base was chosen by the pre-registered rule: a, the Dixon-Coles baseline, had the best
development log loss of a–d.

| Candidate | Log loss | vs early price (gain, range) | Brier | Blend weight c (range) | Bets | CLV (range) | ROI (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pinnacle early (reference) | 0.9493 | – | – | – | – | – | – | – |
| a Dixon-Coles + xG | 0.9589 | −0.0096 (−0.0180 to −0.0012) | 0.5676 | +0.11 (−0.18 to +0.38) | 1,481 | −4.1% (−5.0 to −3.4) | +2.3% (−13.4 to +20.0) | no |
| b Hierarchical Poisson | 0.9618 | −0.0125 (−0.0210 to −0.0033) | 0.5699 | +0.06 (−0.27 to +0.35) | 1,676 | −5.0% (−5.8 to −4.3) | +1.0% (−15.0 to +18.3) | no |
| c LightGBM | 0.9749 | −0.0256 (−0.0370 to −0.0153) | 0.5784 | −0.03 (−0.23 to +0.19) | 1,918 | −4.0% (−4.7 to −3.3) | −4.7% (−16.5 to +8.8) | no |
| d Multinomial logit | 0.9653 | −0.0160 (−0.0254 to −0.0063) | 0.5722 | +0.04 (−0.21 to +0.31) | 1,629 | −3.6% (−4.2 to −2.8) | −1.0% (−14.1 to +13.1) | no |
| e Stack (a + early price) | 0.9511 | −0.0018 (−0.0047 to +0.0012) | 0.5624 | – | 26 | −1.3% (−5.5 to +2.6) | +0.5% (−81 to +93) | no |

Log loss by season (lower is better; Pinnacle early for scale is 0.949 overall):

| Season | a | b | c | d | e |
| --- | --- | --- | --- | --- | --- |
| 2017/18 | 0.9537 | 0.9569 | 0.9819 | 0.9654 | 0.9485 |
| 2018/19 | 0.8942 | 0.8991 | 0.9157 | 0.9038 | 0.8930 |
| 2019/20 | 0.9651 | 0.9685 | 0.9964 | 0.9869 | 0.9699 |
| 2020/21 | 1.0096 | 1.0093 | 1.0322 | 1.0313 | 1.0075 |
| 2021/22 | 0.9498 | 0.9579 | 0.9690 | 0.9527 | 0.9310 |
| 2022/23 | 0.9914 | 0.9890 | 0.9761 | 0.9679 | 0.9737 |
| 2023/24 | 0.9360 | 0.9514 | 0.9470 | 0.9395 | 0.9150 |
| 2024/25 | 0.9710 | 0.9761 | 0.9877 | 0.9789 | 0.9701 |

What it shows:
- **Nothing passes.** Every model is worse than Pinnacle's early price on its own (every
  log-loss gain range is below 0), and none earns blend weight whose range clears 0. The
  baseline comes closest (c = +0.11, about the 6% weight the live blend found), but the
  range runs from −0.18 to +0.38.
- **CLV is negative for every model, with tight ranges**: −3.6% to −5.0% against a −2.8%
  margin. The live rule's picks are worse than a random side (round 1 found the same).
- **ROI is noise**: the ranges are about ±15 points on 1,500–1,900 bets. The baseline's
  +2.3% is not evidence of anything; CLV says the picks lose to the close.
- **More flexible is worse.** LightGBM is the worst on log loss and calibration (its
  0.1–0.2 bin predicts 15.5% for 17.9% observed). The hierarchical Poisson's empirical-
  Bayes priors chose the widest prior (0.4) in 8 of 9 seasons: shrinkage didn't help.
  The logit has the best CLV of a–d (−3.6%), still well below 0.
- **The stack** (the live idea: baseline blended with the price) almost matches the
  early price (0.9511 vs 0.9493) and makes only 26 bets at a 12% edge. That is the
  honest state of the live blend: it mostly defers to the market.

**Holdout finalists** (by the rule above): no candidate passed, so the finalists are
a (reference), b (best of b–d by development log loss) and e. One wording slip in the
pre-registration: the candidates table defines e on the best of a–d (that is a, and e
was scored that way above), while the finalist list says "e built on" the best of b–d.
I keep e as it was defined and scored in development (base a), so the holdout tests the
same model. Holdout ranges: 99.17% (Bonferroni for 3 finalists × 2).

### Holdout result (run 37543374450, opened 2026-10-06T22:53:30Z)

The run printed: `HOLDOUT OPENED at 2026-10-06T22:53:30Z (rows from 2025-07-01):
Pre-registered final scoring (docs/lab.md): no candidate passed development; finalists
a (reference), b (best of b-d), e (stack on a).` This was the only time it was opened.

Only **198** of 2025/26's 380 matches have both candidates' predictions and a Pinnacle
early price in football-data's file, so the holdout is small. Ranges are 99.17%
(Bonferroni for 3 finalists × 2).

| Finalist | Log loss (Pinnacle early 0.9831) | Gain vs early (range) | Blend weight c (range) | Bets | CLV (range) | ROI (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a Dixon-Coles + xG | 0.9844 | −0.0013 (−0.031 to +0.029) | +0.76 (−0.40 to +1.90) | 99 | −3.6% (−5.9 to −1.4) | −11.5% (−50 to +31) | no |
| b Hierarchical Poisson | 0.9892 | −0.0061 (−0.040 to +0.029) | +0.62 (−0.51 to +1.76) | 119 | −5.1% (−7.3 to −2.9) | −9.7% (−48 to +30) | no |
| e Stack (a + early price) | 0.9839 | −0.0008 (−0.007 to +0.005) | – | 0 | – | – | no |

On all 368 matches a predicted (with or without a price), its 2025/26 log loss is
1.0155 and b's is 1.0221: a hard season for both.

## Verdict (bake-off 1)

**Nothing passes, on development or on the holdout.** No model tried adds information
to Pinnacle's early 1X2 price:
- not a better-tuned version of the live model (b);
- not machine learning on Elo, xG form, goal form and rest (c and d);
- not the live model blended with the price (e).

Every model's picks have clearly negative CLV, −3.6% to −5.1% across about 1,500–1,900
development bets and 100–120 holdout bets. The live model stays as it is. Its blend
correctly defers to the market, and there is nothing to hand to the moneyline agent.

The harness is the lasting output. Any future idea, match or player, can be put
through `nested` and `metrics.evaluate` with the same locked-holdout discipline.

## Next ideas, ranked by expected value and cost

| # | Idea | Why it might work | Cost | Owner |
| --- | --- | --- | --- | --- |
| 1 | **The same bake-off on softer leagues**: Championship, League One and Two (E1–E3) | football-data carries Pinnacle early and close for these leagues; Understat doesn't. Lower leagues get less betting volume, so early prices may be less efficient. Uses goals-only features and the harness as is. | 0 credits; a few hours | research-lab |
| 2 | **Late team news vs DraftKings price moves**, from `odds_log/` and `fpl_news/` on data-log | It's the one information source the market may price late. It needs a few weeks of 2026/27 logs (about mid-November). | 0 credits | research-lab |
| 3 | **DraftKings lagging the sharp price**: bet DraftKings when it hasn't followed Pinnacle's move | A known soft-book inefficiency. It needs a live Pinnacle reference (Odds API `eu` region, about 1 credit per refresh on top of the DraftKings call). | About 1 credit per refresh; owner and lead decision | moneyline, after a research-lab feasibility check |
| 4 | **Player lines through the harness** (two outcomes; NaN odds for the missing under) | It gives the player model the same locked-holdout test. Expected value is low because of FanDuel's 10-point margin. | 0 credits | player-props |
| 5 | **O/U 2.5 and Asian handicap through the harness** | Round 2 already found little model weight there (0.11–0.12). | 0 credits | research-lab |

Recommendation: run 1 next (free, and the best chance of a market the models can beat),
then 2 once the logs hold enough matches.

*Update, 30 Nov:* idea 2 (and the lag in idea 3) closed as untestable at DraftKings' prices: after
the XI, DraftKings was never at or above Pinnacle's fair price ("Late team news"). So a
player-based, lineup-aware 1X2 model has no route to an edge at DraftKings' prices for now: the
lineup news is priced in by the time we can see it.

## Bake-off 2: 1X2 on the English lower leagues (pre-registered 2026-10-07, before any run)

**Question:** in the Championship (E1), League One (E2) and League Two (E3), where
betting volume is lower and prices may be less sharp, does any model, or a stack of a
model with the opening price, add information to Pinnacle's early 1X2 price out of
sample?

**What is the same as bake-off 1:** the harness, seasons, candidates a–e and their
tuning grids, the stack rule, the market, the bet rule, the metrics and the pass rule.
- Data: football-data, 2014/15–2025/26. 2014/15–2015/16 warm up, 2016/17 feeds the
  stack, **development is 2017/18–2024/25**, and the **2025/26 holdout is locked**.
- Market: Pinnacle's early price (Shin). Bets: the live rule (12% edge, one per match)
  at that price. CLV is against Pinnacle's Shin-fair close.
- Pass rule: for a–d, the blend-weight range is above 0 **and** the CLV range is above
  0. For e, the log-loss gain over the early price has a range above 0 **and** the CLV
  range is above 0. Profit alone never passes.

**What is different:**
- **Goals only.** Understat has no xG for these leagues, so:
  - (a) is Dixon-Coles on goals (`xg_weight` 0);
  - (b) fits goals;
  - (c) and (d) use `features.FEATURES_GOALS`: Elo, goals for and against over 6 and
    20 matches, and rest (13 features; home advantage is in the orientation).

  This limits comparability with E0: a lower-league failure could be the lost xG, not
  the market. A pass would be on weaker inputs, which makes it more convincing, not
  less.
- **Each league on its own.** Each is scored separately; no pooling.
- **Pinnacle coverage check.** A season is scored only if at least 90% of its matches
  have all six Pinnacle 1X2 prices (early and close). Seasons below that still train
  the models but are not scored. The run prints the coverage per season, and I report
  any dropped season here.
- **Promotion and relegation.** Each league is loaded on its own, so a promoted or
  relegated team's matches in another division are not seen. Its Elo restarts at
  1,420, or carries over from its last spell in that league. The same applies to E0.

**Multiple testing.** 3 leagues × 5 candidates × 2 pass metrics = **30 tests**, so every
development range is **99.83%** (Bonferroni). Tuning variants are chosen inside the
training years, as before (8 + 8 + 3 configs per league, 57 in all, not scored
separately). On the holdout, each league's ranges use 2 × (its number of finalists) ×
3 leagues.

**Holdout:** opened once per league, after that league's development results are
recorded here, for the same finalists as bake-off 1:
1. every candidate that passes;
2. a (the reference);
3. the best of b–d by development log loss;
4. e, as defined: the stack on the best of a–d.

**If something passes on development and on the holdout:**
- a handover proposal for the moneyline agent;
- a check (from The Odds API's documentation, no calls) of whether DraftKings or
  another available book prices that league live.

**Run:** `odds-check.yml` with `task=lab` and `league=E1|E2|E3`, then `task=lab-holdout`
with the same `league` and the finalists. Print-only, no credits.

### Development results (2026-10-07 04:43–04:46 UTC, holdouts locked)

Runs 37572801050 (E1), 37572803258 (E2) and 37572805017 (E3). Ranges are 99.83%
(Bonferroni for 30 tests) and resample whole matches. Bets: the live rule (12% edge,
one per match) at Pinnacle's early price, 1 unit each.

**Pinnacle coverage.** Every scored season (2017/18–2024/25) has all six Pinnacle
prices for at least 90% of its matches in all three leagues: E1 99–100%, E3 97–100%,
E2 98–100%. No season was dropped. 2014/15–2015/16 show 0%
only because prices are loaded from 2016/17; those seasons are warm-up, never scored.

| League | Candidate | Matches | Log loss (Pinnacle early) | Gain vs early (range) | Blend weight c (range) | Bets | CLV (range) | ROI (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | a Dixon-Coles (goals) | 4,232 | 1.0554 (1.0355) | −0.020 (−0.030 to −0.012) | −0.11 (−0.30 to +0.08) | 2,213 | −4.3% (−4.9 to −3.7) | −7.3% (−17.8 to +3.4) | no |
| E1 | b Hierarchical Poisson | 4,232 | 1.0542 | −0.019 (−0.027 to −0.011) | −0.21 (−0.44 to +0.04) | 2,400 | −4.7% (−5.3 to −4.2) | −7.2% (−18.4 to +5.1) | no |
| E1 | c LightGBM | 4,232 | 1.0539 | −0.018 (−0.028 to −0.008) | −0.01 (−0.24 to +0.23) | 2,435 | −4.4% (−4.9 to −3.8) | −3.7% (−13.2 to +6.7) | no |
| E1 | d Multinomial logit | 4,232 | 1.0520 | −0.017 (−0.025 to −0.009) | −0.14 (−0.46 to +0.09) | 2,142 | −4.8% (−5.4 to −4.2) | −5.3% (−17.6 to +6.5) | no |
| E1 | e Stack (d + early price) | 4,232 | 1.0363 | −0.001 (−0.003 to +0.002) | – | 20 | −3.0% (−7.2 to +1.2) | −12.6% (−90 to +77) | no |
| E2 | a Dixon-Coles (goals) | 4,011 | 1.0429 (1.0248) | −0.018 (−0.028 to −0.009) | −0.01 (−0.27 to +0.24) | 1,936 | −3.8% (−4.4 to −3.2) | −5.6% (−14.8 to +5.6) | no |
| E2 | b Hierarchical Poisson | 4,011 | 1.0446 | −0.020 (−0.028 to −0.011) | −0.07 (−0.32 to +0.16) | 2,029 | −4.4% (−5.1 to −3.7) | −6.5% (−16.4 to +3.9) | no |
| E2 | c LightGBM | 4,011 | 1.0456 | −0.021 (−0.032 to −0.010) | +0.11 (−0.08 to +0.34) | 2,432 | −4.6% (−5.1 to −4.1) | −1.1% (−11.0 to +8.9) | no |
| E2 | d Multinomial logit | 4,011 | 1.0412 | −0.016 (−0.025 to −0.008) | +0.12 (−0.10 to +0.41) | 2,207 | −4.6% (−5.2 to −4.1) | −4.1% (−15.8 to +8.2) | no |
| E2 | e Stack (d + early price) | 4,011 | 1.0255 | −0.001 (−0.003 to +0.002) | – | 15 | −2.1% (−7.0 to +2.0) | −12.5% (−100 to +92) | no |
| E3 | a Dixon-Coles (goals) | 4,039 | 1.0731 (1.0526) | −0.020 (−0.029 to −0.011) | −0.10 (−0.31 to +0.16) | 1,899 | −4.1% (−4.7 to −3.5) | −3.8% (−15.3 to +6.4) | no |
| E3 | b Hierarchical Poisson | 4,039 | 1.0698 | −0.017 (−0.025 to −0.010) | −0.25 (−0.49 to +0.05) | 1,956 | −4.9% (−5.5 to −4.3) | −6.2% (−17.8 to +4.4) | no |
| E3 | c LightGBM | 4,039 | 1.0722 | −0.020 (−0.029 to −0.009) | −0.06 (−0.28 to +0.23) | 2,310 | −4.5% (−5.1 to −4.0) | −5.6% (−14.8 to +5.2) | no |
| E3 | d Multinomial logit | 4,039 | 1.0687 | −0.016 (−0.024 to −0.008) | −0.16 (−0.37 to +0.16) | 1,961 | −4.8% (−5.4 to −4.1) | −7.6% (−19.9 to +4.3) | no |
| E3 | e Stack (d + early price) | 4,039 | 1.0533 | −0.001 (−0.002 to +0.001) | – | 8 | −4.6% (−11.9 to +2.8) | +76% (−100 to +277) | no |

What it shows:
- **Nothing passes in any league.** Every model is worse than Pinnacle's early price by
  0.016–0.021 in log loss, and every gain range is below 0. No blend-weight range
  clears 0; most point estimates are below 0, so the price already holds what the
  goals models know.
- **CLV is −3.8% to −4.9% for every model in every league**, with tight ranges. That is
  the same picture as the Premier League (−3.6% to −5.0%). The lower leagues' early
  prices are not measurably softer against these models.
- The multinomial logit had the best development log loss of b–d in all three leagues,
  so the stack is built on it (the pre-registered rule). The stack nearly matches the
  early price and makes 8–20 bets in eight seasons.
- Caveat: these runs are goals-only, so part of the gap to the market may be the
  missing xG. But E0 with xG was no better against Pinnacle, so xG alone would not
  close the gap.

**Holdout finalists** (by the rule above), in every league: a (reference), d (best of
b–d), and e on d. Holdout ranges: 99.72% (Bonferroni for 3 finalists × 2 × 3
leagues).

### Holdout (opened 2026-10-07, 04:50–04:51 UTC): not scorable

Each league's holdout was opened once, as pre-registered, for a, d and e:
- E1, run 37573365902, at 04:50:29Z;
- E2, run 37573368859, at 04:50:31Z;
- E3, run 37573371184, at 04:51:09Z.

Each run printed its banner and reason. **None could be scored.** Pinnacle's early and
closing 1X2 prices cover only **47% (E1), 30% (E2) and 30% (E3)** of 2025/26's matches
in football-data's files. The pre-registered 90% coverage rule excludes the season, so
the runs printed "Not scored" and no table. I did not re-open them or score the
priced subset: that would break the open-once rule after the fact.

What this means:
- Nothing passed on development, so no holdout result could have changed the verdict.
- The 2025/26 holdout is now spent for these leagues.
- **Data finding for the whole project:** football-data's 2025/26 files have Pinnacle
  prices for only part of the season. That is 30–47% here, and the E0 holdout found
  198 priced matches of 380 (about 52%). Pinnacle closed its public odds API in 2025,
  which would explain it, but I haven't checked. Anything that fits or scores against
  football-data's Pinnacle prices for 2025/26 has a thinner sample than it looks: the
  live match blend (`match_calibration`, fitted on Pinnacle closes) and the Record
  replay. That is for the moneyline agent and the lead to check.
- **Process fix:** check holdout-season price coverage before pre-registering. Counting
  which matches have prices doesn't need results or models. I should have done it
  here.

## Verdict (bake-off 2)

**Nothing passes in the Championship, League One or League Two.** Every goals-based
model is clearly worse than Pinnacle's early price:
- log loss is 0.016–0.021 worse, with every range below 0;
- no blend weight is above 0;
- CLV is −3.8% to −4.9% across about 1,900–2,400 bets per model and league.

The lower leagues' early prices are not measurably softer against these models than the
Premier League's. With bake-off 1, that makes four leagues and five model types with
the same result. Building more 1X2 models against Pinnacle's early price is not worth
more effort. There is no handover to the moneyline agent. Nothing passed, so I didn't
look up which books price these leagues live on The Odds API.

## Next ideas after bake-off 2, ranked by expected value and cost

| # | Idea | Why | Cost | Owner |
| --- | --- | --- | --- | --- |
| 1 | **Late team news vs DraftKings price moves**, from `odds_log/` and `fpl_news/` (pre-register first) | The one source of information not tested yet. The market may price late changes slowly at soft books. | 0 credits; needs data to about mid-November | research-lab |
| 2 | **Check the 2025/26 Pinnacle gap in the live blend**: how many 2025/26 training rows `match_calibration` has, and whether it should use Betfair exchange or the market average where Pinnacle is missing | Keeps the live blend honest; a data issue, not an edge | 0 credits, about an hour | moneyline (with research-lab) |
| 3 | **A new holdout for future bake-offs**: 2026/27 against the logged DraftKings closes, or football-data's Betfair exchange prices for 2025/26 | 2025/26 at Pinnacle is spent and thin | 0 credits | research-lab |
| 4 | DraftKings lagging the sharp price (needs a live Pinnacle or exchange reference) | A known soft-book inefficiency | About 1 credit per refresh; owner and lead decision | moneyline |
| 5 | Player lines through the harness | Same locked-holdout test for player models; expected value is low because of FanDuel's margin | 0 credits | player-props |

Recommendation: stop 1X2 model work. Do 2 now (cheap, protects the live code), and do
1 when the logs are long enough.

## A minimum edge learned from history (pre-registered 2026-10-07, before any run)

**Owner's request:** replace the fixed edge buttons (1/2/5/8/12%…) with a minimum edge
that comes from history. Only flag a bet when its claimed edge is big enough to stand
out from how far realized results normally land from the claims.

**Code:** `lab/thresholds.py`, `edge_threshold(bets)`. It is generic: one row per
settled bet with the claimed edge, the chance it was measured with, the odds, won or
lost (voids left out), a match id, the season and the time.

**Rule (fixed now):**
- *Return per bet:* won × odds − 1 per unit staked (the realized edge).
- *Levels:* claimed edge t = 0%, 1%, …, 30%. Each level is judged on the bets claiming t
  to t + 5 points. This rolling band is the only smoothing. I chose a band over "every
  bet at t and up" on synthetic data, before any real run: the cumulative version
  returns 0% whenever the large edges pay, even when small claimed edges are pure noise.
  That answers a different question from "which bets stand out".
- *Range:* 95% two-sided, by bootstrap over whole matches (2,000 draws).
- *Minimum edge:* the smallest t whose band has a lower bound above 0, where every
  higher band with at least 30 bets also does. Bands with fewer than 30 development
  bets are not judged.
- *Out of sample:* the level is found on the development part and checked on the
  latest season. With a single season, the development part is its first half by
  kickoff and the check is the second half. It is published only if the check's bets at
  t and up returned more than 0 (point estimate; the check sample is small). Otherwise
  `min_edge` is null.
- *No qualifying level:* `min_edge` is null, with a plain-English `note` the app shows
  as it is.
- *Multiple testing:* 31 levels are scanned. The every-higher-band condition and the
  out-of-sample check guard against picking a lucky band. There is no further
  correction.

**Bet pools (the trade rules are unchanged):**
- **Moneyline, DraftKings** (`backtest-dk`): every match's bet under the live rule at a
  threshold of 0, so the first look (48 h, then 3 h) with any positive edge. Computed
  for each strategy (`strategies.raw` and `strategies.blend`, each with
  `.edge_threshold`).
  - The top-level `edge_threshold` is for the chance the app trades on: the blend when
    fitted, else the model (`edge_threshold_strategy` says which).
  - Caveat: at a higher threshold the rule can bet at the later look instead. The pool
    keeps the first qualifying look, so it approximates the rule at t rather than
    replaying it.
- **Moneyline, Pinnacle replay** (`edge_threshold_pinnacle` in `E0_dk.json`): the model's
  bets at Pinnacle's early price (football-data), over the seasons `backtest-dk`
  already predicts for the blend's training. This is the larger sample.
- **Player shots** (`backtest-players`): the main strategy's picks (confirmed starters,
  FanDuel's last price, blended chance) at a threshold of 0. Filtering them by edge
  gives exactly the rule's picks at any higher threshold. Each strategy also gets
  `priced.strategies.<name>.edge_threshold`; the top-level `edge_threshold` in
  `E0_players.json` is the main strategy's.

**Output contract** (for the app):

```
edge_threshold: {min_edge, confidence, method, n_bets, seasons, note,
  by_bucket: [{edge_lo, edge_hi, n, implied, model, realized, realized_lo, realized_hi,
               roi, roi_lo, roi_hi}],
  development_scan: [...], check: {...}}
```

- `implied`, `model` and `realized` are win rates. `realized_lo` and `realized_hi`
  bound the realized win rate. `roi*` is the realized return per unit.
- `by_bucket` uses every settled bet, for display only. The buckets are claimed edge
  0–2, 2–5, 5–8, 8–12, 12–20, 20–30 and 30%+.

**Expectation (stated before running):** every backtest so far loses at every
threshold, so I expect `min_edge: null` for all three pools.

### Results (2026-10-07; print-only `backfill.yml` run 37645372430, and the player lines on data-log)

| Pool | Settled bets with a positive edge | Development / check | `min_edge` | Why |
| --- | --- | --- | --- | --- |
| Moneyline, DraftKings, blend (the live chance; top-level in `E0_dk.json`) | 20 | – | **null** | Too few: the blend almost never claims an edge |
| Moneyline, DraftKings, model alone | 338 | 2025/26 first half (169) / second half | **null** | No band's lower bound clears 0. Best was 2–7%: 41 bets, +34.5% a bet (range −12.7% to +84.2%) |
| Moneyline, model at Pinnacle early (football-data) | 1,280 | 2022/23–2024/25 (1,084) / 2025/26 (196) | **null** | No band's lower bound clears 0. Best was 25–30%: 69 bets, +19.8% (range −33.8% to +95.7%) |
| Player shots, starters after lineups (blend; top-level in `E0_players.json`) | 333 | 2024/25 (262) / 2025/26 | **null** | No band's lower bound clears 0. Best was 13–18%: 33 bets, +25.8% (range −100% to +207%) |

The player-shots row was computed from `backtest/E0_player_lines.csv.gz` on data-log
with the same rule as `backtest-players`: the main strategy's picks at a threshold of 0.

Claimed edge vs result, all settled bets (win rates; return per unit with its range):

| Pool | Claimed edge | Bets | Implied | Model | Won | Return (range) |
| --- | --- | --- | --- | --- | --- | --- |
| Pinnacle early | 0–2% | 71 | 0.476 | 0.482 | 0.479 | +2.4% (−26% to +32%) |
| Pinnacle early | 2–5% | 137 | 0.437 | 0.452 | 0.380 | −15.0% (−35% to +7%) |
| Pinnacle early | 5–8% | 158 | 0.414 | 0.441 | 0.405 | −4.9% (−26% to +18%) |
| Pinnacle early | 8–12% | 186 | 0.420 | 0.460 | 0.398 | −4.4% (−24% to +16%) |
| Pinnacle early | 12–20% | 302 | 0.385 | 0.444 | 0.371 | −2.9% (−19% to +14%) |
| Pinnacle early | 20–30% | 183 | 0.306 | 0.380 | 0.257 | −14.1% (−40% to +18%) |
| Pinnacle early | 30%+ | 243 | 0.203 | 0.295 | 0.198 | −10.4% (−36% to +18%) |
| DraftKings, model | 0–2% | 49 | 0.418 | 0.422 | 0.388 | −12.9% (−45% to +21%) |
| DraftKings, model | 12–20% | 59 | 0.304 | 0.352 | 0.322 | −2.4% (−39% to +41%) |
| DraftKings, model | 20–30% | 46 | 0.241 | 0.301 | 0.174 | −37.2% (−78% to +10%) |
| Player shots | 12–20% | 58 | 0.066 | 0.077 | 0.069 | −14.7% (−86% to +91%) |
| Player shots | 20–30% | 48 | 0.070 | 0.087 | 0.021 | −56.2% (−100% to +43%) |

What it shows:
- In every pool, the realized win rate follows the bookmaker's implied rate, within
  noise (a few buckets land slightly above it), not the model's. The bigger the claimed
  edge, the further the model's chance sits above what happened.
- This is the same finding as the bake-offs, from another angle: the claimed edge is
  the model's error, not information.
- The expected `min_edge: null` holds everywhere. The app should say so in plain words
  instead of offering edge buttons that imply a bet is worth taking.

## Bake-off 3: 1X2 on La Liga, Bundesliga, Serie A and Ligue 1 (pre-registered 2026-10-08, before any model run)

**Question:** does any model, or a stack of a model with the opening price, add
information to Pinnacle's early 1X2 price out of sample in Spain (SP1), Germany (D1),
Italy (I1) or France (F1)?

**Coverage checked first** (`odds-check.yml` `task=lab-coverage`, runs 37840790870,
37840794329, 37840798213, 37840802259 and 37841597798). It counts matches with all six
Pinnacle 1X2 prices (early and close) and matches with Understat xG; it scores no
results and fits no models.

| League | Pinnacle, 2016/17–2024/25 | Pinnacle, 2025/26 | xG, 2016/17–2024/25 |
| --- | --- | --- | --- |
| SP1 | 99–100% | 49% | 100% |
| D1 | 100% | 49% | 100% |
| I1 | 99–100% | 52% | 100% |
| F1 | 99–100% | 50% | 90% (2016/17), else 100% |

- The first D1 check found xG on only 78–89% of 2016/17–2018/19. Three Understat names
  had no football-data spelling: Hamburger SV, Hannover 96 and Nuernberg. I added them
  to `xg.TEAM_NAMES` (c30fed5, additive; the moneyline session was told). The re-check
  shows 100%.
- F1's 2016/17 gap is in a warm-up season only.
- Ligue 1 had 279 matches in 2019/20 (stopped early) and 306 a season from 2023/24.

**Seasons (chosen from the coverage above):**
- 2014/15–2015/16 warm up features and training.
- 2016/17 is predicted, not scored; it feeds the stack.
- **Development: 2017/18–2023/24** (7 seasons, about 2,300–2,650 matches per league).
- **Holdout: 2024/25, locked**, the latest season with at least 90% Pinnacle coverage
  in every league (`--holdout-season 2024`).
- 2025/26 is not used at all: under 90% coverage, and after the holdout, so it stays
  locked.

**Same as bake-off 1 (E0):**
- candidates a–e, with the same tuning grids and the same nested tuning;
- features with xG (`features.FEATURES`: Elo, 6/20-match xG and goals for and against,
  rest); Dixon-Coles and the hierarchical Poisson fit 0.7·xG + 0.3·goals;
- the stack rule (e = the best of a–d by development log loss, blended with Pinnacle
  early);
- the market (Pinnacle early, Shin) and the bet rule (12% edge, one per match, at
  Pinnacle early);
- the metrics and the pass rule: for a–d, blend-weight range above 0 **and** CLV range
  above 0; for e, log-loss gain range above 0 **and** CLV range above 0. Profit alone
  never passes.
- The 90% coverage rule applies per season. All development seasons pass it, per the
  table above.

**Multiple testing:** the four leagues are one family. 4 leagues × 5 candidates × 2 pass
metrics = **40 tests**, so every development range is **99.875%** (Bonferroni). Tuning
variants are chosen inside the training years: 19 configs per league, 76 in all, not
scored separately.

**Holdout:** opened once per league, after that league's development results are
recorded here, for:
1. every candidate that passes;
2. a (the reference);
3. the best of b–d by development log loss;
4. e, as defined (the stack on the best of a–d).

Each league's holdout ranges are Bonferroni for 2 × its finalists × 4 leagues.

**Learned minimum edge, per league:** `lab.thresholds.edge_threshold` on a's (the live
model's) bets at Pinnacle early. The bets are the live rule at a threshold of 0 over the
development seasons; the check is 2023/24, the latest development season. The rules are
as pre-registered for the learned minimum edge above (5-point bands, 95%, at least 30
bets, every higher band, the check must return more than 0). It is reported per league,
and I expect null.

**If something passes on development and on its holdout:** a handover proposal for the
moneyline agent. Otherwise, no change and a plain verdict.

**Run:** `odds-check.yml` with `task=lab`, `league=SP1|D1|I1|F1` and `holdout_season=2024`;
then `task=lab-holdout` with the same inputs and the finalists. Print-only, no credits.

### Development results (2026-10-08 20:45–20:48 UTC, holdouts locked)

Runs 37841844538 (SP1), 37841848290 (D1), 37841852120 (I1) and 37841856079 (F1).
Seasons 2017/18–2023/24. Ranges are 99.875% (Bonferroni for 40 tests) and resample
whole matches. Bets: the live rule (12% edge, one per match) at Pinnacle's early price,
1 unit each.

| League | Candidate | Matches | Log loss (Pinnacle early) | Gain vs early (range) | Blend weight c (range) | Bets | CLV (range) | ROI (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SP1 | a Dixon-Coles + xG | 2,569 | 0.9868 (0.9772) | −0.010 (−0.019 to −0.000) | +0.20 (−0.09 to +0.55) | 1,205 | −5.0% (−6.1 to −3.9) | +0.8% (−19 to +23) | no |
| SP1 | b Hierarchical Poisson | 2,569 | 0.9915 | −0.014 (−0.023 to −0.004) | +0.10 (−0.26 to +0.47) | 1,402 | −5.4% (−6.4 to −4.4) | −5.8% (−24 to +13) | no |
| SP1 | c LightGBM | 2,569 | 1.0029 | −0.026 (−0.040 to −0.011) | +0.06 (−0.12 to +0.26) | 1,712 | −3.5% (−4.2 to −2.7) | +0.5% (−12 to +16) | no |
| SP1 | d Multinomial logit | 2,569 | 0.9948 | −0.018 (−0.029 to −0.006) | +0.08 (−0.18 to +0.31) | 1,418 | −4.0% (−4.9 to −3.1) | −2.3% (−17 to +13) | no |
| SP1 | e Stack (a + early) | 2,569 | 0.9777 | −0.001 (−0.004 to +0.003) | – | 14 | −8.1% (−19 to +3) | −100% | no |
| D1 | a Dixon-Coles + xG | 2,079 | 0.9972 (0.9833) | −0.014 (−0.024 to −0.004) | −0.30 (−0.67 to +0.12) | 822 | −4.1% (−5.2 to −2.9) | −0.6% (−27 to +24) | no |
| D1 | b Hierarchical Poisson | 2,079 | 1.0020 | −0.019 (−0.032 to −0.008) | −0.28 (−0.66 to +0.14) | 1,227 | −4.2% (−5.5 to −3.2) | −8.6% (−28 to +15) | no |
| D1 | c LightGBM | 2,079 | 1.0139 | −0.031 (−0.048 to −0.013) | −0.06 (−0.29 to +0.20) | 1,456 | −4.1% (−4.9 to −3.2) | −1.2% (−16 to +17) | no |
| D1 | d Multinomial logit | 2,079 | 1.0010 | −0.018 (−0.033 to −0.004) | −0.03 (−0.42 to +0.34) | 1,272 | −4.2% (−5.1 to −3.3) | −0.2% (−18 to +17) | no |
| D1 | e Stack (d + early) | 2,079 | 0.9853 | −0.002 (−0.007 to +0.003) | – | 204 | −4.9% (−8.2 to −1.6) | −1.5% (−49 to +49) | no |
| I1 | a Dixon-Coles + xG | 2,561 | 0.9733 (0.9545) | −0.019 (−0.028 to −0.010) | −0.30 (−0.63 to +0.08) | 1,081 | −4.4% (−5.5 to −3.2) | −15.5% (−34 to +6) | no |
| I1 | b Hierarchical Poisson | 2,561 | 0.9769 | −0.022 (−0.032 to −0.013) | −0.26 (−0.60 to +0.13) | 1,384 | −5.2% (−6.3 to −4.1) | −14.9% (−32 to +4) | no |
| I1 | c LightGBM | 2,561 | 0.9824 | −0.028 (−0.044 to −0.015) | −0.05 (−0.24 to +0.20) | 1,583 | −3.5% (−4.3 to −2.6) | −5.4% (−19 to +12) | no |
| I1 | d Multinomial logit | 2,561 | 0.9746 | −0.020 (−0.031 to −0.010) | −0.09 (−0.31 to +0.19) | 1,240 | −3.2% (−4.0 to −2.3) | −14.8% (−29 to +0) | no |
| I1 | e Stack (d + early) | 2,561 | 0.9543 | +0.000 (−0.005 to +0.006) | – | 147 | −3.9% (−6.4 to −1.6) | +0.9% (−28 to +34) | no |
| F1 | a Dixon-Coles + xG | 2,390 | 1.0051 (0.9890) | −0.016 (−0.026 to −0.007) | −0.22 (−0.58 to +0.19) | 1,068 | −3.8% (−4.9 to −2.6) | −8.4% (−28 to +14) | no |
| F1 | b Hierarchical Poisson | 2,390 | 1.0067 | −0.018 (−0.026 to −0.007) | −0.22 (−0.59 to +0.22) | 1,181 | −4.7% (−5.8 to −3.7) | −6.9% (−26 to +13) | no |
| F1 | c LightGBM | 2,390 | 1.0227 | −0.034 (−0.047 to −0.019) | −0.17 (−0.38 to +0.09) | 1,498 | −3.4% (−4.3 to −2.6) | −6.4% (−22 to +8) | no |
| F1 | d Multinomial logit | 2,390 | 1.0126 | −0.024 (−0.035 to −0.012) | −0.19 (−0.45 to +0.09) | 1,252 | −4.1% (−5.1 to −3.0) | −7.3% (−25 to +12) | no |
| F1 | e Stack (a + early) | 2,390 | 0.9904 | −0.001 (−0.006 to +0.002) | – | 54 | −4.2% (−9.1 to +0.0) | −0.7% (−50 to +48) | no |

**Learned minimum edge (a at Pinnacle early; development 2017/18–2022/23, check 2023/24):**

| League | Bets | `min_edge` | Best band (development) |
| --- | --- | --- | --- |
| SP1 | 2,432 | null | 24–29%: 115 bets, +30.7% (range −16.7% to +84.6%) |
| D1 | 1,954 | null | 18–23%: 128 bets, +11.6% (range −24.0% to +49.8%) |
| I1 | 2,395 | null | 12–17%: 259 bets, +19.7% (range −5.5% to +47.9%) |
| F1 | 2,236 | null | 13–18%: 267 bets, +8.9% (range −13.4% to +34.1%) |

What it shows:
- **Nothing passes in any of the four leagues.** Every model is worse than Pinnacle's
  early price on log loss: −0.010 to −0.034, with every range at or below 0. No
  blend-weight range clears 0; in D1, I1 and F1 every point estimate is negative.
- **CLV is −3.2% to −5.4%** for every model in every league, with tight ranges.
- **The stack only matches the price** (gains −0.002 to +0.000). Its few bets also have
  negative CLV, so the stack adds nothing.
- This is the same as the Premier League (bake-off 1, with xG) and the English lower
  leagues (bake-off 2, goals only). With xG and a fully priced holdout season, the
  big-four leagues behave like E0.
- **No league has a minimum edge**, so `min_edge` is null for each. Serie A's best band
  comes closest (lower bound −5.5%), but it is one band out of 31 and fails the
  every-higher-band rule.

**Holdout finalists** (by the pre-registered rule):

| League | Finalists |
| --- | --- |
| SP1 | a, b (best of b–d), e (on a) |
| D1 | a, d (best of b–d), e (on d) |
| I1 | a, d (best of b–d), e (on d) |
| F1 | a, b (best of b–d), e (on a) |

- **Stack base, a subtlety.** The stack's base is chosen by each candidate's development
  log loss over the rows *it* predicted (`run.py`, as in bake-offs 1 and 2), not the
  common rows in the table. a skips a team's first matches after promotion, so in D1
  and I1 d won on its own rows even though a is lower on the common rows. I keep e as
  it was defined and scored in development, as in bake-off 1.
- Holdout ranges: 99.79% (Bonferroni for 3 finalists × 2 × 4 leagues = 24).

### Holdout results (2024/25, each opened once, 2026-10-08)

| League | Run | Opened (UTC) | Matches |
| --- | --- | --- | --- |
| SP1 | 37843378719 | 20:58:23 | 364 |
| D1 | 37843382576 | 20:58:26 | 285 |
| I1 | 37843387711 | 20:58:30 | 352 |
| F1 | 37843391250 | 20:58:30 | 291 |

Each run printed its banner and reason, and 2024/25 had 100% Pinnacle coverage in every
league. Ranges are 99.79% (Bonferroni for 24 tests).

| League | Finalist | Log loss (Pinnacle early) | Gain vs early (range) | Blend weight c (range) | Bets | CLV (range) | ROI (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SP1 | a | 0.9700 (0.9563) | −0.014 (−0.037 to +0.008) | −0.16 (−1.17 to +0.79) | 141 | −3.9% (−7.0 to −0.5) | −9.2% (−53 to +40) | no |
| SP1 | b | 0.9720 | −0.016 (−0.039 to +0.008) | −0.15 (−1.24 to +0.94) | 166 | −5.9% (−8.9 to −2.9) | −15.5% (−57 to +34) | no |
| SP1 | e (on a) | 0.9575 | −0.001 (−0.010 to +0.007) | – | 0 | – | – | no |
| D1 | a | 1.0034 (0.9834) | −0.020 (−0.044 to +0.002) | −0.86 (−1.86 to +0.39) | 78 | −4.6% (−9.1 to −0.8) | −21.5% (−74 to +43) | no |
| D1 | d | 1.0118 | −0.028 (−0.060 to +0.003) | −0.34 (−1.23 to +0.55) | 165 | −5.7% (−8.4 to −3.6) | −9.8% (−52 to +30) | no |
| D1 | e (on d) | 0.9854 | −0.002 (−0.010 to +0.005) | – | 0 | – | – | no |
| I1 | a | 0.9643 (0.9450) | −0.019 (−0.040 to −0.001) | −0.21 (−1.28 to +0.93) | 118 | −6.0% (−9.3 to −2.5) | −35.8% (−75 to +5) | no |
| I1 | d | 0.9508 | −0.006 (−0.036 to +0.026) | +0.28 (−0.52 to +1.10) | 209 | −3.2% (−4.8 to −1.5) | −13.5% (−43 to +20) | no |
| I1 | e (on d) | 0.9377 | +0.007 (−0.002 to +0.017) | – | 0 | – | – | no |
| F1 | a | 0.9839 (0.9638) | −0.020 (−0.048 to +0.007) | −0.26 (−1.13 to +0.69) | 128 | −6.6% (−9.8 to −3.2) | −3.5% (−50 to +51) | no |
| F1 | b | 0.9775 | −0.014 (−0.040 to +0.014) | −0.12 (−1.06 to +0.89) | 172 | −7.4% (−10.3 to −4.7) | −2.6% (−43 to +51) | no |
| F1 | e (on a) | 0.9635 | +0.000 (−0.009 to +0.008) | – | 0 | – | – | no |

- The holdout agrees with development: no finalist passes in any league.
- Every model's CLV range is below 0, at −3.2% to −7.4%.
- The Serie A stack beat the early price on 2024/25 (log loss 0.9377 vs 0.9450). Its
  range includes 0 and it made no bets, so it fails the pre-registered rule. One season
  out of four leagues and three finalists is the kind of result the correction exists
  for.

## Verdict (bake-off 3)

**Nothing passes in La Liga, the Bundesliga, Serie A or Ligue 1, on development or on
the holdout.** With xG and fully priced seasons, the big-four leagues match the Premier
League:
- every model trails Pinnacle's early price;
- no model earns blend weight above 0;
- the live rule's picks give up 3–7% against the close.

Each league's learned minimum edge is null. Across bake-offs 1–3 that is eight leagues,
five model types and one stack, with the same result. **No handover to the moneyline
agent**, and no reason to add these leagues to the live bet rule. Nothing passed, so
the question of which live book prices them didn't arise and wasn't checked.

**Next ideas** (unchanged in rank from bake-off 2, with one addition):
1. Late team news against the DraftKings odds log, once the log is long enough (free).
2. Stop 1X2 model work against Pinnacle's early price in any league. If the owner wants
   a non-English league shown in the app, show it for display only, with the blend
   (which defers to the price).
3. New: if more leagues are ever tested, test the stack's one near-miss (Serie A)
   first, as its own pre-registered experiment on 2025/26 once a sharp closing price
   covers it. Pinnacle in football-data covers only half of that season, so the price
   source has to be decided first.

## The Championship's learned minimum edge (pre-registered 2026-10-08, before any run)

The owner is adding the Championship (E1) to the app beside the big-four leagues, so it
needs the same learned minimum edge. This is not a new model selection: bake-off 2
already ran E1's goals-only bake-off and nothing passed.
- **Bets**: candidate a only (the live Dixon-Coles, goals only, the same spec as
  bake-off 2), at Pinnacle's early 1X2 price, under the live rule at a threshold of 0
  (the outcome with the largest positive edge, one per match). No other candidate, no
  stack and no tuning are run (`lab.run --edge-only`).
- **Seasons**: 2017/18–2024/25, scoring only seasons where Pinnacle's early and closing
  prices cover at least 90% of the matches. 2025/26 is left out (47% covered) and stays
  locked.
- **Rule**: `lab.thresholds.edge_threshold` unchanged (5-point bands, 95% match-resampled
  ranges, at least 30 bets per judged band). Development is every scored season but the
  latest; the latest scored season is the check.
- **Where it goes**: `src/soccer_stats/lab/min_edge.json`, one entry per league in the
  `edge_threshold` contract plus the run it came from, read with
  `lab.thresholds.league_levels()`. The same file records the big-four levels from
  bake-off 3 (all null). E0 keeps its level in `E0_dk.json`.

### Results (2026-10-08 21:15 UTC; `odds-check.yml task=lab-edge`, 0 credits)

| League | Run | Bets | Development / check | min_edge | Best development band |
| --- | --- | --- | --- | --- | --- |
| E1 (goals only) | 37845449673 | 4,052 | 2017/18–2023/24 / 2024/25 | none | 28–33%: 162 bets, +16.4% (−9.6% to +44.6%) |
| SP1 | 37845453133 | 2,432 | 2017/18–2022/23 / 2023/24 | none | 24–29%: 115 bets, +30.7% (−16.7% to +84.6%) |
| D1 | 37845456702 | 1,954 | same | none | 18–23%: 128 bets, +11.6% (−24.0% to +49.8%) |
| I1 | 37845460440 | 2,395 | same | none | 12–17%: 259 bets, +19.7% (−5.5% to +47.9%) |
| F1 | 37845463369 | 2,236 | same | none | 13–18%: 267 bets, +8.9% (−13.4% to +34.1%) |

- **The Championship has no learned minimum edge.** E1 seasons 2016/17–2024/25 are all
  at least 99% priced, so 2017/18–2024/25 are scored and 2025/26 (47%) is left out.
  No 5-point band from 0% to 30% has a lower bound above 0. At the live 12% rule's
  edges (12–20%) the model claimed 42.0% and won 32.8% against 36.3% implied: −10.7% a
  bet (−19.7% to −1.1%). Realized win rates track Pinnacle's implied rate, not the
  model's, as in every other league.
- The big-four reruns reproduce bake-off 3's bet counts exactly (`--edge-only` runs the
  same candidate a on the same seasons), and all four stay null.
- Written to `src/soccer_stats/lab/min_edge.json` (read with
  `lab.thresholds.league_levels()`), one entry per league in the `edge_threshold`
  contract plus `source`. The development scans are in each run's `EDGE_JSON` log line,
  not the file. Nothing in the live rule changes.

## Lineup surprises against Pinnacle's move (round 8; pre-registered 2026-10-08, before any data was loaded)

**Question.** Does the starting XI explain how Pinnacle's price moves from early to
close, and does the close already absorb it? This decides whether a live team-news
check (16 Nov) and live odds logging for new leagues are worth pursuing. Research only:
0 credits, nothing live changes.

**Timing.** football-data's early price is taken one to three days before kickoff. The
close is taken at kickoff. Starting XIs are public about an hour before kickoff. So a
lineup surprise is news that arrives after the early price and before the close.
- Tests 1 and 4 are the real questions.
- Tests 2 and 3 (betting at the early price) are an upper bound: nobody knows the XI
  when the early price is up.

**Data.**
- Understat match rosters: who started (position not "Sub") and each player's xG.
- football-data's Pinnacle early and closing 1X2 prices, made margin-free with Shin's
  method.
- Matches are paired on home, away and a date within 2 days, as in `xg.attach_xg`.
- Leagues: E0, SP1, D1, I1, F1.
- Seasons: 2016/17–2024/25. 2016/17 trains only; 2017/18–2024/25 are scored, keeping
  only seasons where Pinnacle's early and closing prices cover at least 90% of matches.
- 2025/26 (about 50% covered) is dropped before anything is computed.

**The surprise** (fixed; no variants are run):
- For team T in match m, W is T's earlier league matches in the same season, the last
  up to 6. With fewer than 3, the value is missing, so the first three rounds are out.
- Regulars are players who started at least ⌈2/3·|W|⌉ of W.
- Each regular's weight is their share of the team's xG over W: their xG in W divided
  by the xG of all of T's players in W.
- S(T, m) is the summed weight of the regulars who do not start m.
- The signal is x = S(away) − S(home). A positive value means the away side is more
  depleted, which should favour home.
- Only matches before m are used for regulars and weights. The only information from m
  itself is its starting XI, which is the news being tested.

**Tests per league** (4):
1. **Move.** OLS of the move in log(home/away) (close minus early, margin-free) on x.
   - Passes if the slope range excludes 0; a positive slope is expected.
   - Out-of-sample R², season by season on earlier seasons, is reported alongside.
2–3. **Betting at the early price** (an upper bound).
   - The candidate is a walk-forward conditional logit, score_k = a_k + b·log(early_k)
     + d·z_k with z = (x/2, 0, −x/2). It is refitted every 28 days on earlier matches,
     from 300 earlier rows.
   - It goes through `lab.metrics.evaluate`: market = Pinnacle early, odds = Pinnacle
     early, CLV vs Pinnacle's fair close.
   - Pass rule: `lab.metrics.passes`, meaning the blend-weight range and the 12% rule's
     CLV range are both above 0. ROI is reported but never passes on its own.
4. **Does the close absorb it?** The same candidate, built on the fair close instead of
   early and scored beside the close.
   - A blend-weight range above 0 means the close does not fully absorb lineup news.
   - The 12% rule's ROI at Pinnacle's closing price is reported.

**Family.** 5 leagues × 4 tests = 20, so all ranges are Bonferroni 99.75%. Ranges
resample whole matches. With ranges this wide and nothing tuned, there is no separate
holdout: each test is run once.

**Reading the result.**
- The close absorbs lineup news in a league if test 4's range is not above 0 (it
  includes 0, or lies below it: adding x then only adds noise). Clarified before any
  real run, after the synthetic tests showed a range wholly below 0 for a close that
  already knows the XI.
- Lineups move the price there if test 1 passes.
- If the close absorbs it everywhere, a team-news edge can only exist against books
  slower than Pinnacle (DraftKings). The live check on 16 Nov answers that question;
  this test can't.

**Limits.**
- An XI can't tell a known injury (already in the early price) from a late surprise.
  This is a property of the data and isn't fixed here.
- The weights are by xG, as specified, so absent defenders and goalkeepers count as
  zero.

**Code.** `edge/lineups.py`; `odds-check.yml` `task=lineups` with `league` (no key
passed). Tests include no look-ahead.

### Results (2026-10-08, `odds-check.yml task=lineups`, 0 credits; ranges 99.75%)

Runs: E0 37853078197, SP1 37857126948, D1 37857129940, I1 37857132611, F1 37857135194.
- Every league's Understat rosters downloaded in full, with 0 missing.
- 90–92% of football-data matches paired with a surprise value; the rest are each
  season's first three rounds.
- Every season from 2016/17 to 2024/25 is at least 99% priced, so all of 2017/18–2024/25
  is scored.

| League | Matches | 1. Move: slope (range) | R² out of sample | 2–3. Early: blend c (range) | 12% bets, CLV | 4. Close: blend c (range) |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 2,797 | +0.218 (+0.168 to +0.265) **pass** | 6.1% | +0.01 (−0.33 to +0.41) | 50, +1.2% (−2.1 to +5.0) | −0.09 (−0.41 to +0.31) |
| SP1 | 2,794 | +0.203 (+0.154 to +0.256) **pass** | 5.1% | −0.21 (−0.50 to +0.07) | 0 | −0.22 (−0.51 to +0.05) |
| D1 | 2,231 | +0.150 (+0.096 to +0.206) **pass** | 2.7% | −0.30 (−0.69 to +0.13) | 93, −5.8% (−10.2 to −0.2) | −0.25 (−0.67 to +0.19) |
| I1 | 2,794 | +0.172 (+0.122 to +0.215) **pass** | 3.5% | −0.12 (−0.41 to +0.10) | 9, −0.2% (−8.7 to +6.6) | −0.12 (−0.39 to +0.14) |
| F1 | 2,554 | +0.173 (+0.121 to +0.222) **pass** | 3.5% | −0.20 (−0.51 to +0.09) | 2, −3.6% | −0.23 (−0.55 to +0.05) |

- **Lineups move the price, in every league (test 1 passes 5 of 5).**
  - When the away side is missing a large share of its recent xG, Pinnacle's price moves
    toward home between the early price and the close, and the reverse.
  - The surprise explains 2.7–6.1% of the move's variance out of sample (Bundesliga lowest, E0 highest).
  - The move by band is monotone. In E0 it runs from −0.079 (away side much stronger
    than usual) to +0.068 (away side depleted), against a spread of 0.17.
- **The close absorbs it, in every league (test 4 fails 5 of 5).**
  - Beside the fair close the surprise earns no blend weight: every range includes 0 and
    every point estimate is at or below 0.
  - Log loss beside the close is no better (every gain range includes 0).
- **Betting at the early price doesn't pass anywhere (tests 2–3 fail 5 of 5),** even
  though this test knows the XI before it could be known.
  - Beside the early price the surprise earns no blend weight. The move is real, but too
    small next to match noise to sharpen the result's odds.
  - The 12% rule rarely fires (0–93 bets).
  - Germany's 93 bets are long shots: average odds 7.7, CLV −5.8%, and a ROI of +51% whose
    range runs from −39% to +168%. They pass nothing.
- **Descriptive.**
  - 91–94% of team-matches are missing at least one regular; rotation is the norm.
  - The mean surprise is 0.15–0.17 of a team's recent xG, and a third of team-matches
    exceed 0.2.

## Verdict (lineup surprises)

**The close already absorbs lineup news.**
- In all five leagues the starting XI explains part of how Pinnacle's price moves from
  early to close, and by kickoff Pinnacle has priced it.
- The surprise adds nothing beside the close, and nothing measurable to the result
  beside the early price.

What this means for the work plan:
- **The live team-news check (16 Nov)** can only find value where a book is slower than
  Pinnacle: DraftKings near kickoff. It should compare DraftKings' last pre-lineup price
  with its close (or with Pinnacle's close) after a surprise. It shouldn't look for
  information Pinnacle lacks. Worth running, as that cheap check: the odds log already
  holds the data.
- **Live odds logging for new leagues** is worth it only for that same purpose: measuring
  how fast DraftKings reacts. It isn't for any model edge, since nothing beats Pinnacle's
  close here or in bake-offs 1–3.
- No handover and no live change.

## Model 12% filters (owner, 19 Oct; pre-registered 2026-10-19, before any code or run)

**Owner's request.** The live Model 12% test loses because its edges sit on long shots
the model over-rates: on 86 settled live trades the model said 37%, the price implied
31%, and 29% won; at prices of 5.00 and up (15 bets) the model said 19%, the price 15%,
and 7% won, −$85 of the −$109. Test on history which of two filters, if either, is worth
keeping. Those live numbers are why the filters were chosen, so they are not evidence
for them; the test below uses history only.

**The three rules (fixed now).** Each is applied once per match to the model's own raw
chances (p_home, p_draw, p_away) and the quoted decimal prices; edge = p × decimal − 1.
- **Baseline:** the live rule as it is: the side with the highest edge among those with
  edge ≥ 12% (and > 0), one pick per match, `trades.best_pick`'s order and ties (home,
  draw, away; a later side replaces an earlier one only with a strictly higher edge;
  12% minus `EPS` 1e-9), $1 a bet.
- **A, model favourites only:** the same, but only sides whose model chance is above
  50% (strictly) can be picked.
- **B, no long shots:** the same, but only sides whose decimal price is 3.00 or shorter
  (≤ 3.00) can be picked.
- **How a filter applies (the choice, kept):** the filter is applied *before* the pick,
  not to the pick the baseline would make. Each rule chooses the best edge ≥ 12% among
  the sides that pass its filter. So a match whose baseline pick is a long shot can
  still be bet under B on another side with edge ≥ 12% and price ≤ 3.00. Under A at most
  one side can pass (two sides can't both be above 50%).

**Data.**
- Model chances: `backtest.walk_forward` exactly as `lean_backtest` builds them
  (`soccer-stats backtest-lean`): Dixon-Coles refitted every 7 days on the 730 days
  before each window, predictions from 2019-07-01, training data from 2017/18 (burn-in
  2 seasons), xG weight 0.7 in the Understat leagues (E0, SP1, D1, I1, F1) and goals
  only (weight 0) in E1, E2 and E3, as live. Matches with a team that has fewer than 6
  matches in the training window get no chance (the walk-forward's skip, the same 6 as
  the live `low_data` rule), so they are never bet. Every chance comes from matches
  played before its window: no look-ahead.
- Prices: Pinnacle's own early 1X2 from football-data (PSH/PSD/PSA, never the
  average/Bet365 fallback; `data.pinnacle_prices`), bet at the quoted price (margin
  kept). CLV = entry odds × Pinnacle's Shin-fair close (PSCH/PSCD/PSCA) − 1
  (`trades.clv`); a bet without a full close counts for ROI but not CLV.
- Seasons: 2019/20–2024/25 only, and in each league only the seasons where Pinnacle's
  early and close prices both cover at least 90% of played matches (`lean_backtest`'s
  coverage rule). 2025/26 (about half priced) and 2026/27 are dropped before any bet is
  made, whatever their coverage.
- Leagues: E0, SP1, D1, I1, F1, E1, E2, E3.

**Metrics, per rule, pooled across leagues and per league** (per season pooled as a
descriptive extra): bets; win rate beside the model's average chance and the average
implied chance (1/decimal, margin kept); ROI per $1 with a 95% range; CLV with a 95%
range; beat-the-close share (CLV > 0); average odds. Ranges are percentile bootstraps
(2,000 draws, fixed seed) resampling matches; each rule has at most one bet per match,
so resampling bets is resampling matches. Pooled CLV also gets the 97.5% range used by
the decision.

**Decision rule (written before any result).**
- A filter is **worth keeping** if, pooled across the eight leagues, its CLV range at
  97.5% (Bonferroni for two filters: 2 tests at 95% family-wise) lies above 0 **and** it
  has at least 300 bets.
- If both pass, keep the one with the higher pooled CLV. If neither passes, say so
  plainly and recommend no live change.
- ROI is reported, not judged (too noisy). The baseline is the reference and is not
  judged. Per-league and per-season numbers are descriptive. Variants counted: 2 (A and
  B); nothing else will be tried under this registration.

**Secondary, descriptive check (not judged):** the same three rules on E0's DraftKings
2025/26 backtest (`backtest.dk_candidates` on the cached DraftKings snapshots, as
`backtest-dk` builds them for `E0_dk.json`: looks 48 h and 3 h before kickoff, a match
trades at its first qualifying look under each rule, xG weight 0.7, burn-in 2, teams
with fewer than 6 matches in the training window skipped). Home/draw/away only, as the
live DraftKings call asks for h2h only. Reported: bets, win rate vs model vs implied,
ROI with a 95% range, CLV against DraftKings' close and against Pinnacle's close.

**What I already know (disclosed):** the baseline at Pinnacle's early price has been
seen before in E0 (round 2: CLV −4.2% on 1,419 1X2 bets; `edge_threshold_pinnacle`)
and in the bake-offs (CLV −3% to −5% in every league). No filtered result has been
computed. Expectation: the baseline's CLV is below 0 in every league; A and B make
fewer, shorter-priced bets, and I expect their CLV to be closer to 0 but not above it.

**How it runs:** `soccer-stats backtest-edge12-filters` (`edge12_filters.py`),
`backfill.yml` input `edge12_filters` (no key, 0 credits, prints and uploads a 7-day
artifact, never pushes to data-log), dispatched once on the research branch.

### Results (2026-10-19; print-only `backfill.yml` run 39291797948, 0 credits, no key)

Order: pre-registration committed 268baf7 at 16:55:55 UTC; code c15748b at 17:01:57;
first run 39290653007 dispatched 17:02:08. That run lost Ligue 1, the Championship and
League Two to football-data read timeouts (the other five leagues' numbers were printed
and seen). The fix (e9d4f46, 17:09) only adds download retries, and refuses to run an
Understat league goals-only. Nothing in the rules, data or metrics changed. The complete
run 39291797948 (dispatched 17:10:03) is the result. Its five shared leagues match the
first run exactly. Every league scored all six seasons 2019/20–2024/25: Pinnacle's
early and close prices cover at least 90% everywhere. xG was attached to 100% of matches
in the five Understat leagues and 0% in E1–E3, as registered.

Won = win rate; model = the model's average chance on the picked side; implied =
1/decimal (margin kept). ROI per $1 and CLV with 95% ranges (2,000 match resamples);
pooled CLV also at 97.5%.

**Pooled, eight leagues**

| Rule | Bets | Won / model / implied | ROI (95%) | CLV (95%) | CLV 97.5% | Beat close | Avg odds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 8,911 | 26.6% / 35.7% / 28.4% | −5.6% (−9.7% to −1.8%) | −4.6% (−4.8% to −4.4%) | −4.9% to −4.4% | 30% | 4.52 |
| A, model > 50% | 1,560 | 44.8% / 58.7% / 47.2% | −5.7% (−11.1% to −0.5%) | −2.7% (−3.1% to −2.3%) | −3.1% to −2.3% | 32% | 2.17 |
| B, price ≤ 3.00 | 2,925 | 40.8% / 52.1% / 42.7% | −4.8% (−9.1% to −0.6%) | −3.1% (−3.4% to −2.9%) | −3.5% to −2.8% | 31% | 2.40 |

**Per league (descriptive)**: bets; won / model / implied; ROI (95%); CLV (95%)

| League | Baseline | A, model > 50% | B, price ≤ 3.00 |
| --- | --- | --- | --- |
| E0 | 1,140; 24.6 / 31.7 / 24.9%; +4.4% (−8.2 to +18.5); −4.2% (−4.9 to −3.5) | 148; 47.3 / 59.0 / 48.2%; −2.3% (−19.1 to +14.5); −2.5% (−3.7 to −1.3) | 286; 42.3 / 52.1 / 43.1%; −2.0% (−15.3 to +11.7); −3.1% (−4.0 to −2.2) |
| SP1 | 930; 24.2 / 31.4 / 25.2%; −5.7% (−19.0 to +6.9); −4.7% (−5.5 to −3.9) | 107; 48.6 / 57.0 / 46.9%; +2.3% (−17.5 to +22.3); −1.4% (−2.8 to +0.2) | 225; 43.1 / 50.2 / 41.8%; +2.0% (−13.3 to +17.9); −2.2% (−3.2 to −1.2) |
| D1 | 628; 23.7 / 29.1 / 23.7%; +3.7% (−13.9 to +22.6); −4.4% (−5.3 to −3.4) | 66; 45.5 / 58.4 / 48.1%; −6.0% (−30.7 to +19.4); −1.7% (−3.5 to +0.1) | 132; 42.4 / 51.7 / 43.1%; −0.8% (−20.6 to +19.6); −2.2% (−3.4 to −1.0) |
| I1 | 856; 19.3 / 30.2 / 24.4%; −23.4% (−35.9 to −10.4); −4.8% (−5.6 to −3.9) | 88; 43.2 / 57.6 / 47.4%; −11.5% (−33.3 to +9.2); −0.9% (−2.6 to +0.8) | 190; 37.9 / 50.6 / 42.3%; −11.2% (−27.5 to +4.6); −1.8% (−3.0 to −0.6) |
| F1 | 851; 22.2 / 30.9 / 24.6%; −4.2% (−19.1 to +10.9); −4.4% (−5.3 to −3.6) | 90; 41.1 / 58.0 / 46.7%; −12.2% (−35.2 to +10.9); −1.8% (−3.4 to −0.1) | 185; 36.2 / 51.0 / 42.0%; −13.5% (−30.5 to +3.2); −2.1% (−3.3 to −1.0) |
| E1 | 1,666; 31.1 / 40.7 / 32.2%; −4.3% (−11.5 to +3.5); −4.5% (−4.9 to −4.1) | 407; 48.2 / 59.5 / 47.9%; +0.8% (−9.0 to +10.8); −2.9% (−3.6 to −2.2) | 723; 43.2 / 53.0 / 43.5%; −0.7% (−9.2 to +7.6); −3.4% (−3.9 to −2.9) |
| E2 | 1,441; 30.1 / 40.9 / 32.4%; −9.2% (−17.4 to −1.5); −4.4% (−4.9 to −4.0) | 401; 43.4 / 59.6 / 47.3%; −9.0% (−19.0 to +1.4); −3.0% (−3.7 to −2.3) | 641; 42.3 / 53.9 / 43.7%; −2.6% (−11.6 to +5.9); −3.3% (−3.9 to −2.8) |
| E3 | 1,399; 29.2 / 39.5 / 31.3%; −5.9% (−14.1 to +2.2); −5.3% (−5.8 to −4.9) | 253; 40.3 / 57.5 / 45.6%; −12.1% (−25.0 to +1.8); −3.8% (−4.7 to −3.0) | 543; 36.1 / 50.5 / 41.2%; −12.7% (−22.6 to −2.6); −4.0% (−4.6 to −3.4) |

By season (pooled, descriptive): every season's CLV range is below 0 for all three
rules. Baseline −3.6% to −5.8%, A −1.9% to −3.6%, B −2.8% to −3.5%.

**Decision (pre-registered rule):** A has 1,560 bets with a pooled CLV range at 97.5% of
−3.1% to −2.3%. B has 2,925 bets with −3.5% to −2.8%. Neither range lies above 0, so
**neither filter passes. No live change.** (Per league, A's 95% CLV range touches 0
only in La Liga, the Bundesliga and Serie A, with 66–107 bets each. Per-league numbers
are descriptive, not judged.)

**DraftKings E0 2025/26 check (descriptive): not run as registered.** The job found no
`odds-history-*` cache (the cached DraftKings snapshots `backtest-dk` reads), neither on
this branch nor on the default branch it can restore from. GitHub likely evicted it
after 7 days without use; the last run that read it was 10 Oct. Without the
snapshots, A and B can't be replayed on DraftKings, since both need every side's price
at each look. What can be shown, from data-log's `backtest/E0_dk.json` (generated 10
Oct, the baseline's 173 settled trades), is the baseline and the baseline's own picks
that already pass each filter. These subsets are *not* rules A and B: A or B could
also bet a different side, or at the other look, in matches the baseline bet on a long
shot.

| DraftKings E0 2025/26 | Bets | Won / model / implied | ROI (95%) | CLV vs DraftKings (95%) | CLV vs Pinnacle (95%) |
| --- | --- | --- | --- | --- | --- |
| Baseline (as `E0_dk.json`) | 173 | 23.7% / 31.4% / 25.1% | −13.4% (−38.3% to +14.1%) | −6.2% (−7.3% to −4.9%) | −6.3% (−7.6% to −4.9%) |
| Baseline picks with model > 50% | 13 | 53.8% / 57.1% / 48.7% | +7.8% (−53.1% to +59.0%) | −3.8% (−6.7% to −0.6%) | −3.6% (−6.6% to −0.1%) |
| Baseline picks priced ≤ 3.00 | 34 | 41.2% / 48.8% / 41.5% | −3.6% (−40.9% to +39.7%) | −4.5% (−6.4% to −2.6%) | −4.6% (−6.5% to −2.7%) |

## Verdict (Model 12% filters)

**Neither filter is worth keeping.** Both filters do what the owner hoped in one way:
they drop the long shots where the model overrates its chances most. Bets fall from
about 8,900 to 1,560 (A) or 2,925 (B), average odds from 4.5 to about 2.2–2.4, and the
average loss against Pinnacle's close shrinks from 4.6% to 2.7% (A) or 3.1% (B).
But the model still overrates its picks by a wide margin. Model favourites it gives
58.7% win 44.8% of the time, against 47.2% implied by the price. The filtered bets
still lose to the closing price in every league and every season, and lose money
overall. A smaller loss is still a loss, and the pre-registered bar (CLV range above 0)
isn't close: both upper ends are about −2.3% or lower. The live Model 12% test can stay
as the owner's paper test or be stopped. Adding either filter would only make it lose
more slowly. No handover.

## Price-band edge rule (owner, 20 Oct; pre-registered 2026-10-20, before any code or run)

**Owner's request.** The match rule bets the side with an edge, but in a three-way market
an edge often sits on a side that isn't the favourite, and the model's underdog edges look
like its mistakes. Dig into how often the underdog wins when the model disagrees with the
price, and test a stricter edge on underdogs and a looser one on favourites, so fewer,
better bets might win. The live numbers that prompted this (Model 12% trades and E0's
DraftKings backtest: in the 3.50–6.00 band the model said about 28%, the price 22%, and
15–18% won) are why the bands were chosen, so they are not evidence for the rule.

**What is already known (disclosed).** The Model 12% filters test above used the same
data: baseline CLV −4.6% (8,911 bets), A (model above 50%) −2.7%, B (price 3.00 or
shorter) −3.1%, every season below 0. So I expect every band's CLV to be below 0 at every
threshold, the favourite bands least so. This test differs in two ways: each band gets its
own minimum edge, chosen on early seasons only, and favourites may qualify below 12%.

**Data (identical to the Model 12% filters test).** The model's walk-forward chances
(`backtest.walk_forward`, Dixon-Coles refitted every 7 days on the 730 days before each
window, from 2019-07-01, burn-in 2 seasons, xG weight 0.7 in E0, SP1, D1, I1, F1 and
goals only in E1, E2, E3; no look-ahead); Pinnacle's own early 1X2 from football-data
(PSH/PSD/PSA, quoted, margin kept); CLV = entry odds × Pinnacle's Shin-fair close − 1.
Leagues E0, SP1, D1, I1, F1, E1, E2, E3; only seasons where Pinnacle's early and close
prices both cover 90% of played matches. Edge = model chance × quoted decimal − 1.

**Split (fixed now).** Development 2019/20–2022/23. Check 2023/24–2024/25, used only once,
after the rule below is frozen by the code from development alone. 2025/26 and later are
dropped before anything is computed.

**Bands (by the side's Pinnacle early quoted decimal price o).**
- `fav`: home or away, o < 2.00
- `mid`: home or away, 2.00 ≤ o ≤ 3.50
- `dog`: home or away, 3.50 < o ≤ 6.00
- `long`: home or away, o > 6.00
- `draw`: the draw, at any price

**Step 1, descriptive (development only).** Every side with edge > 0, per band × claimed
edge bucket (0–5%, 5–10%, 10–15%, 15–20%, 20–30%, 30%+): sides, the model's average
chance, the implied chance (1/o), the win rate, ROI per $1 and CLV, each with a 95% range.
This answers "how often does the underdog win when the model disagrees".

**Step 2, the rule, chosen on development only.** For each band and each threshold t in
{2%, 5%, 8%, 12%, 15%, 20%, 25%, 30%}: the band's sides with edge ≥ t, each scored on its
own (a match can give a home and a draw side). The band's threshold is the t with the
highest mean CLV among the t with at least 200 development sides (ties: the higher t). A
band is switched **off** when that best mean CLV is 0 or below.

**Step 3, the frozen rule R.** Per match, among the sides that clear their band's
threshold (bands that are off can't), bet the one with the highest edge (ties: home,
draw, away), $1, one bet per match. If every band is off, R makes no bets and the result
is "no rule survives development".

**Step 4, the check (2023/24–2024/25, once).** R's pooled bets across the eight leagues:
bets, win rate vs model vs implied, ROI (95% range), CLV (95% range), beat-the-close.
**Decision:** R is worth a live paper test if its pooled CLV 95% range lies above 0 with at
least 300 bets (one test, so 95%). ROI is reported, not judged.

**Descriptive alongside (not judged).** On the same check seasons: the baseline (12% on
every side, the live rule), filters A and B, and R* = the same selection without
switching any band off (each band at its best development t whatever its sign), so the
owner can see whether band thresholds beat one flat 12% out of sample. R per band and
per league. Ranges are percentile bootstraps (2,000 draws, fixed seeds) resampling
matches.

**How it runs.** `soccer-stats backtest-band-edges` (`lab/band_edges.py`), `odds-check.yml`
`task=band-edges`: no key, 0 credits, never pushes; log and a 7-day artifact. One run.

### Results (2026-10-20; `odds-check.yml` run 39388494286, 0 credits, no key)

**Order.** Pre-registration c6b8aff (07:34:45 UTC), code a43f8cf, then the one run
39388494286 (dispatched 07:44:15 UTC on a43f8cf). Nothing was run before the
pre-registration and nothing has been run since.

**Data.** Eight leagues, 2019/20–2024/25 all scored (Pinnacle early and close coverage
≥ 90% in every season; 2025/26 dropped first): E0 2,215 matches, SP1 2,212, D1 1,782,
I1 2,185, F1 1,971, E1 3,184, E2 2,984, E3 3,020. Development 13,007 matches, check 6,546.

**Step 1: how often the side the model likes wins (development, every side with edge > 0).**
"Model" is the model's average chance, "implied" 1/price at Pinnacle early (margin
included), ROI per $1 and CLV vs Pinnacle's fair close with 95% ranges (matches resampled).

| Band | Sides | Model | Won | Implied | ROI | CLV |
| --- | --- | --- | --- | --- | --- | --- |
| Favourite (< 2.00) | 1,420 | 63.1% | 57.1% | 58.7% | −2.8% (−7.2% to +1.8%) | −2.4% (−2.7% to −2.1%) |
| Middle (2.00–3.50) | 5,620 | 43.2% | 36.0% | 38.1% | −5.6% (−8.7% to −2.2%) | −3.4% (−3.6% to −3.2%) |
| Underdog (3.50–6.00) | 3,124 | 27.7% | 21.3% | 23.0% | −6.6% (−13.1% to −0.2%) | −5.0% (−5.4% to −4.7%) |
| Long shot (> 6.00) | 1,570 | 15.5% | 11.6% | 11.9% | +7.2% (−7.9% to +23.5%) | −6.1% (−6.9% to −5.4%) |
| Draw | 4,018 | 26.3% | 23.6% | 24.3% | −3.4% (−9.3% to +2.3%) | −3.1% (−3.4% to −2.9%) |

In every band the side the model likes wins a little *less* often than the price says,
not more, and a bigger claimed edge doesn't help: favourites at a 20%+ edge won 50.5%
(model 70.3%, implied 55.7%, 91 sides); underdogs at 15–20% won 17.0% (model 27.0%,
implied 23.0%). The long-shot ROI is one season's luck: its CLV is the worst of all.

**Step 2: thresholds (development).** Best mean CLV per band among thresholds with ≥ 200
sides: favourite 2% (−2.3%, 1,139 sides), middle 30% (−2.8%, 537), underdog 30% (−4.3%,
766), long shot 30% (−5.6%, 686), draw 2% (−3.4%, 3,215). Every best CLV is below 0, so
**every band is switched off**.

**Step 3–4: the frozen rule and the check.** R makes no bets, so there is nothing to
check: **no rule survives development; no live change.**

**Descriptive on the check seasons (2023/24–2024/25, 6,546 matches, not judged).**

| Rule | Bets | Won | Model | Implied | ROI | CLV |
| --- | --- | --- | --- | --- | --- | --- |
| R* (each band at its best t, none off) | 2,336 | 30.1% | 38.6% | 32.6% | −10.7% (−17.3% to −4.3%) | −4.4% (−4.7% to −4.0%) |
| Baseline 12% (the live rule) | 2,761 | 26.1% | 35.9% | 28.6% | −13.1% (−18.6% to −6.6%) | −5.4% (−5.8% to −5.0%) |
| A, model > 50% | 489 | 46.2% | 58.9% | 47.3% | −2.3% (−11.4% to +6.9%) | −3.1% (−3.7% to −2.4%) |
| B, price ≤ 3.00 | 900 | 40.4% | 52.3% | 42.9% | −6.0% (−13.6% to +1.7%) | −3.3% (−3.8% to −2.8%) |

R* by band on the check: favourite 608 bets, won 54.9% vs 58.5% implied, CLV −2.6%;
middle 249, won 38.6% vs 36.1%, ROI +7.8% (−8.9% to +25.3%) but CLV −4.0%; underdog
375, won 17.1% vs 22.2% (model 32.5%), ROI −23.5%, CLV −5.6%; long shot 223, won 6.7%
vs 12.4% (model 18.9%), ROI −45.0%, CLV −11.0%; draw 881, won 21.9% vs 23.2%, CLV −3.5%.
The baseline's CLV range is below 0 in every one of the eight leagues (−4.6% to −6.3%).

**Verdict.** The owner's idea is right about direction: the further the side is from
favourite, the worse the model's picks do (CLV −2.4% on favourites to −6.1% on long
shots in development, −2.6% to −11.0% on the check), so being stricter on underdogs and
looser on favourites loses *less* than the flat 12% (R* −10.7% vs −13.1% ROI, CLV −4.4%
vs −5.4%). But no band at any threshold beats Pinnacle's close: even the model's
favourites win less often than the price implies. Taking fewer bets trims the losses;
it doesn't find a winning subset. No live change; the paper tests run as they are.

## Favourites coming back from behind (owner, 24 Oct; pre-registered 2026-10-24, before any code or data is loaded)

**Owner's idea.** Back the pre-match favourite in play after it falls behind, on the bet that
favourites come back more often than the in-play price allows. Phase 1 (this test) uses free
data only and asks the necessary first question: do favourites come back more often than a
fair, time-scaled in-play model expects? If they don't, a market priced like that model
already prices the comeback and phase 2 (in-play prices, credits) isn't worth buying.
0 credits, no key, no live change. Descriptive research: nothing here opens a trade.

**Matches and seasons.** Development 2017/18–2024/25 (start years 2017–2024), the window of
the other lab work. Every match from 1 July 2025 is dropped before anything is computed;
2025/26 stays a possible holdout (`lab.harness.Holdout`, locked). Leagues: E0, SP1, D1, I1,
F1 (both events) and E1, E2, E3 (event B only, see below). Played matches only.

**The favourite.** Pinnacle's own closing 1X2 from football-data (PSCH/PSCD/PSCA; never the
average or Bet365 fallback), margin removed with Shin. The favourite is the side (home or
away) with the larger fair win chance. Strength bands by that chance: **45–55%, 55–65%,
65–75%, 75%+**. Matches whose favourite is under 45%, or without Pinnacle's close, are left
out (counted).

**Events** (each match can enter both; within an event, a match counts once):
- **Event A, conceded first:** the first goal of the match is scored by the underdog (an own
  goal counts for the side credited with it). Goal minutes from Understat's per-match shot
  data (`getMatchData`, result "Goal" or "OwnGoal", with its minute), E0, SP1, D1, I1, F1
  only. Understat's own-goal side convention is taken as the one that rebuilds
  football-data's final score in more matches; any match whose rebuilt final score differs
  from football-data's FTHG/FTAG is dropped and counted (a data check, not an outcome
  read). The Championship, League One and League Two have no Understat data; ESPN's
  historical summaries for 2017–2024 would be about 13,000 requests with unknown coverage,
  so event A leaves them out in phase 1 (stated in the report). First-goal minute bands:
  **0–30, 30–60, 60+** (Understat's minute; stoppage time counts in its band).
- **Event B, behind at half-time:** football-data's HTHG/HTAG, all eight leagues. Any
  deficit; the 1-goal and 2+-goal splits are reported beside it (descriptive).

**Outcomes after each event:** the favourite's final win, draw and loss rates, and "avoided
defeat" (win or draw), with 95% ranges from resampling matches.

**Benchmark: a fair time-scaled in-play model.**
- Pre-match goal means (favourite λf, underdog λu): independent Poisson means fitted by least
  squares to Pinnacle's margin-free closing 1X2 **and** closing over/under 2.5 (PC>2.5/PC<2.5,
  Shin), the same fit as `team_totals.implied_means`. The total needs the over/under price
  (the h2h alone can't pin it: round 13). Matches without Pinnacle's closing over/under get no
  benchmark and are counted; the benchmark is reported only for league-seasons where it
  covers at least 90% of the event's matches (the coverage table says which).
- Remaining goals: each side's goals after the event are Poisson with mean λ × (minutes left /
  90), minutes left = 90 − event minute (event A: the first goal's minute, capped to 0–90;
  event B: 45). A uniform scoring rate is the stated simplification; real goal rates rise
  late in matches, so this model, if anything, leans toward more late goals being needed.
  The favourite wins if its remaining goals exceed the underdog's by more than the deficit;
  draws if by exactly the deficit.
- Per match: predicted P(win), P(draw), P(avoid defeat) given the score at the event.

**Tests (the family).** Primary measure: realized − predicted favourite **win** rate
(per-match residual y − p, averaged), with a match-resampled range. Cells: event A × 4
strength bands × 3 minute bands (12) and event B × 4 strength bands (4), plus each event
pooled over bands (2): **18 tests, 99.722% ranges** (Bonferroni). "Avoided defeat" and draw
residuals are reported at the same level, descriptive. Calibration per event: a logistic
slope and intercept of the outcome on logit(predicted P(win)), pooled (descriptive; 1 =
perfectly scaled). Per-league tables at 95%, descriptive.

**Verdict rule.**
- **Gap found** if any of the 18 win residual ranges is entirely above 0: favourites win more
  often than the fair model says in that cell. That is the condition for proposing phase 2.
- **Below the model** if ranges sit entirely below 0 (favourites come back less often than the
  model; backing them in play at fair-model prices would lose).
- Otherwise **no gap shown.** Phase 1 can't say whether real in-play prices already include
  any gap; only phase 2 can.

**Phase 2 note (not run; owner's decision, credits).** The Odds API's historical snapshots
cost about 10 credits per region and market, so a ≤5-credit probe can't fetch one; a live
`/odds` call during a match (1 credit) can show whether in-play prices are returned at all.
Costed in the report only if phase 1 finds a gap.

**Code.** `lab/comebacks.py`; `odds-check.yml` `task=comebacks-fetch` with `league`
(downloads and caches one league's Understat match files, prints counts only, never
outcomes) and `task=comebacks` (the analysis, all leagues pooled).

### Results (2026-10-24; `odds-check.yml` run 40082512216, 0 credits, no key; ranges 99.722% unless marked)

**Data.** Understat goal minutes joined to football-data for 9,489 of 9,519 favourite
matches in the five Understat leagues (E0 2,106, SP1 1,931, D1 1,639, I1 2,050, F1 1,763;
9–10 Understat pages missing per league; one D1 match dropped because Understat's goals
didn't rebuild football-data's score). Understat lists own goals under the side credited
with them (the convention that rebuilt every other score). The benchmark needs Pinnacle's
closing over/under 2.5, which football-data lacks for E0 in 2017/18 and 2018/19, so those
two seasons have rates but no benchmark (2,174 of 2,849 event-A matches and 2,166 of 2,879
event-B matches benchmarked). Event A's minute bands: the underdog's opener came in 0–30 in
1,717 matches, 30–60 in 821, 60+ in 311.

A first analysis run (40081691108) restored none of the five Understat caches (its restore
steps listed a different path from the save step, so the cache version differed) and saw
event A for only 819 Premier League matches an older cache held. Its event-B numbers are
identical to the ones below (football-data only). The workflow fix is commit 975ff3a; the
run above is the one reported. Nothing else changed between the two runs.

**Event A, the underdog scores first** (win = the favourite's final win rate; model = the fair
time-scaled prediction on the benchmarked matches; residual = realized − predicted):

| Favourite | Opener | Matches | Win | Draw | Avoided defeat | Model win | Win residual (99.7%) | Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 45–55% | 0–30 | 775 | 27.0% | 26.3% | 53.3% | 23.1% | +3.9% (−1.4% to +9.1%) | no gap |
| 45–55% | 30–60 | 390 | 17.4% | 29.7% | 47.2% | 13.8% | +3.6% (−3.5% to +10.0%) | no gap |
| 45–55% | 60+ | 158 | 0.6% | 27.2% | 27.8% | 3.4% | −3.4% (−3.9% to −2.8%) | below model* |
| 55–65% | 0–30 | 488 | 37.7% | 27.3% | 65.0% | 31.1% | **+8.3% (+1.3% to +15.0%)** | **above model** |
| 55–65% | 30–60 | 244 | 22.5% | 29.1% | 51.6% | 18.8% | +4.7% (−4.5% to +13.9%) | no gap |
| 55–65% | 60+ | 91 | 5.5% | 24.2% | 29.7% | 4.5% | +2.5% (−4.6% to +11.9%) | no gap |
| 65–75% | 0–30 | 277 | 46.6% | 23.5% | 70.0% | 41.4% | +2.2% (−7.2% to +12.9%) | no gap |
| 65–75% | 30–60 | 118 | 29.7% | 27.1% | 56.8% | 24.6% | +8.3% (−5.1% to +23.8%) | no gap |
| 65–75% | 60+ | 38 | 5.3% | 26.3% | 31.6% | 4.9% | +2.5% (−6.7% to +21.6%) | no gap |
| 75%+ | 0–30 | 177 | 58.8% | 20.9% | 79.7% | 54.8% | +0.2% (−13.9% to +13.2%) | no gap |
| 75%+ | 30–60 | 69 | 44.9% | 27.5% | 72.5% | 35.2% | +12.6% (−9.9% to +33.8%) | no gap |
| 75%+ | 60+ | 24 | 25.0% | 12.5% | 37.5% | 7.1% | +16.4% (−7.6% to +45.0%) | no gap |
| **Pooled** | | **2,849** | 29.1% | 26.5% | 55.6% | 24.5% | **+4.3% (+1.6% to +6.9%)** | **above model** |

\* No benchmarked favourite won (0 of 129), so resampling can't make a win and the range
collapses around −3.4%; read it as "won no more than the model's 3.4%". Its draw residual is
+11.2% (+0.9% to +23.7%): those favourites rescued draws, not wins.

Avoided-defeat residual, pooled: +6.3% (+3.1% to +9.1%). Draw residual pooled +2.0% (−0.7% to
+4.8%). Calibration of the win (logistic on logit of the model's chance): slope 0.97,
intercept +0.21, so the model ranks the comebacks right but sits uniformly too low.

By league (95%, descriptive): E0 +6.9% (+3.4% to +10.9%), I1 +6.8% (+2.9% to +11.1%), SP1
+5.5% (+1.6% to +9.5%), F1 +3.7% (−0.4% to +7.7%), D1 −2.7% (−6.7% to +1.5%).

**Event B, behind at half-time** (eight leagues):

| Favourite | Matches | Win | Draw | Avoided defeat | Model win | Win residual (99.7%) | Test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 45–55% | 1,637 | 15.8% | 25.0% | 40.8% | 10.8% | **+5.5% (+2.4% to +8.7%)** | **above model** |
| 55–65% | 795 | 20.6% | 27.3% | 47.9% | 15.1% | **+5.8% (+0.8% to +10.7%)** | **above model** |
| 65–75% | 306 | 27.5% | 26.1% | 53.6% | 21.3% | +5.0% (−3.3% to +13.5%) | no gap |
| 75%+ | 141 | 39.0% | 29.8% | 68.8% | 29.8% | +9.4% (−5.7% to +22.2%) | no gap |
| **Pooled** | **2,879** | 19.5% | 26.0% | 45.5% | 14.0% | **+5.7% (+3.5% to +8.2%)** | **above model** |

By deficit (95%): one goal behind, 2,356 matches, win 22.2% vs model 16.2%, +5.7% (+3.9% to
+7.7%); two or more behind, 523 matches, win 7.3% vs 3.9%, +5.7% (+2.8% to +8.6%), draw
residual +4.6%. Avoided-defeat residual pooled +6.6% (+3.5% to +9.8%); draw residual +0.9%
(−1.9% to +4.0%). Calibration slope 0.72, intercept −0.05: the model's chances are too spread
out, too low most of all where it says a comeback is unlikely.

By league (95%, descriptive): I1 +12.2%, E0 +8.2%, SP1 +8.2%, F1 +5.7%, E2 +4.8%, E1 +4.2%
(all ranges above 0), D1 +2.9% (−1.7% to +7.8%), E3 +1.0% (−2.5% to +4.9%).

**Verdict (pre-registered rule): gap found.** Five of the 18 tests sit entirely above 0: both
pooled tests, event B's 45–55% and 55–65% bands, and event A's 55–65% favourites who concede
in the first 30 minutes. One cell sits below (45–55% favourites who concede after 60 minutes;
see the footnote). Favourites who fall behind win about 4–6 points more often than the fair
time-scaled model says (event A 28.8% vs 24.5%; event B 19.7% vs 14.0% on the benchmarked
matches), most clearly for modest favourites (45–65%) and in the Premier League, Serie A and
La Liga; the Bundesliga shows nothing.

**What the gap is against, and two checks after the run (exploratory, not pre-registered).**
The benchmark is deliberately simple: a constant scoring rate and no game state. Two checks,
run locally on the same football-data matches after the results above were read:
- *Second halves have more goals.* Over the eight leagues' 27,341 matches, 55.5% of goals come
  after half-time. Giving event B's model that share of the remaining goals (instead of 50%)
  lowers the pooled residual from +5.7% to **+3.8% (95%: +2.2% to +5.5%)**; 45–55% +4.0%,
  55–65% +3.7%, 65–75% +2.2%, 75%+ +5.8%. About a third of the half-time gap is the scoring
  rate, not the favourite.
- *Trailing underdogs, as a mirror.* When the favourite leads at half-time (5,202 benchmarked
  matches), the underdog wins 3.6% vs the model's 3.0% (+0.6%, 95% +0.2% to +1.1%, with the
  55.5% share), draw residual +1.7%. Trailing teams in general recover a little more than a
  game-state-free model says (the leader sits back, the trailer pushes); favourites recover
  more in absolute terms, about the same in relative terms (+24% vs +20% of the model's
  chance).

So the gap is real against a fair model without game state, and partly generic. An in-play
market prices the score, the clock and usually game state; whether it prices a trailing
favourite's comeback fully is the open question, and only in-play prices can answer it.

**Phase 2 cost (not spent; the owner's and lead's decision).** The pre-registered ≤5-credit
probe isn't possible for history: one historical snapshot (`/historical/sports/{sport}/odds`,
h2h, one region) costs about 10 credits, so the cheapest test of "do historical snapshots
carry in-play prices" is **10 credits**: one Premier League snapshot at a time when matches
were in play (e.g. a Saturday about 15:50 UK), checking whether started events come back with
prices and how fresh they are. The live alternative is a **1-credit** `/odds` call during a
live match, which shows whether in-play h2h prices are returned at all; collecting a test set
that way would take months of in-play calls (each refresh 1 credit per league). If history
does carry in-play prices, a phase-2 test needs a snapshot at half-time of each kickoff slot
(one snapshot covers every match in the league that kicked off together), about 10 credits a
slot. All eight leagues and seasons would be thousands of slots (tens of thousands of
credits); a realistic design is one league over recent seasons, about 300 slots and 3,000
credits (rough estimate; `estimate`-style replay before any spend).

### Phase 2, step 1: the archive keeps in-play prices (24 Oct, owner-approved 10 credits)

`lab/inplay_probe.py` (`odds-check.yml` `task=inplay-probe`, `league`, `cap`; `hist_dates` set to
one ISO time = a historical snapshot, else a live call). One historical h2h snapshot of the
Premier League (run 40136522857, **10 credits**, 19,124 → 19,114), asked for 10 Oct 2026
14:55 UTC and served at 14:50:36, 51 minutes after four 14:00 kickoffs (half-time, minute ~45
by ESPN's goal minutes):

| Match | Score then (final) | Pinnacle home / draw / away | Books priced |
| --- | --- | --- | --- |
| Aston Villa v Brentford | 1-1 (2-2) | 3.10 / 2.79 / 2.70 | 7 |
| Chelsea v Bournemouth | 2-0 (5-1) | 1.08 / 11.27 / 38.4 | 7 |
| Sunderland v Brighton | 0-0 (0-2) | 3.31 / 2.60 / 2.74 | 6 |
| Ipswich v Fulham | 0-0 (2-1) | 3.60 / 2.66 / 2.51 | 7 |

- **All four started matches came back with in-play h2h prices**, at Pinnacle, DraftKings,
  Betfair's exchange (margin 0.0–1.3%), BetMGM, Betway, Unibet and Paddy Power; FanDuel and
  William Hill returned pre-match prices only. Book updates were 0.1–0.9 minutes old (one
  Betway quote 12.8). The prices follow the score (Chelsea 2-0 up at 1.06–1.09; the 0-0 and 1-1
  matches priced as level games), so they are true in-play prices, not stale pre-match ones.
- No favourite was trailing at half-time in this snapshot, so it says nothing yet about the
  comeback gap itself. It answers the gating question only: a historical phase-2 test can be
  bought, with Pinnacle's in-play price as the sharp benchmark.
- **Cost lever for phase 2:** the free data (football-data half-time scores, ESPN/Understat goal
  minutes) already say which kickoff slots had a favourite behind at half-time, so a test need
  only buy those slots' half-time snapshots (10 credits each), not every slot. The live 1-credit
  check (25 Oct) shows whether live in-play prices come back the same way.

**A second historical snapshot** (run 40136975819, **10 credits**, 19,114 → 19,104; a
duplicate probe from the research session, closed PR #101). Premier League, asked for 25 May
2025 15:55 UTC and served at 15:50:37, about 50 minutes after all ten final-day 15:00 kickoffs:
- All ten started matches had in-play h2h prices, from Betfair's exchange, BetMGM, Bovada,
  DraftKings, FanDuel, Pinnacle, 888sport and Unibet. Most were 4.6 minutes old, FanDuel's 8.7
  (FanDuel quoted in play then, unlike on 10 Oct 2026). William Hill and Marathonbet quoted none.
- **Pinnacle's quote was inconsistent with the score in some matches.** Southampton 0-1 Arsenal
  had Arsenal at 1.34 at Pinnacle (1.25 before kickoff) against 1.09–1.15 at the other books.
  Ipswich 0-1 West Ham had West Ham at 2.47 against 1.36–1.47. In the other matches Pinnacle
  was in line, as on 10 Oct 2026. So Pinnacle's archived in-play quote is sometimes stale, not
  always wrong: a test checks each one against the other books.
- Two favourites trailed at half-time (anecdotes, not a test). Liverpool, 72% before kickoff,
  were 0-1 down to Crystal Palace, with Betfair at 2.64 (38% to win). Brighton, about 50%,
  were 0-1 down at Tottenham, with Betfair at 4.4 (23%). Phase 1's base rates for a favourite
  one goal down at half-time are 30.5% (65–75% band) and 18.2% (45–55%), so the market was
  more generous than history in both.

The two probes spent **20 credits** together.

### Phase 2, step 1b: live in-play prices come through (25 Oct, owner-approved 1 credit)

One live `/odds` call (`task=inplay-probe`, `league=E0`, `cap=1`; run 40204253352, **1 credit**,
10,979 → 10,978) at 14:52 UTC, half-time of four Premier League matches that kicked off at
14:00. All four came back with live h2h prices from 8–9 books (Pinnacle, DraftKings,
Betfair's exchange, FanDuel, BetMGM, Betway, Unibet, Paddy Power), updated 0.2–1.4 minutes
before the call, and the prices matched ESPN's half-time scores: Manchester United 0-2
Bournemouth had United at 16–23.8 and Bournemouth at 1.14–1.17 (a trailing favourite, priced
live); Liverpool 2-0 Brighton had Liverpool at 1.08–1.13; Hull 1-0 Brentford and Crystal
Palace 0-0 Newcastle priced as such. Sky Bet's Manchester United line (2.9 / 2.7 / 2.7) was
stale, a reminder that some books lag in play. So live in-play betting at DraftKings' price is
possible from this API; with design C closed (the half-time price over-prices the comeback),
there is no live strategy to run on it.

### Phase 2 costing (lead brief, 24 Oct; a costed proposal, nothing pre-registered or spent)

**Prices to use.** Both probes (above) found in-play prices at Betfair's exchange, the US books
and Pinnacle, but Pinnacle's archived quote was sometimes stale (May 2025). The test therefore
checks every Pinnacle quote against the median of the other books and falls back to Betfair's
exchange when it disagrees (the quote check below).

**Planner** (`lab/comeback_plan.py`, `odds-check.yml` `task=comeback-plan`; football-data
only, no key). A kickoff slot is one league's matches that kicked off together. One historical
snapshot of that league (h2h, ten books = one region, 10 credits) catches every match in the
slot at half-time. The planner:
- uses football-data's `Time` (UK local) for kickoffs and requests kickoff + 55 min. The archive
  returns the latest 5-minute snapshot at or before that, so +50 to +55, inside the half-time
  break;
- finds the favourites the same way as phase 1 (Pinnacle's close, ≥ 45%);
- reads only which favourites trailed at half-time, never the final score.

| League | 2022/23 | 2023/24 | 2024/25 | 2025/26* |
| --- | --- | --- | --- | --- |
| E0 | 51 matches, 46 slots | 44, 37 | 50, 41 | 26, 22 |
| SP1 | 35, 34 | 44, 44 | 36, 36 | 16, 16 |
| D1 | 28, 23 | 33, 29 | 41, 35 | 10, 9 |
| I1 | 36, 35 | 34, 34 | 42, 41 | 18, 18 |
| F1 | 45, 42 | 32, 31 | 41, 39 | 21, 21 |
| E1 | 46, 37 | 57, 37 | 57, 43 | 31, 26 |
| E2 | 50, 36 | 59, 40 | 69, 41 | 19, 13 |
| E3 | 52, 36 | 70, 42 | 60, 42 | 20, 12 |

Each cell is the number of trailing favourites and the snapshots that cover them; credits = 10 ×
slots. \* football-data's 2025/26 files have Pinnacle's close for only 30–55% of matches, so the
favourites there are undercounted.

**Designs.** Each "detects" figure is the gap between the realized win rate and the market's
implied chance that a two-sided 5% test finds with 80% power, at a win rate near 20%.

| Design | Snapshots | Credits | Trailing favourites | Detects a gap of |
| --- | --- | --- | --- | --- |
| A: Premier League, 2022/23–2025/26 | 146 | 1,460 | 171 | 8.6 points |
| B: top five leagues, 2024/25 | 192 | 1,920 | 210 | 7.7 points |
| Top five leagues, 2022/23–2024/25 | 547 | 5,470 | 592 | 4.6 points |
| C: all eight leagues, 2022/23–2024/25 | 901 | 9,010 | 1,112 | 3.4 points |
| D: all eight leagues, four seasons | 1,038 | 10,380 | 1,273 | 3.1 points |

Phase 1's half-time gap after the second-half correction is +3.8 points (against a simple model,
not the market). Only C or D could detect a market gap that size, which needs about 870
matches. The key had about 19,100 credits on 24 Oct, is shared with baseball, and live spend is
about 3,600 a month, so C would take roughly half the balance. A and B can only find a large
mispricing (8 points or more). They are pilots, useful mainly to see whether the in-play market
already prices the comeback. Whether the archive has in-play prices for the Championship,
League One and League Two is unchecked; one 10-credit snapshot per league would settle it
before C or D.

**"Conceded first" (event A)** can't share snapshots: each match needs its own, a few minutes
after its goal. Phase 1 had about 360 such matches a season in the top five, so roughly 3,600
credits a season. Not proposed.

**What the pre-registered test would be** (to be written and committed before any purchase):
- *Quote check:* a book's quote counts only if it was updated after kickoff and at most 5
  minutes before the snapshot, and its implied chance for the trailing favourite is below the
  same book's pre-match price. A Pinnacle quote also has to sit within a set tolerance of the
  other passing books' median implied chance (the tolerance is fixed at pre-registration),
  else Betfair's exchange is the fair price for that match. Matches with no passing quote are
  counted and dropped.
- *Primary: bet the trailing favourite at the in-play price.* $1 flat per match at DraftKings'
  passing in-play price (the owner's book), with Betfair's exchange back price (less 2%
  commission on wins) as a second line. ROI with a match-resampled 95% range, overall and by
  phase 1's bands. CLV doesn't exist in play, so ROI is the measure. A pass needs the range
  entirely above 0.
- *Secondary: model against the in-play market.* The fair price is the exchange's prices
  normalised, or Pinnacle's Shin-fair price where it passes the quote check. Report realized
  minus market-implied win rate by band, and the phase-1 model (with the 55.5% second-half
  share) against the same market. Does it add anything beyond the price? Use a logistic blend
  weight on the model with a match-resampled range, as in the lab's other tests.
- Development and judging sets fixed in advance (for example, a pilot on B, with C minus B as
  the confirmatory set), with the confirmatory set opened once.

**Recommendation.** If the owner wants to go on: B as a pilot (1,920 credits), plus 30 credits
to check the lower leagues. Expand to C only if B's point estimate is positive and the owner
accepts the spend. Nothing is bought until the test is pre-registered and the owner approves the
cap.

## Draw no bet (owner, 24 Oct; pre-registered 2026-10-24, before any code or run)

**Owner's question.** Instead of the 3-way moneyline, bet draw no bet (DNB): back home or away,
stake refunded on a draw. The hope: a higher hit rate, and a binary result that is easier to
predict and to monitor. Test both live match rules as DNB on history, beside the same rules on
1X2, at 0 credits.

**What is already known (disclosed).** DNB is the Asian handicap at line 0. Round 2 (`docs/edge.md`,
Premier League, Pinnacle's AH from 2019/20, the main line only) found model CLV at 12% of −2.0% on
AH against −4.2% on 1X2, and a blend CLV of −0.2% to +0.8% at 2–8% edges with no range above 0.
The Model 12% filters and price-band tests (above) used the same model chances and seasons as this
test. The model overrates the side it likes in every price band, and that is a home-vs-away error,
which DNB keeps. So I expect both DNB rules' CLV below 0, DNB 12% less negative than 1X2 12%.

**Data** (as the Model 12% filters and the Lean backtest, `soccer-stats backtest-lean`):
- Model chances: `backtest.walk_forward` (weekly Dixon-Coles refits on the 730 days before each
  window, from 2019-07-01, burn-in 2 seasons, xG weight 0.7 in E0, SP1, D1, I1, F1, goals only in
  E1, E2, E3). No look-ahead.
- Leagues: the eight live domestic leagues. The Champions League is left out (no early prices).
- Seasons: 2019/20–2024/25, in each league only the seasons where Pinnacle's own early and close
  1X2 both cover at least 90% of played matches (`lean_backtest.coverage`). 2025/26 and later are
  dropped before any bet is made.
- The bet is decided at Pinnacle's **early** price (football-data PSH/PSD/PSA), as in
  `lean_backtest`; training for any fit uses matches played before the block's decision day.

**The DNB price (fixed now).**
- **Primary, synthetic from 1X2:** DNB decimal price on a side = its 1X2 price × (1 − 1/draw price),
  from Pinnacle's early quoted prices (margin kept). That is the price you get by backing the side
  and covering the draw at the same book, so it can be built live from DraftKings' h2h with no new
  market. Break-even = 1/price.
- **Fair DNB chance** (early and close) = Shin-fair p_side / (p_home + p_away) from the 1X2 prices.
- **Check, real AH 0:** where football-data's Pinnacle Asian handicap line is 0 (AHh = 0 early,
  AHCh = 0 close; PAHH/PAHA, PCAHH/PCAHA), the real DNB price. Descriptive only: the synthetic's
  margin against AH 0's, the gap between their fair chances, and both rules rescored at the AH-0
  price on those matches (a biased subset: only close matches have line 0).

**The chances (no new fit, no new parameter).**
- Model DNB: q = p_side / (p_home + p_away) from the model's walk-forward 1X2.
- Blend DNB: the same renormalisation of the Lean backtest's own walk-forward 1X2 blend
  (`lean_backtest.walk_forward`: refitted every 28 days on earlier matches, Pinnacle's close,
  at least 300 rows).
- σ_DNB for each fit: the sd (ddof 0) of (blend DNB − fair DNB at the close), home side, over that
  fit's own training rows (the away side is its mirror).

**The rules (fixed now).** One bet per match, $1.
- **DNB 12%:** edge = q_model × DNB price − 1 (the edge per stake that isn't refunded); the side
  with the larger edge if it is at least 12% (minus 1e-9); home first on a tie.
- **DNB Lean:** z = (q_blend − 1/DNB price) / σ_DNB per side; the higher z if it is at least 1;
  "strong" at 2.
- **Baselines on the same scored matches:** 1X2 Model 12% (`lab/edge12_filters` baseline) and 1X2
  Lean (`lean_backtest.bets`, all odds).
- Settlement: a win pays price − 1, a draw returns the stake (0), a loss costs 1.

**Measured** (per league, per season, pooled over the eight leagues; ranges resample matches,
2,000 draws):
- bets, won / drawn (refunded) / lost, hit rate = won / (won + lost) against break-even;
- ROI per $1 staked with its 95% range;
- CLV = entry DNB price × Pinnacle's fair DNB close − 1 (per stake not refunded), with its 95%
  range, and the same per $1 staked (× the close's no-draw chance);
- monitoring: the sd of profit per bet, and bets needed for a 5% edge to show at 95% =
  (1.96 × sd / 0.05)², for each DNB rule beside its 1X2 baseline;
- odds bands (≤ 1.50, 1.50–2.00, 2.00–3.00, 3.00–5.00, > 5.00): bets, ROI, CLV;
- calibration (descriptive): on every scored match without a draw, the home side's model, blend and
  fair price DNB chance against what happened (`calibration.reliability`), and each rule's bets.

**Pass rule (fixed now).** A DNB rule passes if its pooled CLV range at 97.5% (two rules) is
entirely above 0. A pass goes to the owner for a live DNB paper track at DraftKings (synthetic from
its h2h). If neither passes, nothing changes live. The owner may still choose a DNB paper track for
easier monitoring, but not as an edge. Lower variance on its own is not a pass: a strategy that
loses with less noise still loses. Everything else is descriptive.

**Run:** `backfill.yml` input `dnb_backtest` (`soccer-stats backtest-dnb`), 0 credits, no key;
from a branch it prints and keeps a 7-day artifact, from the default branch it writes data-log
`backtest/dnb_backtest.json`.

### Results (2026-10-24; `backfill.yml` run 40140494754 from the branch, 0 credits, no key)

Eight leagues, 2019/20–2024/25, 19,553 scored matches (draws 22.9–27.7% by league). Every
rule is on the same matches; ranges resample matches. CLV for DNB is per stake not refunded;
"per $" multiplies by the close's no-draw chance, so it compares directly with 1X2.

| Rule | Bets | Won / refunded / lost | Hit rate vs break-even | Avg odds | ROI (95%) | CLV (97.5%) | CLV per $ | Bets for a 5% edge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DNB 12% | 7,017 | 1,652 / 1,738 / 3,627 | 31.3% vs 34.1% | 3.90 | −5.0% (−8.5% to −1.3%) | −6.2% (−6.5% to −5.8%) | −4.8% | 3,737 |
| 1X2 Model 12% | 8,909 | 2,370 / 0 / 6,539 | 26.6% vs 28.4% | 4.52 | −5.6% (−9.5% to −1.7%) | −4.6% (−4.9% to −4.4%) | −4.6% | 5,520 |
| DNB Lean | 1,995 | 620 / 525 / 850 | 42.2% vs 43.2% | 2.91 | −4.2% (−9.4% to +1.0%) | −4.2% (−4.8% to −3.7%) | −3.2% | 2,062 |
| 1X2 Lean (all odds) | 2,627 | 1,068 / 0 / 1,559 | 40.7% vs 41.4% | 2.95 | −2.3% (−7.4% to +3.0%) | −3.1% (−3.5% to −2.7%) | −3.1% | 2,971 |

- **Neither DNB rule passes.** Both CLV ranges sit well below 0, in every league and every season
  (DNB 12% −4.8% to −8.0% by season; DNB Lean −3.3% to −5.5%).
- **Per dollar, DNB loses to the close about as much as 1X2** (−4.8% vs −4.6%; −3.2% vs −3.1%).
  Taking the draw out removes the model's draw errors but none of its home-vs-away error, which
  is where its edge claims come from.
- **The hit rate rises less than hoped:** 31% vs 27% for the 12% rule. The rule still finds its
  biggest claimed edges on underdogs, and an underdog's DNB price stays long (average 3.90; 49%
  of DNB 12% bets are at 3.00 or more). DNB Lean's hit rate is 42% vs 41%.
- **Noise:** about a third fewer bets are needed before a 5% edge shows (3,737 vs 5,520; 2,062 vs
  2,971), not the fourfold gain a 2.20 price would give. That is a real but modest monitoring gain.
- **The model overrates its DNB picks as it does its 1X2 picks:** DNB 12%'s bets said 43.6%,
  the price implied 34.2%, 31.3% won (slope 0.81, 0.74 to 0.89). On every match, the model's DNB
  chance is roughly calibrated in the top five leagues (slopes 0.92–1.19) but over-confident in
  the Championship and League Two (0.69, 0.59).
- **Odds bands:** DNB 12% CLV runs from −4.1% at 1.50 or shorter to −9.0% above 5.00; DNB Lean
  −3.0% to −5.0%. No band is above 0.
- **AH 0 check:** where Pinnacle's line is 0 (11–19% of matches, close games), the synthetic DNB's
  margin is 3.9–5.0% against 2.1–3.2% for the real AH 0, and their fair chances agree (mean gap
  0.001). Decided and paid at the real AH-0 price, both rules still lose to the close: DNB 12%
  1,001 bets, CLV −2.8% (−3.4% to −2.3%), ROI −3.3%; DNB Lean 436 bets, CLV −2.8% (−3.6% to −2.0%),
  ROI −2.0%. The cheaper real market narrows the loss (and these are short-priced, close
  matches), but doesn't turn it positive.

## Verdict (draw no bet)

**No DNB track: it doesn't pass, and it isn't a better way to run the same picks.** DNB changes
the bet, not the model's mistake. The model's edge claims come from rating one side above the
other more than the price does, and DNB keeps exactly that, so it loses to Pinnacle's close as
much per dollar as the 1X2 rules. The synthetic DNB we could build from DraftKings' h2h also pays
about 1.7 points more margin than a real DNB market. The noise falls by about a third, not enough
to justify a new track by itself. Nothing changes live. No handover.

### Phase 2, step 2: design B pre-registration (owner-approved 24 Oct, hard cap 1,920 credits; registered 2026-10-24 before any fetch code is written or run)

The owner approved design B at a hard cap of 1,920 credits. The +30-credit lower-league check
was not approved and is not part of this test. Everything below is frozen before any paid
call. Nothing here changes anything live: **a pass only justifies proposing design C to the
owner.**

**Sample (frozen).**
- The file `src/soccer_stats/lab/comeback_b_slots.json` (SHA-256 starting `893afb5fce500de6`),
  written by `lab.comeback_plan.slot_list` from football-data's 2024/25 files.
- Contents: 192 kickoff slots holding 210 trailing favourites in the top five leagues, 2024/25:
  - E0: 41 slots, 50 matches;
  - SP1: 36 slots, 36 matches;
  - D1: 35 slots, 41 matches;
  - I1: 41 slots, 42 matches;
  - F1: 39 slots, 41 matches.
- A trailing favourite is phase 1's: the side with the larger Shin-fair chance at Pinnacle's
  close, at least 45%, behind at half-time by football-data's HTHG/HTAG, by any margin.
- The file holds half-time scores only, nothing about how a match ended. 2025/26 is not
  touched.

**Purchase.**
- One historical bulk h2h snapshot per slot, requested at the file's `request_at`, which is
  kickoff + 55 minutes.
- Ten named books, which count as one region and cost about 10 credits a snapshot: pinnacle,
  draftkings, betfair_ex_eu, betfair_ex_uk, fanduel, betmgm, unibet_eu, sport888, bovada and
  paddypower.
- Spending rules:
  - every call goes through `CappedBudget` with cap 1,920 and keeps the 3,000-credit reserve
    on the freshest balance;
  - the first call is budgeted at 20 credits, and the run stops if any call costs more than 10;
  - an HTTP or network error stops every call;
  - a slot whose body is cached, or whose call record shows an answered call, is never bought
    again.
- A dry run (cap 0) comes first. The fetch never reads match outcomes.

**Matching a snapshot to a match.**
- The snapshot's timestamp must fall 48–62 minutes after the slot's kickoff (the half-time
  break); otherwise the whole slot is unusable.
- An event is a match when both Odds API team names map to the football-data names, via
  `odds_feed._team` against that league's 2024/25 teams, and its `commence_time` is within 30
  minutes of football-data's kickoff.
- Unmatched trailing favourites are counted and dropped.

**Quote check (per book, per match).** A book's h2h quote passes when all of these hold:
1. It has all three prices.
2. Its `last_update` (the market's, else the book's) is after the event's `commence_time`.
3. It was updated at most 5 minutes before the snapshot's timestamp.
4. Its margin-normalised chance for the trailing favourite is below that team's fair pre-match
   chance at Pinnacle's close. The price must have moved against the side that is behind.

Pinnacle has one more check. Its normalised chance for the trailing favourite must be within
**0.05** (absolute) of the median of the other passing books' normalised chances, and at least
two other books must pass. A Pinnacle quote failing this isn't used.

**Primary test: bet the trailing favourite in play at DraftKings.**
- A usable match is one whose DraftKings quote passes the quote check.
- $1 flat on the favourite to win at DraftKings' in-play decimal price. A win pays odds − 1;
  a draw or a loss costs 1. The final result is football-data's FTHG/FTAG.
- ROI is the mean profit per match. Its 95% range comes from resampling matches (percentile,
  2,000 draws, seed 0).
- **Pass:** at least 100 usable matches and the ROI range entirely above 0.
- **Fail:** fewer than 100 usable matches ("inconclusive"), or a range that reaches 0. A range
  entirely below 0 is reported as "the in-play price over-prices the comeback".

**Second line (descriptive, not part of the verdict).** The same bet at Betfair's exchange back
price, `betfair_ex_eu` then `betfair_ex_uk`, whichever passes the quote check first. A win pays
(odds − 1) × 0.98, i.e. after a 2% commission on winnings. ROI with the same range.

**Secondary (descriptive).**
1. **Realized vs market-implied win rate.**
   - The market's fair chance is Pinnacle's Shin-fair chance when Pinnacle passes both
     checks. Otherwise it is Betfair's normalised chance when Betfair passes. Otherwise there
     is none, and the match is counted out of this measure.
   - Report realized − mean fair, with the same resampled range, overall and by phase 1's four
     bands.
2. **Does the phase-1 model add anything beyond the in-play price?**
   - The model is phase 1's time-scaled Poisson: pre-match means from Pinnacle's closing 1X2
     and over/under 2.5 (`team_totals.implied_means`), conditioned on the half-time score.
     45 minutes are left, with the second half's measured 55.5% share of goals (remaining
     means λ × 0.555).
   - Fit a logistic regression: logit P(win) = a + b·logit(market fair) + c·logit(model).
   - Report c with a resampled 95% range. "Adds information" means c's range is entirely
     above 0.

**Running it.**
- After the fetch, the analysis (`task=comebacks2`, no key) reads only the cached bodies, the
  frozen slot list and football-data. It is run once.
- Any bug found afterwards is fixed, rerun and disclosed, with both runs named, as in phase 1.
- Every count is reported: slots bought, unusable slots, unmatched matches, and quotes failing
  each check by book.

### Phase 2, step 2: result (2026-10-25; run once)

**Runs.**
- Fetch: run 40144988040, from the default branch at cap 1,920. It bought 192 of 192
  snapshots at exactly 10 credits each, **1,920 credits** (19,083 → 17,163), with no stop.
  The bodies are in the cache `comeback-odds-40144988040` and that run's 7-day artifact.
- Analysis: run 40145295663, `task=comebacks2`, no key, run once.

**Counts.**
- Every slot's snapshot fell inside the half-time window: 0 missing, 0 off half-time.
- 12 of the 210 trailing favourites had no matching event, which leaves **198 usable
  matches**.
- DraftKings and Betfair passed the quote check on all 198.
- Pinnacle failed it 91 times: 66 off the other books' median by more than 0.05, 20 stale,
  4 not quoted, 1 not moved. Its fair price was used on 107 matches and Betfair's on the other
  91.
- Other books' failures: FanDuel stale 13; Bovada stale 3 and not moved 7; Paddy Power stale 1.

**Primary: $1 on the trailing favourite at DraftKings' in-play price.**
- 198 bets, 55 won (27.8%), average odds 5.48 (break-even 25.0%).
- **ROI +7.3% (95%: −19.2% to +34.3%)**.

**Verdict (pre-registered rule): fail, because the ROI range includes 0.** Design B does not
justify design C. Nothing changes live.

**Second line (descriptive): Betfair's exchange back price after 2% commission.** 198 bets,
average odds 6.17, ROI +14.9% (−13.7% to +45.5%). This range also includes 0.

**Secondary (descriptive).**
- **Realized vs market-implied:** won 27.8% against the market's fair 24.5%, a gap of
  **+3.3 points (−2.7 to +9.2)**. It points the same way as phase 1's gap (+3.8 points
  against the corrected model), but the range includes 0.
- **Blend weight of the phase-1 model beside the in-play price:** c = 0.30 (−0.58 to +1.19)
  on 196 matches, with b = 0.67 on the market. The model adds nothing detectable beyond the
  price.

**By band (descriptive only, not a test).** Four bands of a fail, none a pass criterion; a
band can't be picked after the fact.

| Favourite | Bets | Won | Avg odds | DraftKings ROI (95%) | Realized − implied |
| --- | --- | --- | --- | --- | --- |
| 45–55% | 99 | 25 | 6.72 | +29.9% (−15.4% to +78.2%) | +7.2 pts (−0.9 to +15.7) |
| 55–65% | 45 | 10 | 4.87 | −25.6% (−67.6% to +18.5%) | −3.3 pts (−14.8 to +9.2) |
| 65–75% | 37 | 12 | 4.22 | −12.5% (−53.2% to +28.4%) | −0.3 pts (−14.5 to +13.8) |
| 75%+ | 17 | 8 | 2.63 | +5.7% (−49.8% to +62.8%) | +6.2 pts (−16.8 to +28.8) |

**Reading it.**
- In 2024/25 these favourites won 27.8% of the time from behind at half-time, above phase 1's
  long-run 19.5% (eight leagues, 2017/18–2024/25). One season of 198 matches carries a range
  of about ±6 points, and the in-play market priced them at 24.5%.
- The market didn't leave a gap this test could find: the point estimates are positive, and
  every range includes 0.
- Detecting a gap of about 3 points needs the roughly 870 matches of design C (9,010
  credits).
- 45–55% favourites look best, but that is the kind of after-the-fact cut the pre-registration
  rules out. Testing it would need a new pre-registration on fresh data (another season, or
  design C's other seasons), judged on that band alone.
- Whether to spend more is the owner's call. This test spent its full 1,920 credits and stops
  here.

### Phase 2, step 3: design C pre-registration (owner-approved 25 Oct, budget 9,010 credits; registered 2026-10-25 before any design-C code is written or run)

The owner approved design C (eight leagues, 2022/23–2024/25), with a total budget of 9,010
credits, including the 1,920 already spent on B. This is a **confirmatory test on prices not
yet seen**. Design B's rules carry over unchanged. A pass only justifies proposing a live paper
test to the owner; nothing here changes anything live.

**Sample (frozen).**
- The file `src/soccer_stats/lab/comeback_c_slots.json` (SHA-256 starting `b6210148a963dc84`)
  holds design C's slots minus every slot bought in design B (`comeback_b_slots.json`): **709
  slots holding 902 trailing favourites**, written by `comeback_plan.slot_list` and sorted by
  request time.
- B's 198 usable matches have been looked at, so they are out of the judged sample. They
  appear only as a descriptive line and in a descriptive pooled C+B line.

| League | 2022/23 slots, matches | 2023/24 | 2024/25 |
| --- | --- | --- | --- |
| E0 | 46, 51 | 37, 44 | in B |
| SP1 | 34, 35 | 44, 44 | in B |
| D1 | 23, 28 | 29, 33 | in B |
| I1 | 35, 36 | 34, 34 | in B |
| F1 | 42, 45 | 31, 32 | in B |
| E1 | 37, 46 | 37, 57 | 43, 57 |
| E2 | 36, 50 | 40, 59 | 41, 69 |
| E3 | 36, 52 | 42, 70 | 42, 60 |

- Disclosure: phase 1 used these seasons' half-time and full-time scores (its development
  window was 2017/18–2024/25), so the aggregate comeback rates of these matches were seen
  then. Their in-play prices, which this test is about, have never been seen.

**Power.**
- With all 902 matches usable, the test detects a gap of **3.7 points** (realized minus
  implied, two-sided 5%, 80% power, at a win rate near 20%).
- At B's usable rate (94%, about 850 matches) it detects 3.8 points, about the ~870 matches
  needed for phase 1's corrected 3.8-point gap. That is just short.
- If the lower leagues (E1–E3) turn out unpriced, only the top five's 382 matches remain.
  That detects 5.7 points, under-powered for a 3.8-point gap. The pass rule stays the same
  either way.

**Purchase.**
- Same as B: one historical bulk h2h snapshot per slot at `request_at` (kickoff + 55 min), at
  the same ten books (one region, about 10 credits). Expected cost **7,090 credits** (709 × 10).
- Same spending rules: `CappedBudget` with the 3,000 reserve; the first call budgeted at 20;
  stop on any call over 10 or on any HTTP/network error; never buy a slot twice; dry run first.
- Snapshots before late 2022 may be 10 minutes apart. A slot whose returned snapshot falls
  outside the 48–62-minute window is counted as off half-time and never re-bought.
- **Lower-league guard (E1, E2, E3).** Slots are bought in time order. A guarded league's
  snapshot is "priced" when at least one event in it had started and has a DraftKings or
  Betfair (`betfair_ex_eu`/`betfair_ex_uk`) h2h quote updated after kickoff and at most 5
  minutes before the snapshot.
  - If a league's first 3 bought snapshots include none that is priced, the fetch buys no more
    of that league and records it in `guard.json`.
  - That league's remaining matches count as **not priced**: excluded and reported, not
    failures.
  - The guard never applies to the top five.

**Analysis.**
- Same quote check, Pinnacle median tolerance 0.05 with the Betfair fallback, 48–62-minute
  window and event matching as B.
- Matches are joined to football-data by league, season, home and away.
- **Primary:** $1 on the trailing favourite at DraftKings' passing in-play price, ROI with a
  match-resampled 95% range (2,000 draws, seed 0), on **C minus B only**.
  - **Pass:** at least 100 usable matches and the range entirely above 0.
  - **Fail:** otherwise. A range entirely below 0 reads "the in-play price over-prices the
    comeback".
- Descriptive, none of it part of the verdict:
  - Betfair after 2%;
  - realized minus implied, overall and by band;
  - the phase-1 model's blend weight c;
  - per-league and per-season tables;
  - B alone;
  - C+B pooled.
- Run once. Any bug found afterwards is fixed, rerun and disclosed with both runs named.

**Amendment, 2026-10-25, before any design-C purchase (lead review of PR #110).**
- The empty-data guard applies to **every league-season**, not only to E1–E3. Archived in-play
  prices are verified only from 2024/25 on (design B and the two probes), and about two-thirds
  of C is the top five's 2022/23 and 2023/24.
- The rule is otherwise the same. If a league-season's first 3 bought snapshots, oldest first,
  include none with a started event freshly priced by DraftKings or Betfair, no more of that
  league-season is bought, and its matches count as **not priced** (excluded and reported).
- This changes what is bought, not how a match is judged.
- If whole seasons turn out unpriced, the judged sample shrinks below the power figures above;
  the pass rule stays the same.

### Phase 2, step 3: result (2026-10-25; run once)

**Runs.**
- Fetch: run 40176031079, from the default branch at cap 7,090. It bought **607 snapshots**
  at exactly 10 credits each, **6,070 credits** (17,136 → 11,066), with no stop. The bodies are
  in the cache `comeback-odds-40176031079` and that run's 7-day artifact.
- Analysis: run 40176653428, `task=comebacks2` with `design=C`, no key, run once.
- Comeback spend in all: 1,920 (B) + 6,070 (C) = 7,990 of the approved 9,010, plus the two
  10-credit probes.

**The guard (amendment of 2026-10-25).** Three league-seasons showed no started event freshly
priced by DraftKings or Betfair in their first 3 snapshots, so no more of them was bought:

| League-season | Slots in C | Bought (unpriced) | Slots skipped |
| --- | --- | --- | --- |
| E0 2022/23 | 46 | 3 | 43 |
| F1 2022/23 | 42 | 3 | 39 |
| D1 2022/23 | 23 | 3 | 20 |

- 102 slots holding **115 matches** count as not priced (excluded and reported). The guard
  cost 90 credits on the 9 unpriced snapshots and saved about 1,020.
- Every other league-season was priced, including SP1 and I1 2022/23 and all three lower
  leagues in every season.

**Counts.**
- 709 slots: 0 missing, 0 off half-time, 102 not priced (115 matches).
- 902 trailing favourites − 115 not priced − 27 with no matching event = **760 usable rows**.
- Quote-check failures by book: DraftKings 28 (25 stale, 3 not quoted); Pinnacle 234 (152 off
  the other books' median by more than 0.05, 57 stale, 24 not quoted, 1 not moved); Betfair UK
  5 (2 stale, 3 not moved); Betfair EU 2 (not moved); FanDuel 36, BetMGM 27, Paddy Power 25,
  Bovada 19 stale (Bovada also 3 not moved).
- Pinnacle's fair price was used on 526 matches and Betfair's on 174 (700 with a fair price).

**Primary: $1 on the trailing favourite at DraftKings' in-play price, C minus B.**
- 732 bets, 123 won (16.8%), average odds 6.71 (break-even 20.9%).
- **ROI −25.1% (95%: −38.3% to −10.2%)**.

**Verdict (pre-registered rule): fail. The range is entirely below 0, so it reads "the in-play
price over-prices the comeback".** Nothing changes live. The comeback idea is closed: there
is no edge in backing the trailing favourite at the half-time price.

**Second line (descriptive): Betfair's exchange back price after 2% commission.** 602 bets,
109 won, average odds 8.22, ROI −18.1% (−34.6% to −0.1%).

**Secondary (descriptive).**
- **Realized vs market-implied:** won 17.0% against the market's fair 21.3% on 700 matches,
  a gap of **−4.3 points (−6.9 to −1.6)**. Phase 1's gap (+3.8 points) was against a model
  with no game state. The in-play market prices comebacks well above that model, and above
  what happened.
- **Blend weight of the phase-1 model beside the in-play price:** c = 0.54 (−0.05 to +1.23)
  on 698 matches (a 0.14, b 0.64). The range includes 0.

**By band (descriptive only, not a test).**

| Favourite | Bets | Won | Avg odds | Break-even | DraftKings ROI (95%) | Realized − implied (matches) |
| --- | --- | --- | --- | --- | --- | --- |
| 45–55% | 423 | 55 | 7.97 | 16.6% | −29.0% (−47.9% to −9.2%) | −3.6 pts (−6.7 to −0.2; 406) |
| 55–65% | 216 | 41 | 5.69 | 23.2% | −17.0% (−42.1% to +10.5%) | −4.4 pts (−9.8 to +0.7; 204) |
| 65–75% | 71 | 13 | 3.69 | 31.7% | −49.8% (−73.7% to −23.2%) | −15.8 pts (−23.5 to −7.0; 68) |
| 75%+ | 22 | 14 | 2.32 | 45.7% | +51.3% (−3.3% to +113.7%) | +17.9 pts (−2.8 to +37.9; 22) |

**By league (descriptive only).**

| League | Bets | Won | Win rate | Break-even | Avg odds | DraftKings ROI (95%) |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 44 | 17 | 38.6% | 30.1% | 4.78 | +49.2% (−20.7% to +139.2%) |
| SP1 | 77 | 20 | 26.0% | 24.3% | 5.57 | +9.4% (−36.7% to +65.2%) |
| D1 | 33 | 8 | 24.2% | 22.6% | 6.62 | −13.8% (−65.3% to +45.8%) |
| I1 | 57 | 9 | 15.8% | 20.6% | 6.86 | −39.0% (−74.0% to +3.4%) |
| F1 | 32 | 1 | 3.1% | 21.7% | 6.55 | −87.5% (−100.0% to −62.5%) |
| E1 | 144 | 26 | 18.1% | 20.7% | 6.55 | −19.5% (−46.8% to +11.9%) |
| E2 | 171 | 25 | 14.6% | 20.0% | 6.70 | −22.5% (−52.9% to +10.6%) |
| E3 | 174 | 17 | 9.8% | 17.8% | 7.85 | −52.3% (−72.9% to −28.5%) |

- The top five (243 bets) come to −10.7% and the three lower leagues (489 bets) to −32.2%,
  bet-weighted from the rows above (no ranges).
- The top five's C bets are 2022/23 and 2023/24 only, minus the three guarded league-seasons.

**By season (descriptive only).**

| Season | Bets | Won | Win rate | Break-even | DraftKings ROI (95%) |
| --- | --- | --- | --- | --- | --- |
| 2022/23 | 186 | 23 | 12.4% | 19.4% | −35.9% (−61.1% to −7.2%) |
| 2023/24 | 364 | 69 | 19.0% | 22.4% | −26.3% (−43.4% to −7.7%) |
| 2024/25 | 182 | 31 | 17.0% | 19.5% | −11.5% (−42.2% to +20.2%) |

(2024/25 in C is the lower leagues only; the top five's 2024/25 is design B.)

**B alone and C+B pooled (descriptive).**
- B alone (2024/25, top five): 198 bets, 55 won, ROI +7.3% (−19.2% to +34.3%), as reported in
  step 2.
- C+B pooled: 930 bets, 178 won (19.1%, break-even 21.8%), ROI **−18.2% (−30.0% to −5.1%)**.
  - Betfair after 2%: 800 bets, −10.0% (−24.6% to +5.3%).
  - Realized − implied: −2.6 points (−5.2 to −0.1) on 898 matches.
  - c = 0.53 (+0.02 to +1.10) on 894 matches.
  - Pooled bands: 45–55% −17.8% (522 bets); 55–65% −18.5% (261); 65–75% −37.0% (108); 75%+
    +31.4% (39).

**Reading it.**
- Over the 732 judged bets, trailing favourites won 16.8% of the time. DraftKings priced them
  at a break-even of 20.9% and the margin-free market at 21.3%. Backing them lost a quarter of
  the stake.
- Design B's positive season was not a pattern. Its best-looking band (45–55%, +29.9% in B)
  is −29.0% in C, the after-the-fact cut the pre-registration ruled out.
- The model's blend weight c is positive in both C (0.54) and the pooled data, with the pooled
  range just above 0. That is descriptive and it does not make a bet: the price and the model
  together still sit above what happened.
- The losses are biggest in the lower leagues (E3 −52.3%) and in France (1 win in 32), and
  the only positive bands are tiny (75%+, 22 bets). None of these are tests.
- Any new idea from these tables, laying the trailing favourite included, needs its own
  pre-registration on seasons not used here (2025/26 or later), and nothing is bought without
  the owner. The ESPN goal-timeline study (written up in its own section) stays descriptive.

## Goal timelines from ESPN (owner, 25 Oct; exploratory, free; method written before any data is fetched)

**Why.** Phase 1 only saw the score at half-time (football-data) and the first goal in the five
Understat leagues. The owner wants to know when in a match a favourite trails and how often it
comes back from each scoreline and minute. The headline is **trail first**: the underdog
scores the opening goal at any minute, including the matches where the favourite equalises
before half-time and so never appears in a half-time snapshot.

**Order rule.** Design C's pre-registration (commit dca429e) landed before any timeline was
fetched. Nothing here changes C's frozen rules or re-reads C. Everything is exploratory: a
minute or band that looks good becomes a **new** pre-registration on fresh seasons.

**Data.** `lab/timelines.py`.
- **Fetch** (`odds-check.yml` `task=timelines-fetch`, no key, counts only): ESPN's site
  scoreboard, one call per league and date, only on football-data's match days. It covers the
  eight leagues in `espn_news.SLUGS` (eng.1–eng.4, esp.1, ger.1, ita.1, fra.1), 2017/18 to
  2024/25, with 2025/26 dropped first.
  - Each day is reduced to the events' teams, ids, status, score and scoring plays (clock and
    team), and cached for good in `espn-timelines-*`.
  - At most 2 requests a second, retries on 5xx and network errors only, and a time budget
    per run. It resumes from the cache.
- **Join:** by league, season, both names (`espn_news.team_name`) and date, a day either
  side. The 90-minute and half-time scores rebuilt from ESPN's goals must equal
  football-data's, or the match is dropped and counted. Match rates are reported per league
  and season.
- **Favourites and fair means:** as in phase 1, from Pinnacle's closing 1X2 and over/under
  2.5. The benchmark is phase 1's time-scaled Poisson with a uniform scoring rate, which
  under-counts second-half goals (phase 1's exploratory check), so residuals lean positive.

**What it reports**, with match-resampled 95% ranges throughout:
1. **Trail first.** Realized win/draw/loss against the fair model from the opening goal's
   minute. Minute bands are 0–15, 15–30, 30–45 (first-half stoppage time included), 45–60,
   60–75 and 75+, reported by favourite band and by league.
2. **What happens next.** For trail-first matches where the first goal came before
   half-time: the share still behind, level or ahead at half-time, and how each group ends.
3. **Behind at a given minute.** At 15, 30, 45, 60 and 75: how often the favourite is behind,
   and the win/draw rate one down and two or more down against the model, by band.
4. **The timing curve of trail first per league, E1–E3 included** (Understat lacked them).
5. **Cost of a priced trail-first test.** One historical snapshot about 5 minutes after each
   opening goal. The wall clock is kickoff + minute, plus 17 minutes for a second-half goal.
   Goals in one league and 5-minute bucket share a snapshot. Counts are per league and season
   for 2022/23–2024/25, beside the half-time design's slots.

### Goal timelines: results (2026-10-25; exploratory, 0 credits)

**Runs.**
- Fetch: run 40176002361 (`task=timelines-fetch`). 6,636 scoreboard requests, 0 failed, no stop
  on the time budget. Every football-data match day for the eight leagues, 2017/18–2024/25, is
  in the cache `espn-timelines-40176002361`.
- Analysis: run 40184239564 (`task=timelines`). It is descriptive, like everything below.

**Join.**
- 16,109 favourites (Pinnacle's close ≥ 45%). **15,838 joined (98.3%)**.
- 30 were dropped because ESPN's goals didn't rebuild football-data's 90-minute or half-time
  score: E1–E3 22, D1 4, SP1 2, F1 2.
- 241 had no ESPN event, all from club names the join does not map yet:
  - D1 2023/24 50 and 2024/25 47 (two or three promoted clubs);
  - F1 16–23 in every season but 2022/23 and 2023/24 (one club);
  - I1 2017/18 21.
  These are whole clubs missing, mostly small promoted sides. The by-league lines for D1 and F1
  lean slightly towards the other clubs. Mapping them is a free fix for a later run.
- The fair-model benchmark needs Pinnacle's close and O/U 2.5 in a season with ≥ 90%
  coverage (phase 1's rule). 3,789 of the 4,980 trail-first matches are benchmarked.

**Reading the residuals.** Every residual is realized minus phase 1's time-scaled Poisson model.
That model spreads goals evenly over 90 minutes and knows nothing about the score. Phase 1
showed it under-counts second-half goals, so a positive residual is expected. Design C then
showed the in-play market already prices comebacks above this model, and above what happened.
A positive residual here is therefore **not** an edge against any price.

**1. Trail first (the headline).** The underdog scored the opening goal in **4,980 of 15,838
matches (31.4%)**.

| First goal | Matches (benchmarked) | Fav. won | Drew | Model's win | Win − model (95%) | Avoided defeat − model |
| --- | --- | --- | --- | --- | --- | --- |
| 0–15 | 1,709 (1,345) | 34.4% | 26.6% | 30.8% | +3.4 (+1.0 to +5.9) | +6.0 (+3.5 to +8.6) |
| 15–30 | 1,215 (907) | 29.6% | 27.6% | 25.0% | +4.9 (+1.8 to +7.6) | +4.9 (+1.7 to +8.1) |
| 30–45 | 923 (678) | 24.5% | 27.5% | 19.1% | +6.1 (+2.9 to +9.2) | +4.7 (+1.1 to +8.6) |
| 45–60 | 545 (402) | 16.3% | 30.3% | 12.4% | +3.8 (+0.4 to +7.4) | +7.6 (+2.5 to +12.4) |
| 60–75 | 334 (258) | 8.4% | 23.1% | 5.7% | +3.3 (−0.1 to +6.8) | +4.0 (−1.5 to +10.1) |
| 75+ | 254 (199) | 0.4% | 16.1% | 1.0% | −0.4 (−1.1 to +0.7) | +6.1 (+1.1 to +11.1) |
| All | 4,980 (3,789) | 25.9% | 26.6% | 22.1% | **+4.1 (+2.8 to +5.4)** | +5.6 (+4.0 to +7.1) |

- The gap against the model is about the same size from the 1st minute to the 75th, +3 to +6
  points. There is no minute where it opens up. That looks like the benchmark's known
  shortfall, not a timing pocket.

| Favourite (pre-match) | Trail first | Fav. won | Model's win | Win − model (95%) |
| --- | --- | --- | --- | --- |
| 45–55% | 2,774 | 20.5% | 17.3% | +3.7 (+2.1 to +5.4) |
| 55–65% | 1,384 | 27.7% | 23.5% | +5.3 (+2.6 to +7.9) |
| 65–75% | 544 | 36.2% | 32.7% | +2.6 (−1.9 to +7.2) |
| 75%+ | 278 | 51.1% | 44.6% | +4.6 (−2.2 to +11.5) |

| League | Trail first | Fav. won | Model's win | Win − model (95%) |
| --- | --- | --- | --- | --- |
| E0 | 653 | 32.3% | 25.8% | +7.5 (+3.9 to +11.5) |
| I1 | 579 | 32.1% | 24.0% | +7.1 (+2.9 to +11.3) |
| SP1 | 571 | 26.4% | 21.9% | +5.8 (+1.9 to +9.9) |
| F1 | 513 | 25.9% | 22.4% | +3.2 (−1.0 to +7.3) |
| D1 | 462 | 26.4% | 26.6% | −1.6 (−5.8 to +2.8) |
| E1 | 767 | 22.9% | 19.6% | +3.6 (+0.4 to +7.1) |
| E2 | 767 | 24.6% | 20.2% | +5.9 (+2.5 to +9.1) |
| E3 | 668 | 18.6% | 18.5% | −0.5 (−3.8 to +2.8) |

**2. What happens next (first goal before half-time, 3,847 matches).**

| At half-time | Share | Fav. won (95%) | Drew | Lost |
| --- | --- | --- | --- | --- |
| Still behind | 70.1% (2,697) | 19.2% (17.8 to 20.7) | 25.9% | 54.9% |
| Level | 22.1% (850) | 48.4% (45.2 to 51.6) | 35.5% | 16.1% |
| Ahead | 7.8% (300) | 81.3% (77.0 to 85.7) | 14.7% | 4.0% |

- A favourite that falls behind before half-time is still behind at the break 70% of the
  time. The 30% that are level or ahead by then never appear in a half-time snapshot. Those are
  the matches the trail-first framing adds.

**3. Behind at a given minute** (share of all 15,838 matches where the favourite is behind).

| Minute | Behind | One down: won, model, win − model (95%) | Two+ down: won, model, win − model (95%) |
| --- | --- | --- | --- |
| 15' | 9.9% | 32.7%, 28.4%, +4.2 (+1.7 to +6.9) (1,485) | 14.1%, 9.6%, +4.1 (−3.7 to +13.3) (78) |
| 30' | 15.0% | 28.2%, 22.4%, +5.3 (+3.1 to +7.4) (2,098) | 11.8%, 7.5%, +6.8 (+2.4 to +11.8) (272) |
| 45' | 17.9% | 22.2%, 16.2%, +5.9 (+4.0 to +7.8) (2,314) | 7.1%, 3.9%, +5.5 (+2.7 to +8.5) (520) |
| 60' | 18.8% | 13.8%, 9.4%, +4.5 (+2.8 to +6.1) (2,247) | 3.9%, 1.5%, +2.9 (+1.3 to +4.9) (725) |
| 75' | 18.8% | 6.9%, 3.1%, +4.1 (+2.8 to +5.3) (2,097) | 0.5%, 0.2%, +0.2 (−0.2 to +0.8) (886) |

- One goal down, the favourite's win rate drops from 33% at 15' to 7% at 75'. By favourite
  band, one down at 45': 18.1% (45–55%), 23.4% (55–65%), 30.5% (65–75%), 41.2% (75%+).
- One down at 45' (22.2% won, model 16.2%) is close to phase 1's half-time result (19.7% vs
  14.0%, any deficit), now from ESPN's timelines. On design C's priced half-time matches the market said 21.3% and 17.0% happened.

**4. Timing of trail first, E1–E3 included.** The underdog scores first in 28–34% of
favourites' matches in every league: I1 28.5%, SP1 29.5%, D1 29.9%, E0 30.9%, F1 31.2%, E2
33.0%, E1 33.8%, E3 33.9%. The median opening-goal minute is 22–27, and 32–41% of trail-first goals
(34% pooled) come in the first 15 minutes. E1–E3 have slightly more trail-first matches, and E1
and E3 slightly later first goals (medians 27 and 26, against 22–25 in the top five).

**5. Cost of a priced trail-first test** (one snapshot about 5 minutes after each opening goal,
shared within a league's 5-minute bucket; eight leagues, 2022/23–2024/25).
- **1,942 trail-first matches need 1,882 snapshots, about 18,820 credits.** The half-time design
  needed 901 slots for B and C together. Opening goals rarely share a 5-minute bucket, so almost
  every match is its own snapshot.
- The top five alone: 1,046 matches, 1,036 snapshots, about 10,360 credits.
- Per league-season: 45–118 matches, 450–1,110 credits.
- The balance is 11,066 credits.

**What this says.**
- Favourites that fall behind come back more often than an even-rate, score-blind model says,
  at every minute and in most leagues, by a fairly constant 3–6 points. That is consistent with
  phase 1, and with the market already knowing it: at half-time the market priced these
  comebacks above both the model and the outcome (design C).
- There is no minute band where the gap grows. That would have been the case for buying
  earlier-in-the-match prices.
- **Recommendation: don't buy a trail-first price test.** It would cost about twice design C,
  more than the current balance, to test a gap that the half-time prices already showed the
  market covers.
- If the owner still wants it, it would need a new pre-registration on seasons not used here
  (2025/26 onward) and the owner's approval. Nothing here is a test.

## Heavy favourites (75%+) trailing at half-time: free scope and draft pre-registration (owner via the lead, 26 Oct; superseded)

**Superseded (note added 5 Nov).** The draft below was replaced by "Design H: final
pre-registration" (frozen 28 Oct) and design H2; H ∪ H2 was run once and is
**inconclusive** (114 usable bets under 136; run 40764816980; "Heavy favourites H ∪ H2: result").
The free scope numbers stand as written.

**Why this exists.** In design C's 75%+ band, 22 bets won 14 (64%, against the market's
46%), ROI +51% (−3% to +114%). In B's 75%+ band, 17 bets won 8 (47% vs 41%), +5.7%. Pooled,
39 bets won 22, +31% (−5% to +73%). The band was picked **after** the results were seen, out
of four bands, on 39 bets, so it is a new hypothesis. It can only be tested on data that
neither B nor C used. Nothing here is a test, and nothing is bought.

**Scope run.** `lab/heavy_favourites.py` (`odds-check.yml` `task=heavy-favourites`; run
40289687098, football-data only, no key, 0 credits).
- **Favourite:** the Shin-fair pre-match chance from Pinnacle's close, else the market
  average's close (`AvgCH/D/A`).
- **Trailing:** behind at half-time on football-data's score.
- **Slots:** one league's trailing heavy favourites with the same kickoff (UK `Time` →
  UTC), one historical snapshot each at kickoff + 55 min, 10 credits.

**1a. The eight live leagues, 2025/26 and 2026/27 to date** (data B and C never used).

| League | Heavy favourites, 25/26 + 26/27 | Trailing at half-time | Slots | Credits |
| --- | --- | --- | --- | --- |
| E0 | 16 + 4 | 0 + 1 | 1 | 10 |
| SP1 | 30 + 12 | 2 + 0 | 2 | 20 |
| D1 | 25 + 7 | 1 + 1 | 2 | 20 |
| I1 | 17 + 6 | 3 + 0 | 3 | 30 |
| F1 | 24 + 2 | 2 + 0 | 2 | 20 |
| E1 | 13 + 0 | 1 + 0 | 1 | 10 |
| E2 | 1 + 1 | 0 | 0 | 0 |
| E3 | 0 | 0 | 0 | 0 |
| **Total** | **158** | **11** (10 one goal down) | **11** | **110** |

- Pinnacle's close is in football-data's 2025/26 files for only 30–55% of matches per
  league, and in none of 2026/27 so far. So 95 of the 158 favourites, and 4 of the 11
  trailing, are priced from the market average's close.

**1b. Other football-data leagues with an Odds API sport key, 2022/23–2025/26.**

| League (sport key, to confirm free) | Heavy favourites | Trailing | Slots | Credits | By season, 22/23 · 23/24 · 24/25 · 25/26 |
| --- | --- | --- | --- | --- | --- |
| N1 Eredivisie (`soccer_netherlands_eredivisie`) | 191 | 20 | 20 | 200 | 6 · 7 · 5 · 2 |
| SC0 Scottish Premiership (`soccer_spl`) | 158 | 16 | 16 | 160 | 6 · 5 · 4 · 1 |
| P1 Primeira Liga (`soccer_portugal_primeira_liga`) | 225 | 15 | 15 | 150 | 6 · 4 · 3 · 2 |
| G1 Greek Super League (`soccer_greece_super_league`) | 146 | 12 | 12 | 120 | 3 · 5 · 3 · 1 |
| T1 Turkish Super Lig (`soccer_turkey_super_league`) | 99 | 11 | 11 | 110 | 1 · 4 · 3 · 3 |
| B1 Belgian Pro League (`soccer_belgium_first_div`) | 51 | 2 | 2 | 20 | 0 · 2 · 0 · 0 |
| D2, I2, SP2, F2 (second tiers) | 21 | 2 | 2 | 20 | 0 · 1 · 1 · 0 |
| **Total** | **891** | **78** (70 one down) | **78** | **780** | 22 · 28 · 19 · 9 |

- Pinnacle's close prices every match through 2024/25. In 2025/26 the average's close fills
  in, for 97 of the 891 favourites and 3 of the 78 trailing.
- T1 2022/23 has 29 matches with no price at all.
- football-data's "extra" leagues (Austria, Switzerland, the Nordics and others) carry no
  half-time score, so they can't be counted for free and are left out.
- Archive coverage is the real unknown:
  - C's guard found the top five's 2022/23 in-play archive empty for E0, F1 and D1 (but
    priced for SP1 and I1).
  - Nobody has checked whether DraftKings quotes Greek, Turkish, Scottish or Belgian matches
    in play at all. Betfair more likely does.
  - Expect part of 1b to come back "not priced".

**Everything together: 89 trailing heavy favourites in 89 slots, 890 credits.** At C's usable
rate (81% of trailing favourites became DraftKings bets) that is **about 72 bets**. A heavy
favourite trails at half-time in about 8.5% of its matches (89 of 1,049). That is why the
counts are small: a 75%+ favourite rarely trails.

**2. Power.** The gap is the realized win rate minus the market's fair chance (about 46% in
this band), with a two-sided 95% range.

| True gap | Bets for the range to exclude 0 at 80% power | Where the expected range just touches 0 (50% power) | With ~72 bets |
| --- | --- | --- | --- |
| +12 points (what was seen) | 136 | 67 | about a 53% chance the range excludes 0 |
| +6 points (a likely shrunk value) | 542 | 266 | about a 17% chance |

- With ~72 bets, the smallest gap found 80% of the time is about 16 points.
- An ROI test at these odds (about 2.3) needs about the same numbers.
- Neither 1a, 1b, nor both together reach the 80%-power size for +12. For +6 it would take
  every trailing heavy favourite in these leagues for five to six seasons.
- Going forward: about 9 a season come from the eight leagues and about 20 from the six
  other top divisions, so about 24 usable bets a season. Reaching 136 would take more than
  five seasons.

**3. DRAFT pre-registration. Not approved, not to be bought.** It is written down so the rule
exists before any price is seen. The scope above says a purchase would most likely end
"inconclusive".
- **Rule:** $1 on the favourite priced 75%+ before kickoff (Shin-fair, Pinnacle's close,
  else the market average's close) that trails at half-time, at DraftKings' in-play price
  from the historical snapshot at kickoff + 55 min. The quote checks are C's, unchanged:
  48–62 min window, updated after kickoff, at most 5 min old, moved against the favourite.
  Betfair after 2% is the second line.
- **Sample:** a frozen slot list written from this scope, never from results:
  - the eight leagues in 2025/26 and in 2026/27 up to the freeze date;
  - N1, SC0, P1, G1, T1, B1 and the four second tiers, 2022/23–2025/26;
  - nothing B or C used.
  89 slots, 890 credits as of 26 Oct.
- **Guard:** C's, on every league-season. If the first 3 bought snapshots, oldest first, show
  no started event freshly priced by DraftKings or Betfair, buying stops for that
  league-season and its matches count as not priced.
- **Pass rule:** at least `MIN_MATCHES` 60 usable DraftKings bets **and** the ROI 95% range
  (2,000 match resamples, seed 0) entirely above 0. "Fail" is the range including or below 0.
  Under 60 usable is "inconclusive", and nothing changes either way.
  - Why 60: it is just under the 67 bets at which a true +12-point gap's expected range
    reaches 0. Below that, even a real effect of the size seen can't show.
  - C used 100. Lowering the bar here is a concession to the sample's size, and is stated
    as one.
- **Secondary (descriptive):** realized minus implied, Betfair, and per league and season.
  No further band cuts.
- **Cap:** 900 credits (89 slots at 10, plus the first call budgeted at 20), with the 3,000
  reserve. Run once, by the lead, only after the owner approves the spend.

**4. Why it might be real, and why it might not.**
- **Might be real:** an in-play price has to move fast on the score, and a goal down at
  half-time is the loudest thing on the screen. For a side that was 75%+ before kickoff, the
  gap in quality is still there in the second half (more shots, more possession, a deeper
  bench). If the market leans on the score more than on that gap, the comeback of a truly
  dominant side would be underpriced, while ordinary favourites (45–65%), whose edge is
  thinner, would not be. That is the pattern in C's bands.
- **Might not be real:**
  - It is the best of four bands, chosen after the results.
  - It rests on 39 bets, and its range already touches 0.
  - The same move has already failed once: B's 45–55% band was +29.9% on 99 bets, and the
    same band in C was −29.0% on 423.
  - C's 65–75% band, right next door, was −49.8%. A real "dominant side" effect should
    strengthen gradually with the favourite's chance, not jump from −50% to +51% at 75%.
- **The honest prior:** most of the +51% is noise. The free counts say any priced test would
  be under-powered for a realistic gap.

**Recommendation.** Don't buy now. If the owner wants to keep the idea alive cheaply, the next
step would be a forward live log, which is not a test:
- in the leagues above, when a 75%+ favourite trails at half-time (ESPN's free scoreboard),
  one live `/odds` call for that league, 1 credit, records DraftKings' and Betfair's price;
- about 30 matches a season, about 30 credits;
- it would be judged later under a rule frozen before it starts.
That needs a design and the owner's approval of its own.

## Cash-out: when to take risk off a winning underdog bet (owner via the lead, 28 Oct; exploratory, 0 credits)

**The question.** "If we bet heavy underdogs and then cash out when it's at 50%, what's the
best way to take risk off once we've squeezed out enough value that the swings after aren't
worth it?"

**Part 1: the framework.**
- **A fair cash-out never changes expected value.** It sells the position at the market's own
  chance of it winning. A fair price is a martingale: on average it equals what the position
  will pay at the end. Cashing out at a fair price swaps the same average for less spread. It
  is risk control, not profit.
- **A real cash-out offer carries a margin.** The book pays less than fair, so every cash-out
  lowers expected value by about the margin times the position's value.
- **Value isn't "squeezed out" over time.** If the bet had an edge when it was placed, the
  edge sits in the position until settlement. Selling early hands the rest of it, plus the
  cash-out margin, back to the book. A position that has gone up in value has not banked
  anything until it settles or is sold.
- **The Kelly view.** At any moment the right exposure is the Kelly stake on your current
  edge at the current in-play price.
  - A partial cash-out is just rebalancing down to that stake.
  - Cash out fully only when your edge at the current price is no bigger than what the
    cash-out costs.
  - With no edge at the live price, Kelly holds nothing, and a fair cash-out is the right
    way to get there.
- **The honest starting point.**
  - Our pre-match picks don't beat the close: Model 12% CLV −4.6%, Blend Lean −3.1%.
  - Long shots carry the biggest margin (the favourite–longshot bias in "Price-band edge
    rule").
  - A cash-out rule moves risk around. It can't turn a negative entry into a positive one.

**Part 2: a free check on data we already hold** (`lab/cashout.py`, `odds-check.yml`
`task=cashout`, run 40638748115, no key, cached snapshots only).

*What was measured.*
- The design B and C half-time snapshots are exactly the matches where the pre-match underdog
  **led at half-time**: the moment a winning underdog bet would be cashed out.
- 930 matches had a passing DraftKings in-play quote (C 732, B 198).
- For each, per $1 on the underdog at Pinnacle's pre-match close (football-data; every row
  had Pinnacle's close):
  - **hold** = the actual result;
  - **cash out at half-time** = entry odds × the underdog's margin-free chance at
    DraftKings' in-play price × (1 − margin) − 1, for margins of 0% (fair), 5% and 10%;
  - **Kelly partial** = keep the share of the position that quarter Kelly supports at
    DraftKings' live price on phase 1's in-play model chance (bankroll 100 per $1 entry),
    and cash out the rest.
- Ranges resample matches (2,000 draws).

*Read this first.*
- Every return here is **conditional on the underdog already leading at half-time**, so the
  absolute numbers (+1.7 per $1) are far above anything a real underdog strategy earns.
- Only hold against cash out is meaningful.
- This reuses design C's data, where the in-play price over-priced the trailing favourite
  (17.0% won vs 21.3% implied). It is largely the same finding seen from the leader's side.
- Underdogs that were level or behind at half-time aren't in the sample: we bought snapshots
  only where the favourite trailed.

*Results (per $1 staked pre-match).*

| Group | Matches | Underdog won vs in-play chance | Hold: mean (sd) | Fair cash-out: mean (sd) | Hold − cash out at 0% · 5% · 10% (95%) | Kelly partial at 5%: mean (sd), share kept |
| --- | --- | --- | --- | --- | --- | --- |
| All | 930 | 55.4% vs 54.0% (+1.4 pts, −1.7 to +4.5) | +1.74 (2.77) | +1.69 (0.83) | +0.05 (−0.13 to +0.23) · +0.18 (+0.01 to +0.36) · +0.32 (+0.14 to +0.50) | +1.76 (1.96), 54% |
| Design C | 732 | 57.1% vs 55.1% (+2.0, −1.5 to +5.3) | +1.76 (2.61) | +1.68 (0.80) | +0.08 · +0.21 · +0.35 (+0.16 to +0.52) | +1.75 (1.85), 51% |
| Design B | 198 | 49.0% vs 50.0% (−1.0, −7.5 to +5.2) | +1.69 (3.31) | +1.74 (0.93) | −0.05 · +0.09 · +0.22 (−0.22 to +0.68) | +1.78 (2.32), 64% |
| Underdog priced 3.0–4.0 | 242 | 63.2% vs 60.9% (+2.3, −3.5 to +8.0) | +1.34 (1.79) | +1.26 (0.48) | +0.08 · +0.19 · +0.31 (+0.09 to +0.52) | +1.24 (1.28), 52% |
| Heavy underdog, 4.0+ | 688 | 52.6% vs 51.6% (+1.0, −2.5 to +4.5) | +1.88 (3.03) | +1.85 (0.87) | +0.04 · +0.18 · +0.32 (+0.11 to +0.55) | +1.94 (2.12), 55% |
| Half-time chance under 40% | 132 | 40.2% vs 31.1% (**+9.0**, +0.7 to +17.2) | +2.19 (4.36) | +1.64 (0.83) | +0.55 (−0.17 to +1.30) · +0.68 · +0.81 (+0.09 to +1.56) | +2.18 (3.14), 75% |
| Half-time chance 40–55% ("cash out at 50%") | 436 | 48.4% vs 48.5% (−0.1, −4.9 to +4.5) | +1.36 (2.53) | +1.43 (0.57) | −0.07 (−0.31 to +0.19) · +0.06 · +0.18 (−0.06 to +0.43) | +1.44 (1.87), 67% |
| Half-time chance 55%+ | 362 | 69.3% vs 69.0% (+0.3, −4.4 to +4.8) | +2.04 (2.20) | +2.03 (0.96) | +0.01 · +0.16 · +0.31 (+0.11 to +0.51) | +1.99 (1.35), 30% |

- No underdog was priced under 3.0 pre-match: the favourites in B and C were all 45%+.

*What it shows.*
- **At a fair price, cashing out changed nothing on average** (+0.05 per $1, −0.13 to
  +0.23). It cut the spread of outcomes by about 70% (sd 2.77 → 0.83). That is the
  martingale, measured.
- **At a real cash-out margin it costs money.** It cost 0.18 per $1 staked at 5% and 0.32 at
  10%; both ranges sit above 0 in favour of holding. That is about the margin times the
  position's value (about 2.7 per $1).
- **"Cash out at 50%"** (underdog 40–55% to win at half-time): the in-play price was right
  (48.4% won vs 48.5%). Holding and a fair cash-out were the same. Any real margin makes
  cashing out the worse choice on average, with a much smaller spread.
- **The partial (Kelly) line** kept about half the position on average. It landed between
  hold and cash out on spread (sd 1.96 against 2.77 and 0.83). Its mean was slightly above
  both, because it held more where the model saw value (75% kept below a 40% half-time
  chance).
- **One hint, exploratory only.** Where the leading underdog was still priced under 40% at
  half-time, it won 40.2% against the price's 31.1% (+9.0 points, +0.7 to +17.2, 132
  matches). This is design C's over-priced trailing favourite seen from the other side, and
  it is one of several cuts. It would need its own pre-registration on unused seasons, and
  the owner's approval, before any credits.

**The answer in plain English (for the owner).**
- Cashing out doesn't lock in value. It sells your bet back at the book's price minus a fee.
- In 930 real matches where an underdog led at half-time:
  - at a fair price, cashing out left the average return exactly where holding left it, and
    removed about 70% of the swings;
  - at a typical 5–10% cash-out margin, it cost about 6–12% of the bet's value each time;
  - at your "50%" point, the in-play price was accurate, so there was nothing left to
    squeeze.
- So use a cash-out only to cut risk you can't afford. Then the smart way is partial: keep
  the share Kelly says your remaining edge supports, and sell the rest. If you see no edge at
  the live price, sell the lot.
- None of this fixes the entry. Our pre-match underdog picks lose to the closing price, and
  no cash-out rule can make a losing bet a winning one.

## In-play archive probes: how far back are half-time prices kept? (owner-approved 28 Oct)

**What and why.** The 75%+ heavy-favourite idea ("Heavy favourites (75%+)" above) needs
priced half-times that B and C never used. Design C's guard found 2022/23 unpriced for E0, F1
and D1 but priced for SP1 and I1. These probes settle where each league's archive starts.
- **Probe:** one historical bulk h2h snapshot (10 books = one region, 10 credits) per
  league-season, at kickoff + 55 min of the busiest weekend kickoff between October and
  April, taken from football-data.
- **"Priced":** design C's guard (`snapshot_priced`), meaning a started event freshly quoted
  in play by DraftKings or Betfair.
- **Walk-back:** each league walks back from its newest unknown season and stops at the first
  unpriced one. E0, F1 and D1 weren't probed.
- **Run:** `lab/archive_probe.py`, `odds-check.yml` `task=archive-probe`, run 40640666882,
  after a dry run (40640474263).
- **Spend:** 28 paid snapshots, **280 credits**. Balance 4,938,756 → 4,938,476 on the
  upgraded plan; the owner lifted the 200 cap the same day. Two snapshots came back empty and
  cost 0.
- The bodies are in the cache `archive-probe-40640666882`. That run was on a work branch,
  so its cache can't be archived. The same 28 probes were bought again from the default
  branch (run 40644746190, 280 credits, balance 4,937,476 → 4,937,196) into
  `archive-probe-40644746190`, which is archived. Every probe came back identical: the same
  snapshot times, events, books and verdicts.

| League | Season (slot) | Priced? | Started events | Books quoting in play, fresh |
| --- | --- | --- | --- | --- |
| SP1 | 2021/22 (3 Oct 2021) | **yes** | 2 | DraftKings, FanDuel, BetMGM, Bovada, Paddy Power, Pinnacle |
| SP1 | 2020/21 (3 Oct 2020) | **yes** | 2 | DraftKings, FanDuel, BetMGM, 888, Paddy Power, Pinnacle |
| SP1 | 2019/20 (3 Nov 2019) | no: the archive has no snapshot (empty, 0 credits) | 0 | none |
| I1 | 2021/22 (17 Oct 2021) | **yes** | 3 | DraftKings, FanDuel, Bovada, Paddy Power, Pinnacle |
| I1 | 2020/21 (3 Jan 2021) | no | 7 | 888 only |
| E1 | 2021/22 (2 Oct 2021) | no | 10 | none |
| E2 | 2021/22 (2 Oct 2021) | no | 12 | Pinnacle, Paddy Power, Bovada (no DraftKings or Betfair) |
| E3 | 2021/22 (2 Oct 2021) | no | 12 | none |
| N1 | 2022/23 (23 Oct 2022) | **yes** | 3 | DraftKings, Bovada, Unibet, Pinnacle |
| N1 | 2021/22 (2 Oct 2021) | no | 2 | Pinnacle, Paddy Power, Bovada |
| P1 | 2022/23 (13 Nov 2022) | **yes** | 3 | DraftKings, FanDuel, Bovada, Paddy Power, Unibet, Pinnacle |
| P1 | 2021/22 (3 Oct 2021) | no | 2 | none |
| SC0 | 2022/23 (1 Oct 2022) | **yes** | 5 | DraftKings, FanDuel, Paddy Power, Bovada, Pinnacle |
| SC0 | 2021/22 (16 Oct 2021) | no | 5 | none |
| B1 | 2022/23 (23 Apr 2023) | **yes** | 7 | all ten, Betfair included |
| B1 | 2021/22 (10 Apr 2022) | no | 7 | none |
| T1 | 2022/23 (5 Mar 2023) | **yes** | 1 | DraftKings, Bovada, Paddy Power, Unibet, Pinnacle (one started match) |
| T1 | 2021/22 (23 Jan 2022) | no | 3 | Pinnacle, Paddy Power, Bovada |
| G1 | 2022/23 (12 Mar 2023) | **yes** | 7 | DraftKings, FanDuel, BetMGM, Bovada, Paddy Power, Unibet, Pinnacle |
| G1 | 2021/22 (6 Mar 2022) | no: no snapshot (empty, 0 credits) | 0 | none |
| D2 | 2022/23 (9 Apr 2023) | **yes** | 5 | all ten |
| D2 | 2021/22 (17 Apr 2022) | **yes** | 5 | DraftKings, FanDuel, Bovada, Paddy Power, Pinnacle |
| D2 | 2020/21 (3 Jan 2021) | no | 5 | none |
| I2 | 2022/23 (1 Oct 2022) | **yes** | 7 | DraftKings, Bovada, Paddy Power, Pinnacle |
| I2 | 2021/22 (30 Apr 2022) | no | 9 | none |
| SP2 | 2022/23 (1 Oct 2022) | **yes** | 2 | DraftKings, FanDuel, Paddy Power, Pinnacle |
| SP2 | 2021/22 (10 Oct 2021) | **yes** | 3 | DraftKings, Paddy Power, Pinnacle |
| SP2 | 2020/21 (11 Apr 2021) | no | 3 | none |
| F2 | 2022/23 (12 Nov 2022) | **yes** | 9 | DraftKings, FanDuel, Bovada, Paddy Power, Unibet, Pinnacle |
| F2 | 2021/22 (2 Oct 2021) | no | 8 | none |

**What it says.**
- DraftKings' in-play prices are in the archive from **2022/23 in every league probed**:
  the six other top divisions and four second tiers newly checked, plus C's priced SP1, I1
  and the English lower leagues.
- They go back further only in Spain: SP1 to 2020/21, SP2 and D2 to 2021/22, I1 to 2021/22.
- Before mid-2020 the archive holds no snapshots at all.
- **Caveat: one snapshot per league-season tests one date.** Coverage may start part-way
  through a season, which is why C's guard checks its first three snapshots. So a "no" here
  means "not on that date". E0, F1 and D1 2022/23 (unpriced in C) fit the same picture of
  coverage arriving during 2022.
- Some unpriced seasons still had **Pinnacle** quoting in play (E2, N1 and T1 in 2021/22).
  A test whose price is DraftKings or Betfair can't use them. A Pinnacle-priced test could,
  but that would be a different rule and needs its own pre-registration.
- **Seasons newly known to be priced for a 75%+ test:** SP1 2020/21–2021/22; I1, D2 and SP2
  2021/22; N1, P1, SC0, B1, T1, G1, D2, I2, SP2 and F2 from 2022/23. The counts for these
  follow in the heavy-favourite count below.

## Heavy favourites (75%+), design H: final pre-registration (frozen 2026-10-28, before any purchase)

The owner approved buying this test on 28 Oct, via the lead. This replaces the DRAFT in
"Heavy favourites (75%+)" above. It is written and committed before any design-H snapshot is
bought, and nothing in it changes after a price is seen.

**Hypothesis (new; picked after C's results, so judged only on data no earlier test used).** A
favourite priced 75%+ before kickoff that trails at half-time wins more often than
DraftKings' in-play price implies, enough to make a profit backing it.

**Sample (frozen).** `src/soccer_stats/lab/comeback_h_slots.json`, SHA-256 starting
`4c37e90908306a4e`.
- **Built by:** `heavy_favourites --slots-out` (`odds-check.yml` `task=heavy-slots`, run
  40641592811), from football-data only, reading half-time scores, never full-time ones.
- **Favourite:** Shin-fair chance ≥ 75% from Pinnacle's close, else the market average's
  close. The file marks which (`price`).
- **League-seasons:** every one the archive probes of 28 Oct showed priced:
  - the eight leagues in 2025/26 and 2026/27 to date (to the files of 28 Oct);
  - SP1 2020/21 and 2021/22;
  - I1, D2 and SP2 2021/22;
  - N1, P1, SC0, B1, T1, G1, D2, I2, SP2 and F2 from 2022/23 to 2026/27 to date.
- **Excluded:** every slot bought by B or C (none overlap).
- **103 slots holding 103 trailing heavy favourites.** Leagues with any: N1 22, SC0 16,
  P1 16, G1 12, T1 11, I1 8, SP1 7, B1 3, D1 2, F1 2, E0 1, E1 1, SP2 1, I2 1. E2, E3, D2
  and F2 have none.
- Cups and the other leagues still being counted are **not** in this test. They can become
  a separate pre-registered sample.

**Purchase.**
- `comeback_fetch --slots H` (`odds-check.yml` `task=comeback-fetch`, `design=H`): one
  historical bulk h2h snapshot per slot at kickoff + 55 min, at the same ten books (one
  region, 10 credits).
- **Estimate 1,030 credits; cap 1,236** (estimate + 20%), run by the lead or with the lead's
  sign-off.
- The same spending rules as C:
  - `CappedBudget` with the 3,000 reserve;
  - the first call budgeted at 20;
  - stop on a call over 10 credits or any HTTP/network error;
  - never buy a slot twice;
  - a dry run first.
- Bodies go to the same `comeback-odds-*` cache: different snapshot times, and guard keys
  that don't overlap with C's.
- **Guard (C's, every league-season):** if a league-season's first 3 bought snapshots, oldest
  first, show no started event freshly priced by DraftKings or Betfair, no more of it is
  bought and its matches count as **not priced**. A league-season with fewer than 3 slots is
  bought in full.

**Analysis (run once; `comebacks2 --slots H`, `task=comebacks2`, `design=H`, no key).**
- C's quote checks, unchanged: the 48–62-minute window; updated after kickoff; at most 5
  minutes old; moved against the favourite; Pinnacle within 0.05 of the other books' median,
  else Betfair for the fair chance.
- Matches are joined to football-data by league, season, home and away, with the favourite
  priced exactly as in the slot list.
- **Primary:** $1 on the trailing favourite at DraftKings' passing in-play price. ROI per $1
  with a match-resampled 95% range (2,000 draws, seed 0).
- **Pass:** at least **100** usable DraftKings bets **and** the ROI range entirely above 0.
- **Fail:** at least 100 usable and the range includes 0 or sits below it. A range entirely
  below 0 reads "the in-play price over-prices the comeback".
- **Inconclusive:** under 100 usable bets. Nothing changes live in any case. A pass only
  justifies proposing a live paper track to the owner.
- **Secondary (descriptive):** the realized − implied win-rate gap with its range, against the
  in-play price's margin-free chance; Betfair after 2%; per league and per season; Pinnacle-
  vs average-priced favourites; the phase-1 model's blend weight c where Pinnacle's
  over/under exists.

**What to expect, stated before buying.**
- At C's usable rate (81%), 103 matches give about **83 usable bets**, under the 100
  minimum. The most likely verdict is therefore "inconclusive", whatever the prices show.
- With 83 bets, a true +12-point gap would show a range above 0 about 59% of the time. A
  6-point gap would only show it about 20% of the time.
- The purchase still buys the only fresh prices that exist for these league-seasons. Pooling
  them later with a separately pre-registered cup or extra-league sample would need its own
  rule, written before that sample's prices are seen.

### Design H amendment: buy now, judge with H2 (lead sign-off, 28 Oct; committed before any H snapshot is bought)

The lead signed off design H (commit ee40368, 103 slots, cap 1,236) on 28 Oct, with one
amendment, because H alone is expected to give only about 83 usable bets. This changes only
when and how H is judged. The sample, the purchase, the guard and the quote checks above stay
as frozen.

- **Buy H now.** The snapshots go into the `comeback-odds-*` cache, which is in
  `cache_archive.PAID`, so they are archived for good.
- **H's outcomes stay unread.** No `comebacks2 --slots H` run, and nothing that joins H's
  prices to results, until one of these comes first:
  - a second sample, **H2** (the cups and the extra leagues), has its own frozen
    pre-registration and slot list committed; or
  - **30 Nov 2026**.
  Only the fetch's own counts may be read before then: calls, credits, the guard and how many
  snapshots are priced. None of these reads a result.
- **If H2 is frozen in time: judged sample = H ∪ H2**, under one pass rule written in H2's
  pre-registration:
  - at least **136** usable DraftKings bets **and** the ROI range entirely above 0;
  - the caveat stated up front that cups and minor leagues may behave differently from the
    leagues above.
- **If H2 is not frozen by 30 Nov 2026:** H is judged alone under its rule above (≥100 usable
  bets and the ROI range above 0). The most likely verdict is then "inconclusive".
- **Why:** this stops H's result from steering which cups or leagues go into H2.

**Disclosure (28 Oct, Research lab).** While checking the cash-out test's hold line, one local
check computed a single pooled result (hold ROI and win rate) over the 299 underdogs at 4.0+ in
2024/25 and 2025/26 of the eight main leagues that designs B, C and H had bought (and one over
the 106 at 3.0–4.0, none of them H's). Nine of those 299 were design H's matches. H's matches were never looked at on their own, nothing
read H's in-play prices, and no H-only number exists. Every later check leaves H's matches
out of any result. H's judgement is unchanged. The same work fixed the result join that H's
analysis will use (`comebacks2.result_row`): 31 of H's matches are in SC0, G1 and B1, where a
pair can meet twice at the same ground.

### Design H2P: the domestic cups' pre-match prices (purchase plan, 28 Oct; committed before any H2P snapshot is bought)

**Why.** H2 (the cups and extra leagues for the 75%+ idea, see the H amendment above) needs to
know which cup favourites were priced 75%+ before kickoff. football-data has no cup prices and
ESPN kept none, so the cups' pre-match prices have to be bought first. H2P buys only those
pre-match prices. The in-play half-time snapshots for the 75%+ favourites it finds come later,
in H2's own pre-registration.

- **Slot file:** `src/soccer_stats/lab/h2_cup_prematch_slots.json`, SHA-256
  `97976174c8c5a10c9087b3323136344d1884e4b40f6fc5039e94661ce9fca614` (385,107 bytes). Built
  by `lab/heavy_more.py --prematch-out` (`odds-check.yml` `task=heavy-more`, run 40723506826,
  0 failures, not out of time) and rebuilt byte for byte from that run's log.
- **Sample:** the six domestic cups (FA Cup, EFL Cup, Copa del Rey, DFB-Pokal, Coppa Italia,
  Coupe de France), 2021/22 to 2026/27 to date. One snapshot per cup kickoff slot that holds
  at least one match **not level at half-time** (ESPN's half-time score; a level match can't
  have a trailing favourite). That is 1,686 matches in 911 kickoff slots. No two slots share a
  snapshot.
  - FA Cup 204, Copa del Rey 201, Coppa Italia 156, EFL Cup 128, DFB-Pokal 122, Coupe de
    France 100.
  - Only the half-time state chose the slots, never a result. The file keeps no score.
- **Snapshot:** one historical bulk h2h snapshot at the close (kickoff − 5 min, floored to 5
  minutes, `cup_odds.request_time`), ten books (one region, 10 credits).
- **Cost and cap:** 911 snapshots, **9,110 credits; cap 9,110**. That is 750 more than the
  roughly 8,360 first estimated from an incomplete count, so it needs the lead's approval.
- **Purchase:** `comeback_fetch --slots H2P` (`odds-check.yml` `task=comeback-fetch`,
  `design=H2P`), **from the default branch only**, so the bodies land in the paid cache
  `comeback-odds-*` (in `cache_archive.PAID`) and are archived. C's spending rules apply:
  - `CappedBudget` with the 3,000 reserve;
  - the first call budgeted at 20;
  - stop on a call over 10 credits or on any HTTP or network error;
  - a dry run first;
  - each run stops after 120 minutes and the next resumes. A held snapshot is never bought
    again.
  - No guard (`"guard": false`): a pre-match snapshot has no started events to check.
- **Reads nothing about results.** The purchase and its counts read no outcome. H's own
  outcomes stay unread until H2 is frozen or 30 Nov 2026.
- **The UEFA cups are not in H2P.** Their cost is reported separately and needs its own
  approval. The Champions League closes already held (2024/25 and 2025/26, 118 snapshots on
  data-log `odds_history/UCL_close_calls.jsonl`, 384 matches, Pinnacle on 372) are reused,
  not bought.
  - UCL 2021/22, 2022/23, 2023/24 and 2026/27 to date: 122 slots, 1,220 credits.
  - Europa League: 149 slots, 1,490 credits.
  - Conference League: 148 slots, 1,480 credits.
  - Total 4,190 credits.

### H2P purchase (28 Oct, run 40744814233, default branch)

- The dry run (40744003669) said 911 to buy, none held, about 9,110 credits. The paid run then
  bought all **911 snapshots** (cap 9,110), with no stop and no error. The bodies are in the paid
  cache `comeback-odds-40744814233`, and the run dispatched the archive.
- **Spend:** the calls' own cost headers add up to **3,590 credits**. The balance fell **9,051**
  (4,608,231 → 4,599,180) over the same 4½ minutes. The key is shared (live publish, in-play
  snapshots, other teams' backfills, the baseball app), so the extra 5,461 is most likely other
  spending at the same time. Between two of this run's calls the balance often fell by 20–40
  while the call itself cost 10.
- A later free run of `heavy_more` (40744037363) rebuilt `h2_cup_prematch_slots.json` with the
  same SHA-256 (97976174…).

### Design H2U: the UEFA cups' pre-match prices (purchase plan, 28 Oct; committed before any H2U snapshot is bought)

- **Why:** the same as H2P, for the Champions League, Europa League and Conference League. The
  lead approved 4,190 credits on the condition that it is frozen first, like H2P.
- **Slot file:** `src/soccer_stats/lab/h2_uefa_prematch_slots.json`, SHA-256
  `ce759ff64a537c1443eaff3cba266ef488c3ff86078025772e28d1d4a30812e9` (223,062 bytes). It was
  built by `lab/heavy_more.py --uefa-out` (`odds-check.yml` `task=heavy-more`, run 40744037363,
  0 failures, not out of time) and rebuilt byte for byte from that run's log.
- **Sample:** 2021/22 to 2026/27 to date. One snapshot per kickoff slot holding a match not level
  at half-time, at kickoff − 5 min, ten books, 10 credits. **419 snapshots covering 1,238
  matches:** Europa League 149, Conference League 148, Champions League 122.
- **Champions League 2024/25 and 2025/26 are left out.** Their closes are already held
  (`cup_odds`; data-log `odds_history/UCL_closes.jsonl` and `UCL_close_calls.jsonl`: 118
  snapshots, 384 matches, Pinnacle priced on 372). H2 reads them from there.
- **Cost and cap: 4,190 credits**, the amount the lead approved.
- **Purchase:** `comeback_fetch --slots H2U` (`design=H2U`), from the default branch only, into
  the paid cache `comeback-odds-*`, after this file is merged. It follows H2P's rules: a dry run
  first, the 3,000 reserve, the first call budgeted at 20, a stop on a call over 10 or any
  error, resumable 120-minute runs, and no guard. It reads no result.

### H2U purchase and what the pre-match snapshots hold (28 Oct; counts only, no result read)

- **H2U purchase** (run 40753094483, default branch, after the dry run 40752365773):
  - all **419 snapshots** bought, with no stop and no error;
  - **3,800 credits** by the calls' own cost headers (380 calls at 10; 39 empty snapshots
    billed 0);
  - the balance fell from 4,559,156 to 4,552,836, which is 6,320. The rest is other spending
    on the shared key in the same minutes.
  - The bodies are in the paid cache `comeback-odds-40753094483`, and the run dispatched the
    archive.
- **Coverage** (`lab/prematch_coverage.py`, `odds-check.yml` `task=prematch-coverage` on
  `team/research`, where `heavy-espn-*` lives; H2P run 40754681982, H2U run 40754726216):

| | Snapshots with events | Matches | With a full 1X2 (Pinnacle / DraftKings) | 75%+ favourites | Of those trailing at half-time |
| --- | --- | --- | --- | --- | --- |
| H2P, domestic cups | 359 of 911 | 1,686 | 722 (722 / 336) | 115 | **13** |
| H2U, UEFA cups (bought) | 380 of 419 | 1,238 | 1,007 (1,006 / 688) | 142 | 15 |
| UCL 2024/25 and 2025/26 (held closes) | | 243 not level at half-time | 243 (238 / 5 DraftKings only) | 48 | 4 |
| H2U in all | | 1,481 | 1,250 | 190 | **19** |

- **The domestic cups are really the English cups.** 697 of H2P's 722 priced matches are FA
  Cup (418) or EFL Cup (279). The archive holds almost nothing for Copa del Rey, Coppa Italia,
  Coupe de France or DFB-Pokal before 2025/26. The DFB-Pokal has no full 1X2 from either book.
- **Trailing 75%+ favourites by competition:**
  - FA Cup 9, EFL Cup 4;
  - Champions League 8, Europa League 6, Conference League 5.
  - Three of these are from 2021/22 (FA Cup 2, Europa League 1), a season the in-play archive
    may not price.
- **How these were counted.** A favourite is 75%+ when its Shin-fair chance from Pinnacle's
  full 1X2 (else DraftKings') is at least 0.75. The half-time score comes from the ESPN days
  that chose the slots. No final score was read.

### Design H2: final pre-registration (frozen 2026-10-28, before any H2 in-play snapshot is bought)

The lead approved H2 on 28 Oct: the sample, the pass rule unchanged, and the in-play purchase
up to 1,000 credits with C's guard, bought only after this plan is merged. Nothing here changes
after an H2 price is seen. H's outcomes are still unread.

**Hypothesis.** H's, unchanged: a favourite priced 75%+ before kickoff that trails at
half-time wins more often than DraftKings' in-play price implies, enough to make a profit
backing it.

**Sample (frozen).** `src/soccer_stats/lab/comeback_h2_slots.json`, SHA-256
`aeadf2893841fba2791d7f50d5dbab158380851ade80c312d6a885e114b841e0` (32,928 bytes).
- **Built by:** `lab/h2_slots.py` (`odds-check.yml` `task=h2-slots`, run 40755843673, on
  `team/research` where `heavy-espn-*` is saved). The file was rebuilt byte for byte from
  the run's log.
- **What it reads:** pre-match prices and half-time scores only. The extra leagues' join to
  ESPN matches records by their 90-minute score, as `heavy_more` always has. It keeps nothing
  of that score and reads no result.
- **Kickoffs:** before 28 Oct 2026 00:00 UTC.
- **70 slots holding 70 trailing 75%+ favourites, one match per slot:**
  - **Domestic cups** (H2P's bought pre-match prices): FA Cup 9, EFL Cup 4.
  - **UEFA cups** (H2U's bought prices and the held Champions League closes): Champions League 8
    (4 of them from the held closes), Europa League 6, Conference League 5.
  - **Extra leagues** (football-data's Pinnacle close, else the average's; ESPN half-time):
    China 13, Russia 7, Norway 6, Mexico 4, Austria 2, Argentina 1, Brazil 1, Romania 1,
    Sweden 1, Switzerland 1, USA 1.
- **Favourite:** Shin-fair chance ≥ 0.75.
  - Cups: from the pre-match snapshot at kickoff − 5 min (Pinnacle's full 1X2, else
    DraftKings').
  - Held UCL closes: the bought close (Pinnacle, else DraftKings).
  - Extra leagues: football-data's close.
  - The file records the price source per match (`price`).
- **The KeyError fix** (with this plan): `heavy_more.extra_league` failed in a season without
  a heavy favourite. Fixed, the five leagues add Russia 7 and Argentina 1. Poland and Finland
  add none because ESPN joins none of their matches (0 joined), so their half-time state is
  unknown. Japan has no trailing heavy favourite.
- **Nothing overlaps B, C, H or X** (other competitions; a test checks it).

**Purchase.**
- `comeback_fetch --slots H2` (`odds-check.yml` `task=comeback-fetch`, `design=H2`), from the
  default branch only, after this plan is merged.
- One historical bulk h2h snapshot per slot at kickoff + 55 min, ten books, 10 credits.
- **Estimate 700 credits; cap 1,000** (the lead's approval). A dry run first (done locally:
  70 to buy, about 700).
- **C's guard on every league-season** (`"guard": true`): if its first 3 snapshots show no
  started event freshly priced by DraftKings or Betfair, no more is bought and its matches
  count as **not priced**. A league-season with fewer than 3 slots is bought in full.
  - Russia (7) is likely unpriced in play by DraftKings; the guard limits it to about 70
    credits.
- Same spending rules as C and H: the 3,000 reserve, the first call budgeted at 20, a stop
  on a call over 10 credits or any HTTP or network error, never buying a slot twice.
- Spend and balance are reported after the run.

**Analysis (run once, after H2 is bought; no key).**
- **H's quote checks, unchanged:**
  - the 48–62-minute window;
  - updated after kickoff;
  - at most 5 minutes old;
  - moved against the favourite;
  - Pinnacle within 0.05 of the other books' median, else Betfair for the fair chance.
- **Matching the in-play event:** by both names (`prematch_coverage.same_team`) and the
  kickoff ±30 min, either way round.
- **Results** (90 minutes only; extra time and penalties never count):
  - cups and UEFA: ESPN's 90-minute score for the file's `espn_id`;
  - extra leagues: football-data's extra file (`HG`, `AG`) by league, season, teams and date.
  - The code that reads them extends `comebacks2` for these sources. It is written, tested
    and merged **before** the one analysis run, and it changes nothing in the rule.
- **Judged sample: H ∪ H2.**
  - **Pass:** at least **136** usable DraftKings bets **and** the ROI range per $1 entirely
    above 0 (match-resampled, 2,000 draws, seed 0).
  - **Fail:** at least 136 usable and the range includes 0 or sits below it. A range entirely
    below 0 reads "the in-play price over-prices the comeback".
  - **Inconclusive:** under 136 usable bets. This is stated plainly, and no other rule is
    substituted.
- **Caveat, stated up front:** cups and minor leagues may behave differently from H's
  leagues. The per-sample lines (H; the cups; the extra leagues) are descriptive only.
- **Secondary (descriptive):** H's list, plus the cups against the leagues.
- Nothing changes live in any case. A pass only justifies proposing a live paper track to the
  owner.

**Size and power, stated before buying.**
- **H:** about 83 usable (its pre-purchase estimate).
- **H2:**
  - at C's 81% usable rate, 70 × 0.81 ≈ **57**;
  - leaving Russia out as likely unpriced, 63 × 0.81 ≈ 51;
  - at 60% (DraftKings pricing cups and minor leagues in play less often), about 38–42.
- **H ∪ H2 ≈ 134–140 at C's rate (right at the 136 line), about 121–125 at 60% (short).**
- **Power** (two-sided 95% range on the win-rate gap, about 46% fair chance): 83 → 59%,
  120 → 75%, 136 → 80%, 140 → 81% for a true +12-point gap. Under a third at every size for
  +6 points.
- **Plainly:** H ∪ H2 may fall short of 136. If it does, the verdict is "inconclusive" under
  this rule. The forward live sample (design HF below) is the separate, pre-registered way to
  get more data.

### H2 purchase, first run, and an amendment to its spending rule (28 Oct; no result read)

- **Dry run** (40760576305): 70 slots, 1 held, 69 to buy.
  - The held slot is a snapshot H2P had already bought at the same time: soccer_fa_cup at
    2024-12-01 12:55Z. One historical snapshot holds every FA Cup event at that moment,
    pre-match and in play, so it serves both.
- **First paid run** (40761027899, cap 1,000): it bought 3 snapshots (30 credits; balance
  4,514,964 → 4,514,924), then **stopped on Romania** (`soccer_romania_liga_1`). The API answered
  HTTP 404 "Unknown sport" at 0 credits.
  - The key came from `heavy_more.EXTRA`, which was never checked against the sports list.
  - Moneyline's `inplay_events` registry uses the same key.
- **Amendment** (before any other H2 snapshot is bought; it changes no sample and no rule).
  `comeback_fetch` now reads the free `/v4/sports?all=true` list first. A slot whose sport key
  the API doesn't list is not bought: its league-season is marked blocked in `guard.json` and
  counts as **not priced**, like the guard's. That is one match (Romania 2022/23) unless
  another key turns out unknown. The run then resumes with the remaining 66 slots under the
  same cap (1,000 − 30 already spent).
- **The analysis** (`lab/heavy_analysis.py`, `odds-check.yml` `task=heavy-analysis`) is merged
  with this amendment, before its one run:
  - H's rows come from `comebacks2.match_rows` unchanged.
  - H2's rows go through the same quote checks: the 48–62-minute window, updated after
    kickoff, at most 5 minutes old, moved against the favourite, and Pinnacle within 0.05 of
    the median.
  - Results come from ESPN's 90-minute score (cups) or football-data's extra file (extra
    leagues).
  - The verdict uses at least 136 usable bets and the ROI range above 0.
  - It writes the app file `lab/heavy_favourites_research.json`.

### Heavy favourites H ∪ H2: result (28 Oct; `odds-check.yml` `task=heavy-analysis` run 40764816980, 0 credits, no key; run once)

- **H2 purchase, finished.** After the amendment the resumed run (40764374925, cap 970) bought
  65 snapshots for 650 credits (balance 4,499,109 → 4,498,109) and stopped cleanly. With the
  first run, H2 bought 68 snapshots for **680 credits**. Not priced: one match, Romania
  2022/23 (sport key unknown to the API). The guard blocked nothing.
- **Verdict: inconclusive.** 114 usable bets, under the 136 the rule needs. As
  pre-registered, no other rule is put in its place.
- **H and H2 together (judged):** 173 matches, 114 bets, 47 won (41.2%). On the bets with a
  fair price the gap to the price is +0.6 points (−8.0 to +9.6). ROI per $1 at DraftKings'
  in-play price is −5.2% (−28.2% to +18.8%); at Betfair after 2%, +2.1% (99 bets).
- **Descriptive lines only:**

  | Sample | Bets | Won | ROI per $1 (95% range) |
  | --- | --- | --- | --- |
  | H (league matches) | 67 | 28 | −12.0% (−39.4% to +16.5%) |
  | H2 (cups and extra leagues) | 47 | 19 | +4.6% (−33.3% to +47.9%) |
  | Cups | 20 | 8 | −6.4% (−57.1% to +49.1%) |
  | Leagues (H and H2) | 94 | 39 | −4.9% (−29.7% to +22.5%) |

- **Where the matches went:**
  - 27 matches were unmatched in the feed (23 in H, 4 in H2).
  - 9 slots fell outside the half-time window (3 in H, 6 in H2).
  - 1 match was not priced.
  - The rest failed C's quote checks.
- **Plainly:** no sign of an edge. The pooled win rate sits on the in-play price, and the range
  is wide either way. More data comes only from design HF's forward live sample, read at 136
  usable bets or on 31 May 2030.
- **App file:** `lab/heavy_favourites_research.json`.
  - The run printed `HEAVY_RESEARCH_SHA256` 879ebe1a…. The committed file (SHA 2bcfc5d0…)
    changes no number or bet. It differs only in display fields:
    - `cost`: H2's in-play cost of 680 (unknown to the code before the purchase finished),
      the total of 9,070, and readable cost labels;
    - `runs.h2_fetch`: both purchase runs;
    - each design's `series` (the chart legend; the app otherwise fell back to the comeback
      study's "C and B together");
    - true minus signs in `verdict_text`.
  - `heavy_analysis.py` now writes the same fields, so a rebuild gives the committed file.

### Design HF: the forward live sample, pre-registration (28 Oct; written before any of its outcomes exists)

The lead approved (28 Oct) Moneyline extending the live half-time snapshots (`inplay.yml`) to
more competitions: the domestic cups, the Europa League and Conference League, football-data's
ten extra divisions and `heavy_more`'s sixteen leagues. That costs about 1,100–1,400 credits a
month. This section fixes how that forward data will be judged, before any of it is read. It is
a **separate sample**: never pooled with H ∪ H2, and never used to change H's or H2's verdict.

- **Competitions:**
  - every competition `inplay.yml` snapshots, from the day each one's first live snapshot is
    logged (its own start date);
  - the live leagues already snapshotted since 28 Oct count from 28 Oct.
- **Data:**
  - the in-play log (`odds_log/<code>_inplay_<YYYY-MM>.jsonl` on data-log, ESPN's score per
    row), and the pre-match every-book log for the favourite's price;
  - The new competitions' files (Moneyline, #153, merged 28 Oct; added here before any
    outcome is read):
    - **Competitions:** 34 in all, registered in `soccer_stats/inplay_events.py`
      (`COMPETITIONS`).
      - The domestic cups FAC, EFLC, CDR, DFBP, CI and CDF.
      - UEL and UECL (UCL as before).
      - Football-data's extras N1, P1, SC0, B1, T1, G1, D2, I2, SP2 and F2.
      - `heavy_more`'s sixteen: AUT, SWZ, DNK, NOR, SWE, POL, ROU, FIN, IRL, RUS, JPN, CHN,
        USA, MEX, BRA and ARG.
    - **`odds_log/<code>_inplay_<YYYY-MM>.jsonl`:** one row per started match and book, with
      the kind (inplay55/inplay75), `minutes_since_kickoff`, prices, `last_update`, `age_min`
      and ESPN's score, clock, state and goals.
      - The names are the Odds API feed's own; the analysis maps them by
        `prematch_coverage.same_team` and the kickoff.
      - The ESPN fields can be null. A row without ESPN's half-time score has no half-time
        state, so it is left out and counted.
    - **`odds_log/<code>_events_<YYYY-MM>.jsonl`:** the kickoffs from the free events list.
    - **`odds_log/inplay_calls_<YYYY-MM>.jsonl` and `inplay_events_calls_<YYYY-MM>.jsonl`:** the
      call records.
      - A league-kind pauses for 7 days after 6 empty calls. Its matches are simply not in the
        sample, and the pauses are counted.
- **Favourite:**
  - the side whose Shin-fair chance is at least **0.75**, from Pinnacle's last pre-kickoff
    h2h quote in the logs;
  - else DraftKings' last pre-kickoff quote, where Pinnacle has none;
  - the source is recorded per match.
- **Trailing at half-time:** the favourite is behind on ESPN's half-time score. The in-play
  row's own score at the snapshot must agree. A row where they disagree is left out and
  counted.
- **Bet:** $1 on the trailing favourite at DraftKings' price in the first in-play snapshot
  (kickoff + 55 min), passing C's quote checks:
  - the snapshot 48–62 minutes after kickoff;
  - the quote updated after kickoff;
  - at most 5 minutes old;
  - moved against the favourite.

  Betfair after 2% is the second line where it is logged.
- **Result:** ESPN's 90-minute score (extra time and penalties never count). Football-data's
  result is the check where it has the match.
- **When it is judged.** Usable bets (rows passing the checks, counted without any result)
  are counted at each monthly review. The outcome is read **once**:
  - when the count first reaches **136**; or
  - on **31 May 2030**, whichever comes first (the lead's date, chosen 28 Oct before any HF
    data exists).

  No result is looked at before then.
- **Pass:** at least 136 usable DraftKings bets **and** the ROI range per $1 entirely above 0
  (match-resampled, 2,000 draws, seed 0).
- **Fail:** at least 136 usable and the range includes 0 or sits below it.
- **Inconclusive:** under 136 on 31 May 2030.
- Per-competition lines are descriptive only. Nothing changes live in any case. A pass only
  justifies proposing a live paper track to the owner.
- **Expected pace:** about 24 usable bets a season from the cups, UEFA and the extra leagues
  (the scope's figure), plus the live leagues' share (about 9 a season). At roughly 33 a
  season, 136 would take about four seasons, close to the 31 May 2030 date. A slower pace
  ends "inconclusive" on that date.
- **Amendment, 2 Nov (no HF outcome read; no rule changed):**
  - Two of the 34 listed competitions add nothing new.
  - **Romania (ROU)** was never snapshotted. The Odds API doesn't list
    `soccer_romania_liga_1` (28 Oct), so it never entered `inplay_events.COMPETITIONS`.
  - **Russia (RUS)** is dropped from the snapshots (lead, 2 Nov, through Moneyline). Its
    first weekend logged 10 rows, all Pinnacle; DraftKings never priced it in play.
    - Its rows logged before the drop stay on data-log and in the sample.
    - Without a DraftKings in-play price they can't give a usable bet, so they change no
      count.
  - 32 competitions keep logging. The expected pace above is not re-estimated. It can only
    fall a little, and a slower pace ends "inconclusive" on 31 May 2030, as already set.

## Strategy search with a locked holdout (owner via the lead, 28 Oct): design, written before any search runs

**The owner's ask.** "Study the data we already have to find a strategy (position sizing,
when to cash out…) that would have had positive ROI. I know this can be overfitting, but we
can try first." This is an open search, built so luck can be told from a real edge
afterwards. This section is the design. It was written and committed before any search code
ran, and the results will follow below it with run ids.

**1. The holdout, locked first.**
- `lab.harness.Holdout` locks every football-data row from **2024-07-01 onward**
  (2024/25, 2025/26, 2026/27) in all eight leagues.
- Also locked: every live paper ledger and odds log on data-log, and DraftKings' 2025/26 E0
  file (`E0_dk.json` and its trades).
- The search scores 2017/18–2023/24 only. In practice, seasons where Pinnacle's early and
  close prices both cover ≥ 90% are the ones scored: 2019/20–2023/24, `lean_backtest`'s rule.
- The comeback snapshots (B, C, H) are spent on their own tests. They appear only in the
  in-play exit arms, labelled exploratory, and never in the multiple-comparison check.

**2. The search space.** Every rule tried is logged as an arm and counted, losers included.
- **Base selections**, all walk-forward on earlier data, refit every 28 days:
  - (a) the raw model's best side at an edge ≥ t;
  - (b) Blend Lean's z ≥ k on the blend;
  - (c) the market alone: every side in a price band.
  - t ∈ {0, 5, 12, 20%}, k ∈ {0.5, 1, 2}.
- **Filters**, at most two combined:
  - league (each of eight);
  - price band (≤1.50, 1.50–2.00, 2.00–3.00, 3.00–5.00, >5.00);
  - edge or z band (the pooled quintiles of the search window);
  - Lean's driver (market/model);
  - side (home/draw/away);
  - favourite/underdog;
  - day of week (weekend/midweek);
  - kickoff cluster (lone kickoff vs a shared slot);
  - team-strength gap (the model's rating gap in quintiles);
  - line movement (below).
- **Line movement.** football-data holds only two prices, the early one (about 2–4 days out)
  and the close. A rule that uses the move from early to close can only be decided **at the
  close**. Those arms bet at Pinnacle's close and are judged on ROI only: their CLV is 0 by
  construction, and that is said beside them. Rules decided at the early price can't see
  the move.
- **Markets:**
  - 1X2;
  - draw no bet (from the 1X2, as in "Draw no bet");
  - Asian handicap and over/under 2.5 at Pinnacle's own prices, through
    `match_markets.clean_prices`, with the model's chances from the same walk-forward score
    matrices.
- **Sizing**, applied to each selection's bets in time order:
  - flat $1;
  - ¼ and ½ Kelly on the blend's chance (where one exists), capped at 5%;
  - a stop rule: stop a rule for the rest of its season after a 20-unit drawdown.
  Sizing changes the money curve, not which bets are placed. It is reported beside flat and
  never counted as a separate edge.
- **Exits (exploratory, the comeback sample only):** hold, full cash-out and Kelly partial
  cash-out at half-time, as in "Cash-out". These arms are outside the multiple-comparison
  check because their data has been spent.

**3. Scoring, inside the search window only.**
- For each arm: bets, ROI per $1 and CLV against Pinnacle's Shin-fair close, each with a
  match-resampled 95% range (2,000 draws, seed 0).
- An arm with fewer than 100 bets is kept in the count and flagged.

**4. Correcting for the search.**
- **Number of arms tried:** every arm, losers included.
- **The best arm** by mean CLV, and the best by ROI.
- **The bootstrap of the maximum** (White's reality check):
  - recentre every arm's per-bet CLV to mean 0 (the no-skill null);
  - resample matches jointly across all arms 2,000 times;
  - take the maximum mean CLV over arms in each draw.
  The p-value is the share of draws whose maximum reaches the best arm's real mean. The same
  is done for ROI.
- **The share of arms with CLV above 0,** against the share the recentred null gives. Prices
  carry a margin, so most arms should sit below 0. A real edge has to beat the null's share,
  not 50%.

**5. Finalists and the holdout.**
- **Rule, fixed now:** an arm is a finalist only if:
  - its CLV 95% range is entirely above 0 in the search window;
  - it has at least 300 bets;
  - the reality-check p for CLV is below 0.05.
  At most three, ranked by the lower end of the CLV range. Line-movement arms (CLV 0 by
  construction) can't qualify.
- If no arm passes, the holdout stays locked and the search ends with "no strategy found".
- Otherwise the holdout is opened **once**, for the finalists only, with a logged reason
  (`Holdout.unlock`), and they are scored on 2024/25 onward with the same metrics.
- A finalist whose holdout CLV range is above 0 becomes a pre-registered live paper track.
  Nothing goes live otherwise, and the owner decides.

**Delivery:**
- `lab/strategy_search.py` and `odds-check.yml` `task=strategy-search`, no key (no purchase
  is planned);
- results in this section with run ids;
- a plain-English summary for the owner: what was tried, what the best looked like, how
  likely that was luck, and what the holdout said.

**Implementation notes (28 Oct, written with the code and before the full run;
`lab/strategy_search.py`).** These pin down choices the design left open. None was picked
from a result. The only run before this note was a two-league smoke test (E1 and E2, 200
draws) to check the code works; it is not a result.
- **Refits:** the model refits weekly (`backtest.walk_forward`, as every backtest here); the
  blend and σ every 28 days (`lean_backtest.walk_forward`).
- **Lean bases** exist only for 1X2 and draw no bet, the markets with a fitted blend. AH and
  over/under have the edge and every-side bases.
- **Filters:**
  - "Strength gap" = |model home chance − model away chance|, cut at the window's quintiles;
  - "Weekend" = Saturday or Sunday;
  - "Shared kickoff" = another match in the league kicks off at the same date and time
    (football-data's `Time`);
  - "Favourite" = the side with the highest margin-free early chance in its market;
  - edge and z quintiles are cut per market;
  - driver = "market" when z with the model's term removed reaches 1.
- **Every side** bets every side of every match, so its arms hedge within a match. They
  still count as arms.
- **The reality check's universe** is the arms that could be finalists: those with at least
  300 bets. A 2-bet arm can't be a finalist, so it can't set the bar. The same check over
  every arm is printed beside it.
  - Each arm gets an adjusted p: the share of draws whose recentred maximum reaches its
    mean. A finalist needs p < 0.05. For the best arm this is White's p.
  - The no-skill null's share of arms above 0 is measured on the same draws.
- **Sizing** runs on the finalists and the ten best arms by the CLV range's lower end, not
  on all of them. Kelly needs the blend's chance, so AH and over/under get flat and the
  stop rule only.
- **Exits:** the exploratory exit arms are the "Cash-out" section's numbers on the spent
  comeback sample. They are quoted, not rerun.
- **Holdout scoring** is written only if a finalist appears. It then reads the holdout once,
  after a logged `Holdout.unlock(reason)`, with the window's frozen cuts. With no finalist,
  no code ever reads 2024/25 onward.

### Strategy search: results (2026-10-28; `odds-check.yml` `task=strategy-search` run 40646880618, 0 credits, no key; the holdout was never read)

The first full run (40646100195, the same code without the app file) found the same best
arms and the same verdict. One arm sat on the 300-bet line between the two runs (4,542 vs
4,541 eligible), and the best arm's p moved from 0.946 to 0.944, so a few model chances
differed slightly between the two runs' inputs. The numbers below are from 40646880618,
which wrote the app file.

**Data.**
- Eight leagues, 2019/20 to 2023/24 (every season passed the 90% coverage rule): 16,283
  matches.
- About 96,000 priced sides across 1X2, draw no bet, Asian handicap and over/under 2.5.
- xG weight 0.7 in the five Understat leagues; goals only in E1, E2 and E3.

**What was tried.**
- **11,857 arms:** 11,203 decided at the early price and 654 line-movement arms at the
  close.
- 2,897 were empty and 4,771 had under 100 bets.
- 4,541 arms had 300+ bets with a CLV (the finalist universe); 5,266 had 300+ bets for ROI.

**The market as a whole** (every side, no filter; per $1, 95% ranges):

| Market | Bets | ROI | CLV |
| --- | --- | --- | --- |
| 1X2 | 48,849 | −3.6% (−4.4% to −2.9%) | −3.5% (−3.6% to −3.5%) |
| Draw no bet | 32,548 | −3.5% (−4.3% to −2.8%) | −4.7% (−4.8% to −4.7%) |
| Asian handicap | 32,566 | −2.2% (−2.3% to −2.1%) | −2.4% (−2.5% to −2.4%) |
| Over/under 2.5 | 32,458 | −3.7% (−3.9% to −3.4%) | −3.5% (−3.5% to −3.4%) |

**The best arms, and whether they beat luck.**
- **Best by CLV** (300+ bets): Asian handicap, the model's edge ≥ 0%, Premier League,
  price 2.00–3.00. 537 bets, 320 with a closing CLV.
  - CLV +1.32% (+0.83% to +1.81%); ROI +4.4% (−3.1% to +12.4%).
  - **Reality-check p = 0.944.** A search with no skill, over the same arms and draws,
    finds a best arm at least that good 94% of the time. The null's maximum reaches +2.7%
    CLV in 5% of draws.
  - Over every arm, including tiny ones, the p is 0.82.
- **Best by ROI** (300+ bets): 1X2, the model's edge ≥ 5%, Premier League, the widest
  strength gaps. 360 bets, ROI +27.1% (−5.0% to +61.0%), CLV −4.6% (−6.2% to −3.2%).
  Reality-check p = 0.65: noise.
- **Share of arms beating the close:** 92 of 4,541 arms (2.0%) have CLV above 0. A
  no-skill search would put about 50% there (95% upper 61%). The prices win almost
  everywhere.
- **The one recurring pattern:** Asian handicap sides priced 2.00–3.00 at the early price
  closed shorter.
  - All of them: 10,619 bets, CLV +0.58% (+0.45% to +0.69%).
  - ROI −2.2% (−4.0% to −0.5%).
  - It fills the top of the CLV table in many filter combinations. The reality check
    counts it as within luck for the best single arm. It loses money at Pinnacle's own
    margin. Descriptive only.
- **Line movement** (ROI only, decided at the close): the best was fading a 4-point move on
  Asian handicap away sides. 848 bets, ROI +8.5% (+2.2% to +14.8%), reality-check p = 1.0
  among the 5,266 arms.
- **Sizing on the top ten CLV arms:** all are Asian handicap, so there is no blend chance
  for Kelly. Flat profit ran from −$196 to +$23; the 20-unit stop rule cut both the losses
  and the bets.
- **Exits:** see "Cash-out". A fair cash-out never changes the average; a real one costs.

**Verdict: no strategy found.** No arm meets the finalist rule (CLV range above 0, 300+
bets, adjusted p < 0.05). The holdout stays locked and unread. Nothing goes live.

**Plain English for the owner.**
- We tried 11,857 ways of picking bets from five seasons of data. Every market's sides lose
  about 2–5% to the closing price on average.
- The best-looking rules (some showing +27% ROI or a small edge on the close) are what you
  would expect to find by luck when you look at this many. The check that asks "how good
  would the best of 11,857 random rules look?" says ours are no better than that.
- So there is nothing to test on the locked seasons, and we didn't open them. They stay
  clean for any future idea.
- App file: `lab/strategy_search_research.json` (the best arm's bets for the curve).

## Cash-out test: heavy underdogs at every score state (owner via the lead, 28 Oct; approved up to 151,000 credits; pre-registration frozen with its slot file on 2026-10-28, before any purchase)

**Up front (frozen 2026-10-28).**
- **Sample:** 2024/25 onward in every league the archive prices in play (the owner's
  choice): 54 league-seasons, 7,673 kickoff slots, **11,864 matches**, **6,402 with the
  underdog at 4.0+** (the primary band).
- **Cost:** 15,288 snapshots, 197 already held from B, C and H. **Estimate 150,910
  credits; purchase cap 151,000** (the owner's ceiling; a call never costs more than 10, so
  the estimate is an upper bound).
- **Slot file:** `src/soccer_stats/lab/cashout_slots.json`, SHA-256
  `2c5738d80db79cf39093746881bfe1a71d944f3adb30671bcba97f3a213ad1c8` (4,477,397 bytes),
  built by `odds-check.yml` `task=cashout-plan` run 40646353530 and rebuilt byte for byte
  from that run's log.
- **Expected qualifying decisions** (stated before buying, from half-time scores only, never
  results): about **700** at 4.0+. The working:
  - 4.0+ underdogs lead at half-time about 16.5% of the time;
  - about 60% of those reach a 50% in-play chance;
  - about 1.4 times as many decisions come in by the 70th minute;
  - about 81% have a usable quote (C's rate).
  That is well above the 300 minimum, unless the guard blocks whole league-seasons.
- **Pass rule (the one primary, unchanged below):** at the 5% margin, T = 0.50, stake 2%,
  the growth difference (cash-out − hold) has its 95% range above 0 on at least 300
  qualifying decisions.

**The owner's question.** "Cash out when the heavy underdog is breaking even (50-50 odds from a
steep underdog) or even winning; the trade-off risk is what we have to find." The free check
above answered it only for underdogs already leading at half-time, on design C's spent data.
This test buys a clean sample covering every score state and two moments.

**Hypothesis.** Cashing out a heavy-underdog bet once its in-play chance reaches 50%, at a
realistic 5% cash-out margin, raises long-run bankroll growth compared with holding to the
end.

**What we expect, stated before buying.**
- A fair in-play price makes cashing out a martingale, so it leaves the average return where
  it was.
- At a 5% margin the cash-out costs about 5% of the position's value each time. At small
  stakes, growth tracks the average return, so the expected verdict is **fail**.
- Cashing out can only win if the in-play price undervalues the leading underdog (the
  under-40% hint above) by more than the margin, or if stakes are large enough that cutting
  the spread outweighs the fee.

**Sample (frozen in `src/soccer_stats/lab/cashout_slots.json`; built by `lab/cashout_plan.py`,
`odds-check.yml` `task=cashout-plan`).**
- **Matches:** every played match whose underdog is quoted at least 3.0 at the pre-match close.
  - The price is Pinnacle's close, else the market average's close (`price` marks which).
  - **Primary band: 4.0 and up.** 3.0–4.0 is reported beside it.
  - Only kickoff times and closing prices are read: no half-time or full-time score.
- **League-seasons:** 2024/25, 2025/26 and 2026/27 to date (football-data's files of
  28 Oct) in all 18 leagues the archive prices in play: E0, F1, D1, E1, E2, E3, SP1, I1,
  D2, SP2, N1, P1, SC0, B1, T1, G1, I2 and F2. Earlier priced seasons (back to 2020/21 in
  SP1) are left out by the owner's choice of budget.
- **Excluded:**
  - every match bought by design B or C (spent);
  - every design H match. H's outcomes stay unread until H is judged, so they can't enter
    another test first.
  - The sample holds no cup and none of `heavy_more`'s extra leagues (AUT to ARG), so it
    never touches design H2's candidates either.
- **Budget:** at 151,000 nothing in 2024/25 onward is dropped (the frozen file's `dropped`
  is empty). The first approval was 50,000; at that size the trim would have left about
  2,200 primary matches and about 240 decisions, likely inconclusive, so the owner raised
  it.

**Purchase.**
- `comeback_fetch --slots X` (`odds-check.yml` `task=comeback-fetch`, `design=X`), run **from
  the default branch only**, so the bodies land in `comeback-odds-*` (in `cache_archive.PAID`).
- One historical bulk h2h snapshot per league kickoff slot at **kickoff + 55 min** (half-time)
  and **kickoff + 85 min** (about the 70th minute), whatever the score. Each snapshot is shared
  by every match in its slot, at the ten books (one region, 10 credits).
- A snapshot already held for B, C or H (same sport and time) is reused, never bought again.
- C's spending rules:
  - `CappedBudget` with the 3,000 reserve;
  - the first call budgeted at 20;
  - stop on a call over 10 credits or on any HTTP or network error;
  - a dry run first;
  - **cap 151,000** (the estimate is 150,910). A call never costs more than 10, so the
    estimate is an upper bound;
  - each run stops cleanly after 120 minutes and the next resumes (`--minutes`); a held
    snapshot is never bought again, so about two runs are needed.
- **Guard:** C's, per league-season. If its first 3 snapshots show no started event freshly
  priced by DraftKings or Betfair, no more of it is bought and its matches count as **not
  priced**.

**Position and rules (per $1, in kickoff order).**
- **Entry:** $1 on the underdog at its quoted pre-match close (Pinnacle's, else the average's).
  Descriptive: the same at DraftKings' early price where Moneyline's historical file has it.
- **In-play chance q** at each snapshot: DraftKings' h2h, Shin-fair. The quote must pass C's
  checks:
  - inside a 48–62 minute window at half-time, 78–92 at the 70th;
  - updated after kickoff and at most 5 minutes old.
  No passing quote at a moment = no cash-out offered then (the bet holds).
- **Hold:** the actual result (entry odds − 1, or −1).
- **Cash-out rule T at margin m:**
  - at half-time, if q ≥ T, cash out for entry odds × q × (1 − m);
  - otherwise at the 70th minute, if q ≥ T, the same;
  - otherwise hold.
  - T ∈ {**0.50** primary, 0.40, 0.60}; m ∈ {0, **0.05** primary, 0.10}.
- **Partial cash-out to the Kelly stake (secondary, half-time only):**
  - keep the share of the position that quarter Kelly supports at DraftKings' live price,
    on the phase-1 model's in-play chance (Pinnacle's 1X2 and over/under 2.5 close, the
    half-time score, 45 minutes left);
  - cash out the rest at margin m.
  - Half-time only, because football-data has no 70th-minute score.

**Measures (each with a match-resampled 95% range, 2,000 draws, seed 0).**
- Per $1: mean profit, sd, and hold − rule.
- The worst peak-to-trough drawdown of a bankroll staking a fixed 1%, 2% or 5% of itself on
  each bet in kickoff order.
- **Long-run growth:** the mean of log(1 + s × profit per $1) per bet, at stake s of 1%, 2%
  and 5%, for hold and for each rule, and the difference (rule − hold).
- Calibration of q: won vs implied, by band of q (<40%, 40–55%, 55%+) and by moment.
- Per league, per season and per moment (descriptive).

**Pass rule (one primary).**
- **Pass:** at the 5% margin, rule T = 0.50, stake 2%, the growth difference (cash-out −
  hold) has its 95% range entirely above 0, on **at least 300 qualifying cash-out
  decisions** in the primary band (4.0+). A qualifying decision is a bet the rule cashed out
  on a passing quote.
- **Fail:** at least 300 decisions and the range includes 0 or sits below it. Below 0 reads
  "cashing out lowers growth".
- **Inconclusive:** under 300 decisions.
- Every other cell (T, m, stake, band, Kelly partial) is descriptive.
- A pass only justifies proposing a live paper cash-out track to the owner. Nothing changes
  live in any case.

**Holdout note.** The sample's 2024/25 and later seasons sit inside the strategy search's
locked holdout (football-data 2024/25 onward). This test reads their in-play prices and
results for the cash-out question only. The strategy search's exit arms use the comeback
sample from before 2024/25, so that holdout stays unread for pre-match strategies.

**Analysis code (28 Oct, `lab/cashout_test.py`, `odds-check.yml` `task=cashout-test`).** It
was written while the purchase was still running and before any outcome was read. It runs
once. It pins down these points the text above left open:
- **Which matches count:** a match counts when its event is found in at least one of its two
  snapshots.
  - A match whose league-season the guard blocked is "not priced".
  - A match found in neither snapshot is "unmatched".
  - Both are left out and counted.
- **At a moment where the event is missing or DraftKings' quote fails, no cash-out is
  offered.** The bet holds.
- **The Kelly partial** treats a stake s as a bankroll of 1/s per $1 entry, as in the
  free study (`cashout.kelly_hold`).
- **The DraftKings early-price entry is left out.** Moneyline's historical DraftKings file
  is not built for these leagues and seasons.

**App file.** The finished test ships `lab/cashout_research.json`, pass or fail, in the same
shape as `lab/comeback_research.json` (title, question, rule, verdict, verdict_text, cost,
runs, preregistered, designs with by-band tables, a bets list for the curve, notes).

### Cash-out test: result (2026-10-28; `odds-check.yml` `task=cashout-test`, 0 credits, no key; first run 40706645115 from the default branch, rerun 40709968765 after the result-join fix below)

**Verdict: fail.** The primary rule (cash out at a 50% in-play chance, 5% fee, 2% stakes,
underdog 4.0+) made 570 qualifying decisions. Its growth difference against holding was
**+0.000199 per bet, 95% range −0.00022 to +0.00062** (rerun 40709968765). The range includes
0. The first run said +0.000312 (−0.00011 to +0.00073); same verdict.

**Read this first: the sample's hold line is biased by its own exclusion.**
- The sample left out every match designs B, C and H had bought ("spent"; see "Excluded"
  above). B and C hold favourites trailing at half-time, so the underdog was **leading** at
  half-time.
- In 2024/25's eight main leagues that removed 290 underdogs at 4.0+. They are most of the
  4.0+ underdogs who led at half-time there, and they won 50.3%. All 18 leagues: they are
  28% of the 4.0+ underdogs leading at half-time.
- So holding looks worse than backing long shots really is:
  - frozen sample, football-data alone, all 11,864 matches: 4.0+ hold −26.0% (−30.7% to
    −21.2%), won 13.8% vs 17.7% implied;
  - with B and C's matches put back: −17.0% (−21.9% to −12.0%);
  - 2025/26, where no B or C match was left out: −22.5% (−29.5% to −14.9%). Design H's 75%+
    favourites trailing at half-time are still left out there; their results are not read.
- That remaining shortfall is beyond the margin (5.0% on average, 3.8% at Pinnacle). It
  holds at both price sources (Pinnacle −27.1%, the average close −24.0%) and in most leagues.
  Underdogs won about 2.5 to 3.5 points less often than their closing price implied over
  these seasons. It is a pre-match fact about this sample, not something the cash-out rule
  does.
- **The cash-out comparison is still fair.** The left-out set depends only on the pre-match
  price and the half-time score, both known when the rule decides. So cash-out against hold
  per decision is unbiased for the matches kept. The verdict stands. The hold level,
  drawdowns and growth levels describe this filtered sample, not "backing 4.0+ underdogs".
- I should have seen this consequence when freezing the sample; the exclusion was declared,
  its effect was not.

**Checks on the hold line (lead, 28 Oct; `lab/cashout_check.py`, `task=cashout-check` run
40708947532, read-only, H never read).**
- The entry is the underdog's decimal close (Pinnacle's PSCH/PSCA, else the average's
  AvgCH/AvgCA). All 11,864 frozen matches join football-data by teams and kickoff, and every
  entry price matches exactly. Hold = odds − 1 on a win, else −1.
- Mean won × odds 0.740 against mean 1/odds 0.177 (4.0+). Average odds 5.38 on winners vs
  6.74 on losers.
- **Bug found and fixed.** The result join used the teams alone. In SC0, and in B1's and
  G1's play-offs, a pair meets more than once at the same ground in a season, so a later
  meeting took the first meeting's result. That affected 90 positions (SC0 49, G1 21, B1 20).
  `comebacks2.result_row` now matches the kickoff when the teams alone are ambiguous; both
  `cashout_test` and `comebacks2` use it. B and C are in leagues without repeat pairings, so
  their published numbers don't move. Design H, still unread, has 31 matches in those leagues
  and is now joined correctly before it is judged.
- The 1,715 unmatched matches (event not found in either snapshot) are mostly P1, B1, G1, T1
  and N1 (team-name gaps). Their hold, from football-data alone, is close to the analysed
  ones' (4.0+: −30.0% vs −25.3%; 3.0–4.0: −21.1% vs −10.4%). The join does not drop winners.

**Results (rerun 40709968765).**
- **Sample:** 10,149 of 11,864 matches analysed: 1,715 unmatched, 0 not priced (the guard
  blocked nothing), 0 without a result. 5,401 positions at 4.0+ and 4,748 at 3.0–4.0.
- **Holding (4.0+):** won 14.0% at an average price of 6.45. Mean −0.253 per $1 (−0.303 to
  −0.200). Growth at 2% stakes −0.00580 a bet. Worst drawdown 100% at every stake.
- **Growth difference against holding at 2% stakes, 4.0+ (decisions):**

  | Rule | No fee | 5% fee | 10% fee |
  | --- | --- | --- | --- |
  | Cash out at 40%+ (809) | +0.00062 (+0.00011 to +0.00115) | +0.00020 (−0.00031 to +0.00074) | −0.00021 (−0.00072 to +0.00031) |
  | Cash out at 50%+ (570) | +0.00052 (+0.00010 to +0.00094) | **+0.00020 (−0.00022 to +0.00062)** | −0.00012 (−0.00054 to +0.00029) |
  | Cash out at 60%+ (288) | +0.00042 (+0.00013 to +0.00073) | +0.00023 (−0.00006 to +0.00054) | +0.00004 (−0.00024 to +0.00035) |
  | Kelly partial, half-time | +0.00086 (+0.00020 to +0.00151) | +0.00048 (−0.00017 to +0.00113) | +0.00010 (−0.00056 to +0.00075) |

- **The in-play price against results (4.0+, underdog won vs DraftKings' fair chance):**
  - at half-time: under 40% 10.3% vs 10.2%; 40–55% 44.3% vs 47.5%; 55%+ 64.6% vs 72.0% (gap
    −0.075, −0.141 to −0.005);
  - at the 70th minute: 8.0% vs 8.0%; 47.6% vs 48.6%; 67.6% vs 69.6%.
- **3.0–4.0 (descriptive):** holding −0.104 per $1. The primary rule's growth difference was
  −0.00029 (−0.00075 to +0.00016) on 1,272 decisions. At a 10% fee cashing out loses (range
  below 0). The in-play price is on the mark there at every band.
- **By season (4.0+, decisions):** 2024/25 190, 2025/26 307, 2026/27 to date 73. By league the
  difference ranges from SC0 +0.0022 to D2 −0.0014 (descriptive).

**Descriptive extras (app file, run 40711752539; already read, not judged).**
- **With B and C's matches put back, half-time only** (they have no 70th-minute snapshot;
  279 of the 290 found in their snapshots): 5,680 positions at 4.0+, hold −15.2% (−20.4% to
  −9.6%). Cash out at 50%, 5% fee: 386 decisions, growth difference +0.00025 (−0.00005 to
  +0.00057). The in-play price at half-time, 55%+: 66.7% won vs 71.6% implied.
- **The frozen sample at half-time only** (to compare): 272 decisions, +0.00029 (+0.00002 to
  +0.00056). This is a cell nobody pre-registered, so its range just above 0 is not a pass.
- **2025/26 alone** (no B or C match left out; design H's 18 are): 2,343 positions, hold −18.6%
  (−26.3% to −10.5%); the judged rule +0.00045 (−0.00020 to +0.00118) on 307 decisions.

**Plain English for the owner.**
- First, why holding looks so bad. To avoid buying any match twice, the sample left out the
  matches earlier tests had bought. Those were mostly heavy underdogs leading at half-time,
  which win about half the time. So "holding" looks worse here than backing long shots really
  is. The comparison between cashing out and holding is still fair.
- The in-play price slightly overrates a heavy underdog that is leading, so a free cash-out
  helps a little. Once a realistic 5% cash-out fee is paid, the gain can't be told apart from
  zero. Nothing goes live.

**App file.** `lab/cashout_research.json` (`lab/cashout_research.py`, `odds-check.yml`
`task=cashout-research`), in the shape the app's research studies read (`kind: "cashout"`).
It is rebuilt from the same frozen code and cached snapshots, and fails unless run 40709968765
reproduces. Beside the judged band it carries descriptive designs: the half-time cash-out with
B and C's matches put back (already read, not judged; they have half-time snapshots only),
the frozen sample at half-time only, and 2025/26 alone.

## DraftKings vs Pinnacle's fair price: drafted and withdrawn, untestable (lead, 5 Nov; no outcome read)

**Status: withdrawn (owner and lead, 5 Nov), as recommended below.** The rule would bet about 15
matches a year at DraftKings, so it can never reach the 300 bets needed. It was never run on
outcomes. The line-shopping version below replaces it.

**The idea.** Forget the model. Bet DraftKings when its price is better than Pinnacle's
margin-free price for the same outcome at the same moment, by at least T. Gap = DraftKings'
decimal × Pinnacle's Shin-fair chance − 1. This was idea 3 after bake-off 1; it couldn't be
tested before the ten-book history (28 Oct) and the every-book live log (from 28 Oct).

**What the counts say (prices only; no result, close or CLV was read).**
- History, the 48-hour look before kickoff, eight leagues, 16,133 matches with both books
  priced (`odds-check.yml` `task=dk-gap-counts`, run 42006552522, 0 credits). DraftKings'
  best side sits a median 3.6% *below* Pinnacle's fair price: that is its margin. Matches it
  would bet:

  | Season | T = 0% | T = 1% | T = 2% | T = 3% |
  | --- | --- | --- | --- | --- |
  | 2020/21 | 58 | 21 | 10 | 4 |
  | 2021/22 | 264 | 130 | 63 | 46 |
  | 2022/23 | 70 | 30 | 19 | 9 |
  | 2023/24 | 17 | 2 | 0 | 0 |
  | 2024/25 | 13 | 3 | 1 | 0 |

- Live, every logged moment from 28 Oct to 5 Nov (138 matches, 5,115 paired snapshots, quotes
  0.6 minutes old at the median): DraftKings beat Pinnacle's fair price on 4 matches, never by
  1% or more.
- Freshness can't separate anything here: The Odds API's `last_update` is at most 12 minutes
  old in every snapshot (history and live), so a "both quotes fresh" rule removes nothing.

**Draft rule, as the lead asked for it (1–6).**
1. *Locked test season:* 2023/24–2024/25 of the bought history, read once. They are the newest
   seasons, and the strategy search keeps 2024/25 locked. (The DraftKings backtest has read
   these seasons, but only for the model's picks, not this rule.)
2. *T:* chosen on 2020/21–2022/23 only, from 0%, 1%, 2%, 3%, by the lower end of the CLV range.
3. *Freshness:* both quotes updated within 15 minutes before the snapshot. It costs nothing,
   since every quote passes.
4. *Judged measure:* CLV per bet against Pinnacle's Shin-fair close in the same close
   snapshot, with a 95% range above 0 (matches resampled, 2,000 draws), on at least 300 bets.
   ROI is reported, not judged.
5. *Bets a year at DraftKings, live leagues:* about 15 at T = 0% and 2–3 at T = 1% in the last
   two seasons; 0–4 in a week live.
6. *If it passed:* a paper track beside Blend Lean on the every-book log, $10, backcast from
   14 Oct and judged from the day it is defined.

**Recommendation (accepted 5 Nov): don't approve this rule; it can't be tested.** The locked seasons hold 30
bets at T = 0% and 5 at T = 1%, against the 300 needed, and a live track would wait decades.
DraftKings' gaps were common only in 2021/22, which looks like a pricing regime it has since
left.

**What the data points to instead (for a separate draft, if the owner wants it).** The same
rule at the **best US price** among the eight US books we log (FanDuel, BetMGM, Caesars,
BetRivers, Fanatics, ESPN Bet, Bovada, BetOnline). In the live week, 50 of 138 matches (36%) had
some US book at least 1% above Pinnacle's fair price at some moment, and 29 (21%) at least 2%,
mostly BetRivers and BetOnline. That is about 1,400 and 800 a year in the live leagues. It
needs:
- accounts at several books (the owner's call);
- a forward test on the live log, since the history holds no live timing;
- first-moment entry, not the best moment, so that the counts above (the best moment of
  each match) don't flatter it.

## Line shop vs Pinnacle: pre-registration, approved (owner via the lead, 5 Nov 2026; no outcome, close or CLV read)

**Status: approved by the owner via the lead on 5 Nov 2026, as drafted below. The rules are
frozen:** T = 2% judged, T = 1% a descriptive shadow, the four books, first-moment entry, one
bet per match, CLV against Pinnacle's fair close, judged once at 300 bets. Changing any of
them needs a new pre-registration. The commit that merges this section is the
pre-registration. Moneyline builds the paper track after the Understat fix.

**The idea.** Look at the four books the owner can bet at: DraftKings, FanDuel, BetMGM and
BetRivers. Bet the best of them when its price beats Pinnacle's margin-free (Shin) price for the
same outcome by at least T. Pinnacle is the reference only and is never bet. No model.

**The rule (fixed now).**
- *When:* at each moment the every-book log records, before kickoff only.
- *Gap:* for each outcome (home, draw, away), the best price among the four × Pinnacle's
  Shin-fair chance at that same logged moment − 1.
- *Fresh quotes:* both the book's and Pinnacle's quote were updated within 15 minutes before
  the logged moment. Today this filters nothing: paired quotes are 0.6 minutes old at the
  median and 3 at the 99th percentile.
- *Entry:* the first logged moment any outcome's gap reaches T, at that logged price. It is
  never the best moment.
- *One bet per match, first come.* If two outcomes qualify at the same moment, bet the larger
  gap. If two books tie on price, take the first in the order DraftKings, FanDuel, BetMGM,
  BetRivers. Neither happened in the live week.
- *Stake:* $10 at the book named.
- *T = 2%,* fixed now. There is no history at these four books' live timing to tune it on.
  2% sits above the noise in Shin's margin removal and leaves enough bets. **T = 1% is a
  descriptive shadow** (no bets of its own, never judged), as with the corners' 60% filter.

**When it starts.** `defined_at` = the day Moneyline merges the track. It is backcast from 28
Oct, when the every-book log began. The backcast is descriptive and never judged. This is a
documented exception to the 14 Oct convention: there is no every-book data before 28 Oct.

**How it is judged.**
- *Measure:* CLV per bet = entry price × Pinnacle's Shin-fair close for the same outcome − 1.
  The close is the every-book log's last Pinnacle quote before kickoff; a trade without one
  has no CLV and is counted as missing.
- *Pass:* the 95% range of mean CLV is above 0 (matches resampled, 2,000 draws, seed 0), on at
  least 300 bets opened from `defined_at`, read once at 300.
- ROI is reported, not judged.

**Counts from the live week** (28 Oct–5 Nov, 138 matches in the nine live competitions; prices
only):

| T | Matches that qualify | BetRivers | BetMGM | FanDuel | DraftKings | A day |
| --- | --- | --- | --- | --- | --- | --- |
| 1% (shadow) | 32 (23%) | 18 | 12 | 2 | 0 | 3.9 |
| 2% (judged) | 19 (14%) | 14 | 3 | 2 | 0 | 2.3 |

- At 2% the median gap at entry is 2.5%, about 24 hours before kickoff; 12 of 19 bets are away
  sides and 6 are Champions League matches.
- **300 bets at 2%** take about 130 days at the live week's rate: around mid-March 2027 if it
  starts mid-November. International breaks will stretch that. At 1% it would take about 77
  days.
- One week is a small sample, so these rates are rough.

**Practical notes.**
- *Sampling:* the log records a match every 15 minutes near kickoff, but every 3 hours a day
  out (a median of 170 minutes between logged moments in the live week). The owner may see a
  gap after it has gone. The paper track records the logged price, and the app should show the
  price's age.
- *Limits:* books cut the stakes of accounts that keep beating the sharp price. BetRivers
  (14 of the 19 bets) would likely limit first. A pass on paper doesn't mean the stakes can be
  placed at scale.
- *If approved:* Moneyline builds it after the Understat fix, as the paper track "Line shop vs
  Pinnacle" in the Moneyline portfolio, with the 1% shadow beside it.

**Implementation notes** (Moneyline, 5 Nov 2026, PR #183; written before any outcome, close or
CLV was read). They settle what the rule above left open:
- *`defined_at`* is the first default-branch paper run after the merge (it writes data-log
  `paper_trades/lineshop_defined.json`), so the merge time to within one publish.
- *Stale books* are dropped before the best price is chosen: the best price is the best among
  the shop books whose quote is under 15 minutes old at that moment (a stale book never blocks
  a fresh one).
- *Equal gaps* across outcomes go home, then draw, then away.
- *A logged moment's quotes:* each book's latest row logged at or before the moment (the log
  keeps only changed quotes); nothing logged later is read.
- *The read:* only bets whose close is final count (settled, or kickoff over an hour ago); the
  verdict is computed once, when the first 300 bets opened from `defined_at` (not backcast,
  voids left out) all have one, and stored with their ids in data-log
  `paper_trades/lineshop_verdict.json`. It is never recomputed.
- *The 1% line* has entries of its own (`variant_of: "lineshop"`, `descriptive: true`); it is
  never judged.

## Residual map: where the model and the market disagree, and who was right (owner via the lead, 5 Nov; exploratory, 0 credits; method written before any run)

**Why.** The owner wants to know whether the match model is missing factors, and to see the
patterns as shapes (a 3D surface the lead builds in the app from this file). This is a
**map, not a test**:
- no verdict, no bets, no pass rule;
- nothing goes live from it;
- any pattern it suggests needs its own pre-registration on data it never read.

**Already tested, so not new here** (each is a slice below, but descriptive only):
- xG form, xG minus goals form, rest days, and the model vs the early price (`docs/edge.md`
  round 2, "Free signals": none earns blend weight);
- league, price band, side, favourite, day, kickoff slot, strength gap and Lean's driver as bet
  filters (the strategy search, 11,857 arms: no strategy found);
- the model against Pinnacle's early price in eight leagues (bake-offs 1–3: nothing passes).
What is new is the joint view: where on the price scale, and under which condition, the
model's disagreement with the market carries information.

**Data.**
- The eight domestic leagues (E0, SP1, D1, I1, F1, E1, E2, E3), football-data and Understat.
- Seasons: those `lean_backtest` scores (Pinnacle's early and close both on ≥ 90% of
  matches), **2019/20–2023/24**. 2024/25 stays locked: it is the strategy search's holdout and
  the last season Pinnacle prices in full (2025/26 only about half), so it is the clean season
  for testing anything this map suggests. `lab.harness.Holdout` from 2024-07-01 checks every
  frame. 2025/26 and 2026/27 are never loaded.
- Every outcome (home, draw, away) of every match with Pinnacle's full early and close 1X2
  and a walk-forward model chance: about 16,300 matches and 49,000 rows.
- Per row: the model's walk-forward chance (Dixon-Coles, weekly refits, xG weight 0.7, goals
  only in E1–E3, as `lean_backtest`), the blend `p_bet` (`lean_backtest.walk_forward`, 28-day
  refits, where a fit exists), Pinnacle's Shin-fair early and close chances, and the result.

**The core surface** (the lead's 3D view):
- x = the market's fair chance at Pinnacle's close; edges 0, 0.10, 0.20, …, 0.70, 1.
- y = model minus market (the model's chance minus Pinnacle's fair close); edges −∞, −0.10,
  −0.05, −0.02, +0.02, +0.05, +0.10, +∞.
- z = won minus the market's chance, averaged in the cell. Positive z = the outcome happened
  more often than the close said.
- Read together: in a cell with y > 0 (the model liked the outcome more than the market), z > 0
  means the model was right, z ≈ 0 the market was.
- Each cell: n rows, matches, mean x, mean y, win rate, z with a 95% range (2,000 draws
  resampling matches within the cell, seed 0), and won minus the model's chance. Cells under
  200 rows are kept and marked `thin`.
- A second surface uses Pinnacle's **early** price for x, y and z (the price a bet is taken at).

**Slices.** Each is a 2D grid: the factor's levels × five bands of model minus market (the
close; < −0.05, −0.05 to −0.02, −0.02 to +0.02, +0.02 to +0.05, > +0.05), plus each level's
total. z is won minus the close in every cell. Every factor is known before kickoff, except
the price move (marked).
1. **Side:** home, draw, away.
2. **League.**
3. **Month of the season** (Aug … May; June and July folded into one level).
4. **Rest days difference** (home and away rows): the team's days since its last league match
   minus the opponent's, each capped at 14 (`lab.features`): ≤ −3, −2 to −1, 0, +1 to +2, ≥ +3.
   League matches only.
5. **After a European match** (home and away rows): the team, the opponent, both or neither
   played a UEFA match (Champions League, Europa League, Conference League, qualifiers
   included; ESPN, `cup_model.european_events`) one to four days before. Domestic cups are not
   counted: there is no clean free history of them here.
6. **xG luck** (home and away rows, the five Understat leagues): over the last 6 league
   matches, (xG for − xG against) − (goals for − goals against) per game, the team's minus
   the opponent's: ≤ −0.6, −0.6 to −0.2, −0.2 to +0.2, +0.2 to +0.6, ≥ +0.6. Positive = the
   team's results have been worse than its chances (luck that may revert in its favour).
   Needs 3 earlier matches each.
7. **New to the division, first 10 league matches** (home and away rows): the team was promoted,
   or relegated from the division above (England only; elsewhere every newcomer is promoted),
   the opponent is new, both, or neither.
8. **Price move, early to close** (descriptive only: it is not known when a bet is taken): the
   outcome's fair close minus its fair early chance: ≤ −0.04, −0.04 to −0.01, −0.01 to +0.01,
   +0.01 to +0.04, ≥ +0.04.
9. **Lean's driver** (rows with a blend fit): not a Lean pick; a Lean pick, market-driven; a
   Lean pick, model-driven (`lean_backtest.bets` at Pinnacle's early price).

**Many cells, so some will look striking by chance.** The file counts the cells with ≥ 200
rows and how many have a z range that excludes 0; with no real pattern about 5% would. The
strategy search found 2% of its large rules beating the close under no skill, and its best
rule was luck (p = 0.94). A cell standing out here is a lead to pre-register, not a finding.

**Output.** `lab/residual_map.json`: `{kind: "residual_map", exploratory: true, seasons,
leagues, rows, matches, edges, core: {close, early}, slices: {name: {label, levels, bands,
cells, totals, rows, note}}, factors, multiplicity, note, warning, runs}`. Code
`lab/residual_map.py`; `odds-check.yml` `task=residual-map` (no key, 0 credits). The file is
printed in the log (`RESIDUAL_MAP_B64` chunks with its SHA-256) and committed from there.

### Residual map: first file (2026-11-05; `odds-check.yml` `task=residual-map` run 42012978090, 0 credits, no key; the earlier run 42010585832 gave the same rows, before the home-by-league slice and the file check)

**Partial: four leagues of eight, and E0 with xG only in its last two seasons.**
- **Loaded:** E0, E1, E2 and E3: 9,454 matches and 28,362 outcome rows, 2019/20–2023/24.
- **Not loaded: SP1, D1, I1 and F1.** No Understat file for 2017/18–2023/24 is reachable from
  this branch:
  - the `understat-SP1-`, `-D1-`, `-I1-` and `-F1-` caches are "not found";
  - the newest `raw-data-` cache (42012653706) doesn't hold them;
  - Understat itself still answers with its maintenance page (since 2 Nov).
  The map uses the live model with xG, so these four were not run on goals only.
- **E0's xG:** the run's file check (`xg_files` in the file) found E0's Understat files for
  2022/23 and 2023/24 only. With the per-season loading from #178, E0's earlier seasons ran on
  goals. E0 is the model with xG only for 2022/23–2023/24.
- The file is rerun with all eight, and E0's full xG, when the Understat files can be had. The
  2024/25 lock stays.
- **Europe slice:** 16 of 419 UEFA clubs map to these four leagues, so it is thin: 235 rows
  "after Europe".
- **xG luck slice:** Premier League, 2022/23–2023/24 only.

**What is in it.** `lab/residual_map.json` (SHA-256 b026a809…, 85 KB):
- both core surfaces and ten slices (the nine planned, plus "home sides by league", a check the
  lead asked for);
- `factors`, `multiplicity`, `xg_files`, the note and the warning.

**Multiplicity.** 397 cells, 225 with ≥ 200 rows. 14 have a z range that excludes 0, against
about 11 expected by chance. The cells overlap, so this is a scale, not a test.

**What stands out (descriptive; each is a lead to pre-register, not a finding):**
- **Home sides the model rates more than 5 points below the close win a little more often than
  the close says:** 2,463 rows, z = +0.022 (+0.004 to +0.040).
  - It isn't one league: E0 +0.021, E1 +0.010, E2 +0.032, E3 +0.025, each on 495–682 rows,
    and no league's range alone excludes 0.
  - So where the model disagrees most, the market is, if anything, not strong enough in the
    same direction. That doesn't help the model; it is consistent with the model's known
    overconfidence (`docs/lab.md` "Price-band edge rule").
- **Draws the model likes by 2–5 points** win less often than the close says: z = −0.033
  (−0.057 to −0.009).
- **Outcomes whose price shortened by 4+ points from early to close** won more than even the
  close said: z = +0.030. Descriptive only: the move isn't known when a bet is taken.
- **Promoted sides in their first 10 matches:** −0.034 (254 rows). **Against a newcomer:**
  +0.038 (480 rows). Both ranges include 0 in the totals.

### Residual map: all eight leagues (2026-11-07; `odds-check.yml` `task=residual-map` run 42424591226, 0 credits, no key)

This rerun replaces the four-league file. The missing Understat seasons came back on 7 Nov:
Moneyline restored 32 of 33 league-seasons from archived copies (Wayback Machine, into
`xg-good-`, run 42422761677; `data/understat_good/sources.jsonl`).
- **xG files:** the run's file check (`xg_files`) shows every needed Understat file for
  2017/18–2023/24 present, except I1 2022/23, which runs on goals only (said in the file's
  note).
- **Size:** 16,276 matches, 48,828 outcome rows, eight leagues, 2019/20–2023/24. 2024/25 is
  still locked.
- **Europe slice:** 64 UEFA clubs map, giving 1,140 rows "after Europe".
- **File:** `lab/residual_map.json` (SHA-256 345f6609…, 87 KB), same shape as before.

**Multiplicity: nothing clears the noise.** 397 cells, 331 with ≥ 200 rows. Only 7 have a z
range that excludes 0, *fewer* than the ~17 expected by chance. The seven are scattered,
with no common thread:
- the close's 50–60% outcomes the model rated 10+ points lower: z +0.047 (573 rows);
- the early price's 30–40% outcomes the model rated 2–5 points higher: −0.036 (1,442);
- Ligue 1 outcomes the model liked by 2–5 points: −0.029 (902);
- equal rest, model 5+ points below: +0.019 (4,129);
- no European match, model 5+ points below: +0.013 (6,456);
- home sides by league: Serie A, model 5+ points above, −0.057 (298); Ligue 1, model 2–5
  points above, −0.076 (258).

**The four-league home-side finding did not hold.** Home sides the model rates 5+ points below
the close now win +0.9 points more than priced (−0.6 to +2.5) on 3,997 rows, against +2.2
(+0.4 to +4.0) on the four English leagues alone. It came mostly from League One and League
Two (+3.2 and +2.5, neither's range clear of 0). Across the five xG leagues the cell sits near
0 (E0 +1.2, SP1 −2.0, D1 +0.3, I1 −1.1, F1 −0.3; every range includes 0). With xG for every
season, E0's own value fell from +2.1 to +1.2.

**Reading.** On free, pre-kickoff information the close is right where the model disagrees
with it. No cell gives a pattern to pre-register.

## Settings audit: which settings were tuned, on what, and which backtests are out of sample (owner via the lead, 8 Nov; read-only, 0 credits, no outcome read)

Every fixed number in the live code was traced through the git history and the docs to say who
chose it, when, and on what data. A setting chosen after reading outcomes makes the seasons it
was read on in-sample for that setting: a backtest over those seasons flatters it.

### The settings

| Setting | Value | Where | Chosen | On what | Outcomes read when chosen? |
| --- | --- | --- | --- | --- | --- |
| Dixon-Coles time decay `xi` | 0.0019 a day (half-life about a year) | `models/dixon_coles.py` | 5 Oct, scaffold | Default; the README's "tune xi by out-of-sample log loss" was never done | No |
| xG weight | 0.7 (0 for goals-only leagues) | `publish.XG_WEIGHT` | 5 Oct, scaffold | Default; a sweep 0/0.5/0.7/1 was suggested in the code, no result is recorded | Unknown (no record) |
| Walk-forward window, min team matches, refit | 730 days, 6, weekly | `backtest.py` | 5 Oct | Default | No |
| Blend burn-in | 2 seasons | `fit-match-blends`, `backtest-lean` | 10 Oct | Default | No |
| Cup model ridge, decay, window | 0.1, 0.0019, 730 days | `cup_model.py` | 13 Oct | "A small ridge"; decay as the domestic model | No (UCL log loss read after) |
| Blend form, refit, minimum rows | logit on log price and log model, 28 days, 300 | `match_calibration.py` | 6 Oct | Ported from the player calibration | No |
| σ | sd of (blend − price) on the fit rows | `match_calibration.sigma` | 10 Oct | Definition | No |
| Lean z, Strong z | 1σ, 2σ | `trades.LEAN_Z`, `STRONG_Z` | 10 Oct | Owner, from the baseball app | No soccer outcomes |
| **Lean odds range** | 1.50 < odds ≤ 3.00 | `trades.LEAN_ODDS_RANGE` | 24 Oct | Owner, after reading live paper (22 trades) **and** `lean_backtest.json`'s odds bands | **Yes: 2019/20–2024/25, eight leagues** |
| Model 12% edge | 12%, raw model | `trades.PAPER_EDGE`, `PAPER_RULE` | 5 Oct (12%), 10 Oct (fixed_raw) | Original scope; re-adopted by the owner knowing the backtest lost | No (basis not recorded) |
| Early price lead | 4 days before kickoff | `lean_backtest.EARLY_LEAD` | 10 Oct | football-data's early price is 2–3 days out | No |
| Corner model (f) | shrunk team ratios, NB2 | `corners_live.TeamCornersF` | Pre-registered 10 Oct | Bake-off 2, nothing tuned; selected on 2017/18–2023/24 (six leagues) | Yes, by design: dev seasons; 2026/27 locked |
| Corner window, minimum | 730 days, 300 matches | `corners_live` | 10 Oct | 730 = bake-off 2's window; 300 has no recorded reason (the bake-off required 1,000) | No |
| Corner edge | 12% | `trades.CORNERS_EDGE` | 10 Oct | Copied from the match rule | No |
| **Corners "below 60%" cut** | 0.60 | `trades.CORNER_VARIANTS` | 23 Oct (pre-registered) | Owner, after the first 55 settled live Pinnacle corner trades | **Yes: live trades before 23 Oct 08:39**; judged only after |
| Goalscorer factors (B) | `GOAL_FACTORS` | `models/player_goals.py` | 6 Oct | Spec fixed before data was scored; stayed primary when C–H failed on E0 2023/24–2024/25 | Dev seasons; E0 2025/26 seen weekly |
| Goalscorer threshold T | 20% of {5, 8, 12, 16, 20%} | `player_goal_priced.T_JUDGED` | 1 Nov | Volume rule (≥ 0.3 bets a match) on 2025/26 | No (counts only) |
| Kelly fraction, cap | ¼, 5% | `sizing.py` | 24 Oct | Defaults; display only | No |

### Which backtests are out of sample

- **Blend Lean at Pinnacle's early price** (`lean_backtest.json`, 2019/20–2024/25): **partly**.
  The model, blend, σ and z cuts were set before these seasons were read and are refitted walk
  forward. The **odds range** was chosen on this file's odds bands, so the live rule's backtest
  ("−1.8%, 1,345 bets, −200 to +200") is in-sample for the range. The all-odds replay is clean.
- **Model 12%** (`edge12_backtest.json`, same seasons): **fully** out of sample. 12% predates any
  backtest, and the later sweeps changed nothing.
- **Both rules at DraftKings' prices** (2020/21–2024/25): Model 12% fully; Lean's live rule
  partly (the same odds range, read on the same seasons through the Pinnacle file).
- **Draw no bet, strategy search, price bands, comeback, cash-out, line shop**: their rules were
  pre-registered, and the strategy search kept 2024/25 locked. Out of sample as stated in each
  section.
- **Corners**: the research view's numbers are development seasons (model (f) was chosen on
  2017/18–2023/24); the clean test is the locked 2026/27 read on 3 Feb 2027. The 60% cut is
  judged only on trades from 23 Oct 08:39, so its verdict will be clean.
- **Goalscorer**: the 2025/26 development is in-sample for T (by volume, not results); the
  judged §16 window is clean.

### How much the tuned settings could matter (from sweeps already logged)

- **Lean odds range**: pooled CLV by band, 2019/20–2024/25: ≤1.50 −1.9% (232 bets), 1.50–2.00
  −2.7% (632), 2.00–3.00 −3.1% (712), 3.00–5.00 −3.8% (790), >5.00 −3.0% (261). The range keeps
  the middle bands (about −2.9% pooled, against −3.1% at every price) and drops the best band
  (≤1.50); every band is below 0, so the range can't turn the rule positive. The flattering is
  about 0.2 points of CLV.
- **Edge threshold**: at DraftKings, E0 2025/26, every threshold from 2% to 20% loses (ROI −8%
  to −21%); E0 line shopping 2017/18–2025/26 shows flat CLV across 2–20%; the price-band sweep
  (2–30% per band) has every band's best CLV below 0. The 12% choice is not what makes Model 12%
  lose.
- **Strategy search**: 11,857 rules over thresholds, z cuts and filters, best CLV +1.3% with a
  luck-check p of 0.94. Tuning these settings on 2019/20–2023/24 finds nothing either.
- **Never varied** (no record): `xi`, the xG weight, burn-in, the 28-day refit and 300-row
  minimum, the 730-day windows, min team matches, the cup ridge, corners' 300-match minimum,
  Kelly's ¼ and 5%. Being untuned, they can't be over-fitted, but nobody knows whether better
  values exist.

### For the owner

Most of the model's settings were never tuned on results: they are defaults, so the backtests
don't flatter them. Two settings were chosen after looking at results: Blend Lean's 1.50–3.00
odds range (on the 2019/20–2024/25 backtest) and the corners' under-60% cut (on October's live
trades). Lean's live-rule backtest is therefore slightly flattering, by about 0.2 points of CLV,
and it still loses; the 60% cut is judged only on trades after it was set. No setting we
have swept turns a strategy positive, so the losses are not a tuning problem.

## ROC AUC: how well each model ranks outcomes (owner via the lead, 8 Nov; exploratory, 0 credits; method written before any run)

**Why.** The owner asked: "can we run ROC AUC on our models?" AUC is the chance that a random
outcome that happened had been given a higher chance than a random one that didn't: 0.5 is a
coin, 1 is perfect. It measures **ranking only**, not calibration, so it sits beside the
calibration numbers already reported. Exploratory: no verdict, no bets, nothing goes live.

**Common rules.**
- Every series in a comparison is scored on the same rows, one row per outcome (the
  `calibration.outcome_rows` shape).
- 95% ranges come from one match-level bootstrap (2,000 draws, seed 0), shared by every series,
  so a difference between two series has a paired range.
- 2024/25 onward stays locked (`Holdout`). No row from §16's judged goalscorer window and none
  from bake-off 2's locked corner test is read.

**1. Match 1X2, eight leagues, 2019/20–2023/24** (`residual_map.load_league`'s walk-forward rows):
- series: the raw model, the blend (`p_bet`; rows before a league's first blend fit are left
  out so every series has the same rows), Pinnacle's Shin-fair early price and its fair close;
- AUC pooled over outcome rows, per outcome (home, draw, away) and per league;
- paired differences: model − Pinnacle early, blend − Pinnacle early, close − early;
- on the matches the bought ten-book history covers (2020/21–2023/24; `dk_price_backtest.candidates`,
  DraftKings' quote at the 48 h look ≤ 6 h old), the same series plus DraftKings' Shin-fair 48 h
  price, with DraftKings − Pinnacle early and model − DraftKings.

**2. Does the model add ranking beyond the price?**
- Rows are cut into 5-point bands of Pinnacle's early fair chance (bands with ≥ 50 rows and both
  classes). Inside a band the price barely varies, so a series that still ranks outcomes there
  carries information the price lacks.
- AUC of the model, the blend, the residual (model − price), the early price itself and the close,
  inside each band, averaged by band size, with paired ranges.
- A range including 0.5 means no ranking beyond the price. This is the ranking twin of the blend
  weight c and of the residual map.

**3. Corners model (f)** (`corners_live`'s live log; no historical corner prices exist):
- each team half line's newest pre-kickoff quote, per book (Pinnacle, DraftKings), where both
  sides are priced and the corner count is known; whole lines are left out;
- model (f)'s over chance vs the book's fair over, model − price paired;
- leagues SP1, D1, E1, E2, E3 only. E0, I1 and F1 are left out because their 2026/27 corners are
  bake-off 2's locked test (read once on 3 Feb 2027).

**4. Goalscorer B** (2025/26 development only):
- the joined starters `goalscorer-test.yml` wrote in run 41346853368 (`judged_<league>.csv.gz`,
  five leagues);
- series: B, the season-goals and season-xG benchmarks, and the best bookmaker's Yes price as
  1/odds (no book offers a No price, so its margin can't be removed; AUC only needs the ranking);
- pooled and per league, B − price, B − xG and B − goals paired.

**Output.** `odds-check.yml` `task=auc` (no key) prints `AUC_JSON` and the file as `AUC_B64`
chunks with its SHA-256; the committed `lab/auc_research.json` is that text.

## ROC AUC: results (run 42457943922, 8 Nov; exploratory, 0 credits)

File `lab/auc_research.json` (SHA-256 2d7c3856…, 22,630 bytes). Ranges are 95%, resampling
matches; differences are paired.

**1. Match 1X2, eight leagues, 2019/20–2023/24** (13,667 matches, 41,001 outcome rows):

| Series | AUC | vs Pinnacle early |
| --- | --- | --- |
| Raw model | 0.662 | −0.017 (−0.020 to −0.014) |
| Blend (`p_bet`) | 0.679 | −0.001 (−0.002 to +0.000) |
| Pinnacle early (fair) | 0.680 | – |
| Pinnacle close (fair) | 0.683 | +0.0035 (+0.002 to +0.005) |

- The raw model ranks worse than the price in every outcome (home −0.024, draw −0.013, away
  −0.021) and every league (−0.010 in D1 and SP1 to −0.024 in E3), each range below 0.
- DraftKings subset (2020/21–2023/24, 36,663 rows): DraftKings' 48 h price 0.682, Pinnacle early
  0.684 (DraftKings − Pinnacle −0.0014, −0.0022 to −0.0006), the model 0.668 (model − DraftKings
  −0.015, −0.018 to −0.012).

**2. Ranking beyond the price** (inside 5-point bands of Pinnacle's early chance; 18 bands,
40,987 rows): the model 0.499 (0.492 to 0.507) and the residual (model − price) 0.494 (0.486 to
0.501) include 0.5: **the model adds no ranking beyond the price**. The blend 0.518 (0.510 to
0.525) is above 0.5 only as much as the early price itself, 0.520 (0.514 to 0.526): both rank
a little inside a 5-point band because the band still holds some spread. Pinnacle's close 0.539
(0.531 to 0.546) does: it knows what happened between the early price and kickoff. This agrees
with the blend weight c, the residual map and every bake-off.

**3. Corners model (f), live log, SP1, D1, E1, E2, E3** (half lines, settled): small samples.
Against Pinnacle (369 lines, 175 matches) model (f) 0.499 (0.438 to 0.563), Pinnacle's fair over
0.559 (0.506 to 0.614), difference −0.060 (−0.120 to +0.006). Against DraftKings (77 lines, 37
matches) 0.511 vs 0.481, difference +0.029 (−0.089 to +0.156). Model (f) ranks these lines no
better than a coin so far; too few to say more.

**4. Goalscorer B, 2025/26 development** (27,167 starters, 1,704 matches, five leagues): B 0.746
(0.737 to 0.756), the best Yes price 0.746 (0.736 to 0.756), season xG 0.709, season goals 0.663.
B − price +0.0002 (−0.004 to +0.004); B − xG +0.037 (+0.031 to +0.044); B − goals +0.083 (+0.074
to +0.093). Per league B − price runs −0.003 (F1) to +0.002 (E0), every range across 0. B ranks
scorers as well as the bookmakers and clearly better than season form; whether its chances beat
the price is the §16 priced test's question, not this one.

**For the owner.** AUC asks how well each model sorts what happened from what didn't (0.5 a coin,
1 perfect). The match model scores 0.66, a little below Pinnacle's price at 0.68; the blend
matches the price, and inside a narrow price band the model sorts no better than a coin, so it
adds nothing the price doesn't already know. The goalscorer model ties the bookmakers at 0.75
and beats season goals and xG clearly. The live corner model can't be judged yet (a few hundred
lines, ranking near 0.5).

## Research overview: every study in one file (owner, 8 Nov; for the app's Research tab)

The owner asked to see the research results mapped out, then in the app under a Research tab.
Research keeps one committed file of every study, and UI Design builds the tab from it (the
owner chose to route the tab to UI Design).

**The file.** `src/soccer_stats/lab/research_overview.json` = `{kind: "research_overview",
generated, note, areas [{id, name}], verdicts {pass, fail, inconclusive, running, exploratory,
withdrawn → label}, studies [...]}`. Each study has:
- always: `id`, `area`, `name`, `when` (ISO date), `verdict`, `question`, `sample`, `result`
  (one plain sentence) and `doc` (the write-up);
- where recorded: `measure` ("clv" or "roi") with `value`, `lo`, `hi` (per $1, a 95% range
  resampling matches) and `bets`; a backtest's `roi`, `roi_lo`, `roi_hi`; `luck: true` (the
  strategy search's best rule, beaten by chance at p 0.94);
- running tests only: `due` (words) and `due_date` (ISO).

The figures are copied from the recorded verdicts, never recomputed: CLAUDE.md "Research verdicts
to date", `docs/lab.md`, `docs/edge.md`, `docs/totals.md`, `docs/leagues.md` and
`docs/player_props.md`. Research updates the file whenever a verdict changes; the 27 studies of
8 Nov are the first version.

**A first map** (Research, 8 Nov): https://claude.ai/artifact/WkPzT1s1u5hK3qDS6LZFY8. It shows:
- a verdict tally;
- one CLV axis with Pinnacle's close as zero, and a return-per-$1 axis;
- the studies as cards by area, each card's edge coloured by its verdict;
- the tests still to be read, by due date.
The app's tab can follow it or not; the file is the contract.

**Suggested for the tab (UI Design decides):**
- `publish.py` passes the file through as `data.json` → `research_overview`, in its own try;
- a fifth tab, "Research", or Research inside Explore;
- the tally and the two axes first, then the cards by area with the competition-free layout,
  then "Still to be read";
- studies that already have a page in Portfolio (comebacks, heavy favourites, cash-out, strategy
  search, line shop) link to it.

## LASSO on the market residual (owner, 8 Nov; FROZEN 2026-11-08, before any fit)

> **Frozen 8 Nov.** The lead ruled on the factor list: keep 1–11, add 14 and 15, drop 12
> (travel distance) and 13 (referee). The list was to freeze when the owner had added his ideas,
> or once phases 2 and 3 were done, whichever came first. Phases 2 and 3 finished first, with no
> further additions, so the list freezes as ruled.
>
> The domestic-cup coverage was rerun before freezing (run 42462857463, counts only). DFB-Pokal,
> Coppa Italia and the Coupe de France are complete in every season from 2016/17 to 2023/24. The
> Coupe de la Ligue ended after 2019/20.
>
> An earlier draft of this section was committed before the hold. Its one development run
> (42457953990) was cancelled during setup: no model was fitted and no output was read. Nothing
> has been fitted since.

**Question.** Start from the market's price. Does any extra pre-match factor explain, out of
sample, where that price is wrong? Earlier work says probably not:
- the residual map (above) found no more striking cells than chance would give;
- the strategy search (11,857 arms) found no strategy;
- the free-signals round (`docs/edge.md` round 2) found no blend weight.

"LASSO keeps nothing" is a valid, useful result. This is development only. 2024/25 stays locked
(below).

**Unit.**
- One row per match, with its three outcomes (home, draw, away), in eight leagues: E0, SP1, D1,
  I1, F1, E1, E2, E3.
- Source is football-data, with Pinnacle's own early and close 1X2 (`data.pinnacle_prices`).
- A match counts if it has a full early price.
- Where the walk-forward model has no chance (a team with under 6 matches in its 730-day
  window, mostly newcomers early in a season), `model_gap` is missing (0). The match is kept, so
  that the newcomer factor keeps its first matches. (Amended 8 Nov, before any fit: the first
  draft required a model chance.)

**Decision time and the baseline.**
- A bet is decided at Pinnacle's early price, so the decision day is kickoff − 4 days
  (`lean_backtest.EARLY_LEAD`).
- Baseline: the Shin-fair early chances q_k. They enter as a fixed offset: log q_k with its
  coefficient held at 1.
- Pinnacle's Shin-fair close is shown only as a descriptive comparison (its log loss on the
  same matches), and as the reference for CLV.

**The model.**
- A multinomial logistic regression with the draw as reference:
  - score_draw = log q_draw;
  - score_home = log q_home + a_home + Σ_j β_home,j · x_j;
  - score_away = log q_away + a_away + Σ_j β_away,j · x_j.
- The two intercepts are not penalised. Every β has an L1 penalty λ · |β|.
- Each feature is standardised with the mean and standard deviation of that refit's training
  rows only. A missing value is set to 0 after standardising (the training mean).
- Fit: proximal gradient with FISTA (numpy, `lab/lasso_residual.py`), warm-started along the λ
  path, run until the step changes the objective by less than 1e-9 or 5,000 iterations.
  scikit-learn's logistic regression takes no offset, so it is not used.
- Pure L1. No elastic net is run.

**Frozen candidate factors** (numbered as in the agreed list; 12 and 13 dropped). Every factor is a match-level number seen from the home side, and
each enters both the home and the away score. A factor is "selected" in a refit when any of its
coefficients is non-zero. Results-based factors use only matches that kicked off before the
decision day. Fixture-based facts (rest days, a UEFA match before kickoff) count as known, since
fixtures are published in advance.

| # | Factor | Features |
| --- | --- | --- |
| 1 | `rest` | home rest days, away rest days, home minus away. Days since each team's previous league match, capped at 14 (`lab.features`). |
| 2 | `europe` | for each side: a UEFA match 1–4 days before kickoff (0/1), and that match played away and not at a neutral ground (0/1, the travel). From ESPN's UEFA results via `residual_map.load_europe`'s mapping; qualifiers count. |
| 3 | `xg_luck` | for each side: (xG for − xG against) − (goals for − goals against) per game over its last 6 league matches finished before the decision day, at least 3. Understat leagues only; 0 (missing) in E1–E3 and in I1 2022/23. |
| 4 | `form_vs_market` | for each side: mean of (points − the points expected from Pinnacle's Shin-fair close, else its early price where the file has no close) over its last 6 league matches finished before the decision day, at least 3. |
| 5 | `newcomer` | for each side: new to the division this season (promoted or relegated) (0/1), and new and within its first 10 league matches (0/1). |
| 6 | `season_phase` | three 0/1 features for the kickoff month: Aug–Sep, Jan–Feb, Mar–Jul. Oct–Dec is the reference. |
| 7 | `model_gap` | log p_model,k − log q_k for home, draw and away. p_model is the walk-forward Dixon-Coles chance: weekly refits, xG weight 0.7, goals only where there is no xG, as in `lean_backtest`. |
| 8 | `price_shape` | log(q_home / q_draw) and log(q_away / q_draw). This allows a favourite–longshot recalibration (the blend's b ≠ 1), so that no other factor can pass simply by standing in for it. |
| 9 | `motivation` | for each side, from the league table on the decision day (this season's league results before it): `gap_hi`, `gap_mid` and `gap_rel` = (own points − points of the club now at the target place) / (3 × games left + 3), clipped to [−2, 2]; `games_left`; and `nothing` (0/1). The target places are in the place table below. `nothing` = the club is below the mid place and can't reach its points (own points + 3 × games left < that club's points), and is more than 3 × games left points above the first relegation place. Missing before a club's 3rd league match of the season. |
| 10 | `congestion` | for each side, `cong` = that club's matches (league, UEFA, and covered domestic cups) kicking off in the 14 days before kickoff, plus its league matches in the 4 days after. Plus one match-level flag, `cups_covered` (1 where the league-season's domestic cups are complete in the data, below). |
| 11 | `last_match` | for each side, from its last league match kicked off before the decision day: `big_win` (won by 3+, 0/1), `big_loss` (lost by 3+, 0/1) and `shock` = points − expected points from that match's price (Pinnacle's Shin-fair close, else its early price, as in `form_vs_market`). |
| 14 | `red_card` | for each side, `red_last` (0/1): the club had a red card (football-data HR/AR) in that same last league match. A suspension proxy. |
| 15 | `sot_form` | for each side, the mean over its last 6 league matches before the decision day (at least 3 with any shots on target) of: shots-on-target share (HST/AST: for ÷ (for + against)) − (the price's win chance + half its draw chance). Full in all eight leagues, so it is a form signal for E1–E3, where there is no xG. |

**Place table (frozen; per league-season, 2017/18–2023/24).** `gap_hi` and `gap_mid` measure the
gap to fixed places, not to actual European entries (those change with cup winners). `gap_rel` is
measured to the first place that relegates or leads to a relegation play-off.

| League | Clubs | `gap_hi` place | `gap_mid` place | First relegation place |
| --- | --- | --- | --- | --- |
| E0, SP1, I1 | 20 | 4th | 6th | 18th |
| D1 | 18 | 4th | 6th | 16th (play-off) |
| F1 2017/18–2021/22 | 20 | 4th | 6th | 18th (play-off) |
| F1 2022/23 | 20 | 4th | 6th | 17th (four down) |
| F1 2023/24 | 18 | 4th | 6th | 16th (play-off) |
| E1 | 24 | 2nd (last automatic) | 6th (last play-off) | 22nd |
| E2 | 24 (23 in 2019/20) | 2nd | 6th | 21st |
| E3 | 24 | 3rd | 7th | 23rd |

- The table is ranked by points, then goal difference, then goals scored.
- Points deductions are not in football-data, so they are ignored.
- 2019/20 seasons are counted as played, before any curtailment.

**Domestic cups and `cups_covered`.** Cup matches come from ESPN's scoreboards, as in the
coverage run, and are mapped to football-data names with `cups.match_team`:

| League | Cups counted | `cups_covered` |
| --- | --- | --- |
| E0, E1 | FA Cup, EFL Cup | 1 |
| E2, E3 | FA Cup, EFL Cup (ESPN has no EFL Trophy) | 0 |
| SP1 | Copa del Rey (partial) | 0 |
| D1 | DFB-Pokal | 1 |
| I1 | Coppa Italia | 1 |
| F1 | Coupe de France, and the Coupe de la Ligue until 2019/20 | 1 |

- If a cup-season's fetch does not complete in the run, its league-season's `cups_covered` is set
  to 0, and the log says so.
- Cup and UEFA fixtures in the 14 days before kickoff count as known, as rest days do. A cup
  replay arranged after the decision day is a small leak, so it is named here.
- Football-data's shots and cards are read from its own files for these factors only. The shared
  `data.COLUMNS` is not changed.

There are 13 factors and 46 features in all.

**Dropped, with the reason:**
- *Travel distance (12):* there are no stadium coordinates. "UEFA match played away" (factor 2) stands in for it.
- *Referee (13):* it is in English leagues only, and would need learned ratings. It could be an English-only study later.
- *Manager change:* the repo has no free history of it.
- *Derby / same city:* there is no club-location data here. Building it by hand is not cheap,
  and a hand list would risk mistakes.
- *Line movement from the early price to 48 h:* at the early-price decision time, the 48 h
  price is still in the future, so using it would be look-ahead. football-data holds no earlier
  price. The residual map already describes the early-to-close move.
- *FPL/ESPN team-news counts:* there is no history before October 2026.

**Splits.**
- Rows run from 2017/18. The Dixon-Coles walk-forward starts on 2017-07-01, using 2015/16–2016/17
  as its own burn-in.
- Scored rows: 2019/20–2023/24. 2017/18 and 2018/19 are burn-in: they are used for training only.
- Walk-forward:
  - Decision-day blocks are 28 days long, starting on 2019-07-01.
  - Each block is predicted by a fit on every match that kicked off before the block's first
    decision day (so every training result was known when the block's first bet was decided).
  - Leagues are pooled into one model.
- λ is chosen inside each training window only:
  - the window's last 365 days (by kickoff) are the validation part;
  - the path is fitted on the rows before them, on 20 values log-spaced from λ_max (the smallest
    λ that keeps nothing) down to λ_max / 1,000;
  - the λ with the lowest validation log loss is kept, with no one-standard-error rule;
  - the model is then refitted on the whole window at that λ.
  - The scored block never chooses anything.
- **2024/25 stays locked.** `lab.harness.Holdout` from 2024-07-01 checks every frame. 2025/26
  and later are never loaded. Opening 2024/25 needs the owner's approval through the lead.

**Development read** (2019/20–2023/24, out of sample):
- For each factor:
  - the share of refits in which it is selected;
  - its standardised coefficients and the chosen λ in every refit (the paths).
- Log loss:
  - the mean per-match difference, log loss of the price alone minus log loss of the L1 model
    (positive means the model is better);
  - a 95% range from 2,000 bootstrap draws that resample matches, seed 0;
  - pooled and per league.
- The close's log loss on the same matches, for scale (descriptive).
- A simple rule:
  - in each match, bet the outcome with the largest p_L1 × early odds − 1, provided that is more
    than **T = 0.03** (fixed now);
  - $1 a bet;
  - CLV = early odds × Pinnacle's Shin-fair close − 1, with a match-resampled 95% range;
  - ROI is shown last.

**The gate to the holdout.** Both of these must hold on development:
1. the pooled log-loss improvement's 95% range lies above 0;
2. at least one factor is selected in more than half of the refits.

If both hold, the lead asks the owner to open 2024/25 for **one** judged read, using the same
code, the same frozen factor list and walk-forward. The pass rule is fixed now:
- the 2024/25 log-loss improvement's 95% range is above 0;
- the rule's CLV range at T = 0.03 is above 0, on at least 300 bets.

Otherwise the study closes as **"no edge in these factors"** and the holdout is not spent.

**Code.** `src/soccer_stats/lab/lasso_residual.py`, tests in `tests/test_lab_lasso_residual.py`.
The tests cover:
- a planted factor is kept, and pure noise is dropped;
- no look-ahead in any factor, including the league table, last-match and shots-on-target
  factors (a test changes later results and checks nothing earlier moves);
- the place table.

`odds-check.yml` `task=lasso-residual` (no key, 0 credits), log line `LASSO_RESIDUAL_JSON`.


### Result: no edge in these factors; the study closes (run 42470336372, read once)

`odds-check.yml` `task=lasso-residual` ran at commit 3c4efc6b, the frozen code, in 87 minutes.
- Every domestic cup-season fetched completely (no `LASSO_CUP` failures), so `cups_covered`
  follows the frozen table.
- 16,935 matches were scored, 2019/20–2023/24, over 57 refits. 2024/25 was never loaded.

**Log loss.**
- Pinnacle's early price alone scores 1.00356. The L1 model on top of it scores 1.00366.
- The improvement is **−0.00010 (−0.00055 to +0.00037)**: no gain, and the range straddles 0.
- For scale, Pinnacle's close scores 1.00065 on the same matches.
- No season's range is above 0.
- By league, only F1's range is above 0: +0.00147 (+0.00007 to +0.00285), the one league of
  eight, which is what chance would give. D1 is −0.00113 and E3 −0.00102, both ranges including 0.

**Selection** (share of refits keeping the factor):

| Factor | Kept in |
| --- | --- |
| form_vs_market | 75% |
| last_match | 75% |
| congestion | 72% |
| newcomer | 63% |
| motivation | 61% |
| europe | 60% |
| model_gap | 60% |
| rest | 46% |
| price_shape | 32% |
| season_phase | 28% |
| red_card | 25% |
| sot_form | 14% |
| xg_luck | 12% |

λ is chosen on each window's last year. There, keeping several small coefficients looked a
little better in-window, but it did not carry out of sample. Frequent selection here is fitting
noise, not signal.

**The rule at T = 0.03** (1,116 bets): CLV **−3.6% (−4.2% to −3.1%)** against Pinnacle's close,
below 0 in every league. ROI is +2.2% (−7.1% to +12.1%); that is luck, since the price moved
against the bets.

**Gate:**
1. Log-loss range above 0: **no**.
2. A factor kept in most refits: yes (seven).

Both were required, so the study closes as **"no edge in these factors"**, and the 2024/25
holdout is not spent. This agrees with the residual map, the strategy search and the free-signals
round: none of these pre-match factors explains where Pinnacle's early price is wrong.

## Model tuning programme (owner via the lead, 8 Nov)

The owner asked "How do I make it better?". The lead gave Research lab 2 four phases, run in
order: bias vs variance, ceiling analysis, grid search, then LASSO on the market residual.

Rules for every phase:
- Development data only: 2019/20–2023/24 scored, 2017/18–2018/19 burn-in. 2024/25 is locked
  (`Holdout` from 2024-07-01); opening it needs the owner's approval through the lead.
- Time-ordered walk-forward and nested validation only; no random splits.
- Ranges are 95%, from 2,000 draws resampling matches, seed 0.
- Every configuration tried is logged with a running count, for the final read's
  multiple-testing note.
- 0 credits.

Only a phase with a development gain whose range is above 0 feeds a single pre-registered
judged read on 2024/25. That read covers everything that survived, states the count, and goes
to the owner through the lead.

Shared base: `lab/tuning_base.py`. It runs the walk-forward Dixon-Coles for any configuration
(xi, xG weight, window, minimum team matches). It reproduces `backtest.walk_forward` exactly at
today's defaults, which a test checks. Beside the out-of-sample chances it keeps each refit's
in-sample log loss and team ratings.

### Phase 1: bias vs variance (pre-registered 2026-11-08, before any run)

**Question.** Is the match model's gap to the market mostly bias (too simple, or missing
information) or variance (overfitting)?

**Rows.**
- The eight domestic leagues (E0, SP1, D1, I1, F1, E1, E2, E3), football-data plus Understat.
- Scored kickoffs from 2019-07-01 to 2024-07-01 (2019/20–2023/24).
- Comparisons use only the rows every compared series predicts. A shorter window drops more
  teams under the 6-match minimum, so each league's learning curve is scored on the matches all
  four windows predict.

**Model learning curves.**
- Windows of 365, 730 (today), 1,095 and 1,460 days. Everything else stays at today's settings:
  xi 0.0019, xG weight 0.7 (0 in E1–E3), minimum 6 team matches, weekly refits.
- Loaded data starts five seasons before 2019/20, so the 1,460-day window is full.
- Per window, league, and pooled:
  - **out-of-sample** 1X2 log loss on the scored rows;
  - **in-sample** log loss, computed every fourth refit (every 28 days) and averaged over those
    refits. Primary: on the training matches of the window's last 365 days, unweighted, the
    rows the decayed fit leans on most. Also shown: on the whole window;
  - training size: the mean number of matches in the window.

**Blend learning curves.**
- The live blend (`match_calibration.fit`, 28-day refits), fitted on Pinnacle's fair close as
  live, beside the 730-day model.
- Training rows capped at the last 1, 2, 3 and 4 seasons (365 × k days), and uncapped (today).
- In-sample and out-of-sample log loss both apply the blend to the fair **close**, so the two
  sides of the variance measure use the same input. The early-price version (as bet) is also
  shown.
- Blend rows start in 2019/20, since Pinnacle's close in football-data starts there. So the
  blend's 3- and 4-season caps are only reached late in the period, and the read says so.

**Reference levels** on the same rows: Pinnacle's Shin-fair close (the best achievable, the
"human-level" line) and its fair early price.

**Measures**, per league and pooled, each with a match-bootstrap range:
- **bias** = out-of-sample log loss − the close's log loss;
- **variance** = out-of-sample − in-sample;
- also out-of-sample − the early price's log loss.

**Reading.** Decided by which measure is larger in each league:
- bias > variance, with variance's range including 0 or below 0.005: the model lacks
  information or flexibility (more factors, or a richer model);
- variance > bias: overfitting (more regularisation, a longer window, more data).
- If out-of-sample log loss falls as the window grows, more data helps (a variance sign). If it
  is flat while in-sample stays near out-of-sample, the error is bias.

**Team-rating stability** (730-day window):
- for each team, attack and defence ratings at successive weekly refits: the median
  week-to-week change, and the correlation of all teams' ratings between refits 28 days apart;
- per league and season.
- Descriptive. A rating that moves a lot week to week while out-of-sample log loss doesn't
  improve is a variance sign.

**Configurations logged:** 8 leagues × 4 windows (32 model configurations) and 8 × 5 blend caps
(40), so 72 toward the programme's count. No bets, no CLV.

**Code.** `lab/tuning_base.py`, `lab/tuning_bias.py`; workflow `tuning.yml` `phase=bias` (a job
per league, then a pool job), log line `TUNING_BIAS_JSON`, every file in the artifact.

In-sample is measured per refit, so a variance range resamples the scored matches for the
out-of-sample term and the refits for the in-sample term, independently.

### Phase 1: results (2026-11-08; `odds-check.yml` `task=tuning-bias` run 42460226305, 0 credits, no key)

All eight leagues ran. 2024/25 was never loaded.
- **Rows:** 16,038 matches predicted by all four windows and priced early and close. The
  blend's 12,717 are those with a fit under every cap.
- **Configurations:** 72 (32 model, 40 blend). The running count is in the file.
- **Files:** in the run's artifact (`tuning_bias.json`, per-league row files).

**The match model** (log loss per match, pooled; ranges 95%, resampling matches):

| Window | Out of sample | In sample (last 365 days) | Bias (− close) | Variance (out − in) |
| --- | --- | --- | --- | --- |
| 365 days | 1.0236 | 0.9774 | +0.0229 (+0.0198 to +0.0261) | +0.0462 (+0.0382 to +0.0536) |
| **730 (today)** | **1.0207** | **0.9834** | **+0.0200 (+0.0171 to +0.0230)** | **+0.0373 (+0.0297 to +0.0446)** |
| 1,095 | 1.0204 | 0.9859 | +0.0198 (+0.0169 to +0.0226) | +0.0346 (+0.0270 to +0.0415) |
| 1,460 | 1.0201 | 0.9870 | +0.0194 (+0.0166 to +0.0222) | +0.0331 (+0.0255 to +0.0401) |

Reference levels on the same rows: Pinnacle's fair close 1.0007, its early price 1.0039. The
730-day model is 0.0168 (+0.0141 to +0.0195) worse than the early price.

**Per league** (730 days; bias / variance; the larger one wins by the pre-registered rule):

| League | Bias | Variance | Larger |
| --- | --- | --- | --- |
| E0 | +0.019 | +0.032 | variance |
| SP1 | +0.012 | +0.011 | bias |
| D1 | +0.013 | +0.034 | variance |
| I1 | +0.019 | +0.029 | variance |
| F1 | +0.016 | +0.022 | variance |
| E1 | +0.021 | +0.044 | variance |
| E2 | +0.028 | +0.042 | variance |
| E3 | +0.026 | +0.040 | variance |

**The blend** (live form, 28-day refits; the close as input on both sides):

| Training rows | Out of sample (close input) | Out of sample (early, as bet) | In sample | Variance |
| --- | --- | --- | --- | --- |
| last season | 1.0070 | 1.0096 | 0.9937 | +0.0133 (+0.0044 to +0.0219) |
| last 2 | 1.0056 | 1.0085 | 0.9954 | +0.0102 (+0.0020 to +0.0180) |
| last 3 | 1.0046 | 1.0075 | 0.9967 | +0.0080 (−0.0001 to +0.0160) |
| last 4 | 1.0043 | 1.0071 | 0.9970 | +0.0073 (−0.0010 to +0.0152) |
| **all (today)** | **1.0044** | **1.0073** | **0.9973** | **+0.0071 (−0.0011 to +0.0150)** |

**Team ratings** (730 days, weekly refits): the median week-to-week change in a rating is about
0.016, and 28 days apart all teams' ratings correlate about 0.86–0.92 (E2 and E3 shown in the
log; every league is in the file).

**Reading.**
- By the pre-registered rule, the model's error is mostly **variance** in seven leagues of eight;
  La Liga is the exception, where bias and variance are about equal.
- But the learning curve qualifies this. Four times more data (365 → 1,460 days) moves out of
  sample by only 0.0035, and 730 → 1,460 by 0.0006. The in-sample gap shrinks because in-sample
  gets worse, not because out of sample gets better.
- So the gap is mostly the optimism of fitting about 40 team ratings on the window. More data
  won't close it; shrinking the ratings might. Phase 3's grid will therefore add the ratings
  ridge (`DixonColes(ridge=)`, today 0) beside xi, a change made before that phase is
  pre-registered.
- The 0.020 gap to Pinnacle's close is the information the market has and the model doesn't.
  That is the LASSO's and the ceiling analysis's question.
- **The blend** has low variance and gains a little from more rows; uncapped (today) is as good
  as any cap. Nothing to tune there.

## Model evaluation, stage 1: method selection (owner via the lead, 8 Nov; checks written before any run)

The owner's framework for every model has three stages: which method, how good it is, and how
to make it better. This stage asks, for each model, whether the method suits the target, the
type of data and the size of the data, and whether its assumptions hold on development data.
It is descriptive: no verdict on any strategy, no bets, 0 credits. 2024/25 stays locked, and
so do the goalscorer judged window and corners' 2026/27 test.

**Assumption checks.** These are out of sample, on 2017/18–2023/24 (`lab/model_assumptions.py`,
`odds-check.yml` `task=model-assumptions`).
- **Goals** (match model, Dixon-Coles + xG, walk-forward as live: weekly refits, 730 days, xG
  weight 0.7, goals only in E1–E3):
  - raw variance-to-mean, home, away and total;
  - dispersion given the model's own means: the mean of (y − λ)²/λ over both sides. It is 1
    when the counts are Poisson around the model's means;
  - the correlation of the home and away residuals (y − λ). The model assumes independence
    apart from the low-score correction;
  - the 0-0, 1-0, 0-1 and 1-1 cells: observed share vs the model's matrix (with ρ) vs
    independent Poisson on the same means.
- **Corners** (model (f), refitted every 28 days on the 730 days before, as live):
  - dispersion under Poisson, and under the fitted NB2 (1 when NB2 is right);
  - the mean α;
  - the residual correlation between home and away corners.
- Every figure has a 95% range from 2,000 draws resampling matches, seed 0, per league.
- Data size per league-season.

**Not recomputed (cited):**
- the 1X2 bake-offs (rounds 1–3, and rounds 4, 5 and 7: ML vs Dixon-Coles);
- corners bake-offs 1 and 2;
- goalscorer candidates A–H;
- the player shots model's stage-1 checks (`players.yml`, `E0_players.json` on data-log).

Their recorded run ids go in the table.

**Output.** One table:
- model, target type, method, data and size;
- assumptions checked with the result;
- alternatives tried, with where they were recorded;
- a one-line verdict on the method.

### Stage 1: results (2026-11-08; `odds-check.yml` `task=model-assumptions` run 42461482443, 0 credits, no key)

The first run (42460421494) gave the same goals numbers. Its corner part failed on a
season-code bug, fixed before this run. Out of sample, 2017/18–2023/24; ranges are 95%,
resampling matches.

**Goals** (match model; matches per league from 2,089 in D1 to 3,713 in E1):

| League | Dispersion given the model (Poisson = 1) | Home–away residual corr. | 0-0: observed − model | 0-0: observed − independent Poisson | 1-1: observed − model |
| --- | --- | --- | --- | --- | --- |
| E0 | 1.004 (0.957–1.056) | −0.044 (−0.079 to −0.007) | −0.009 (−0.018 to −0.000) | −0.005 | −0.003 |
| SP1 | 0.926 (0.886–0.968) | +0.075 (+0.037 to +0.114) | −0.001 | +0.003 | +0.007 |
| D1 | 1.033 (0.982–1.087) | −0.084 (−0.123 to −0.046) | −0.015 (−0.024 to −0.005) | +0.000 | +0.010 |
| I1 | 0.919 (0.880–0.959) | +0.058 (+0.020 to +0.095) | −0.006 | +0.001 | +0.006 |
| F1 | 0.978 (0.933–1.028) | −0.003 | −0.010 (−0.020 to +0.000) | −0.005 | +0.006 |
| E1 | 1.029 (0.991–1.068) | +0.000 | −0.007 | −0.006 | +0.004 |
| E2 | 1.061 (1.017–1.109) | +0.014 | −0.006 | −0.004 | +0.003 |
| E3 | 1.083 (1.040–1.130) | +0.021 | −0.007 | −0.004 | +0.006 |

- **Poisson is a fair assumption around the model's means.** Dispersion is 0.92–1.08: slightly
  under-dispersed in La Liga and Serie A, slightly over in League One and Two.
- **Independence holds roughly.** The home–away residual correlation is within ±0.08,
  negative in E0 and D1 and positive in SP1 and I1.
- **The low-score correction over-corrects 0-0.** The fitted model expects more 0-0 draws than
  happen in every league: 0.1–1.5 points too many, with the range below 0 in E0 and D1.
  Independent Poisson on the same means is closer at 0-0. At 1-1 the model is nearer than
  independent Poisson, and 1-1 is a little more frequent than either. The correction helps 1-1
  but costs 0-0. A candidate for phase 3 is ρ fitted on goals only, not the xG blend; to be
  pre-registered there.

**Corners** (model (f), refitted every 28 days on the 730 days before, as live; 2,142–3,863
matches per league):

| League | Dispersion, Poisson | Dispersion, fitted NB2 (= 1 if right) | Mean α (home / away) | Home–away residual corr. |
| --- | --- | --- | --- | --- |
| E0 | 1.42 | 1.107 (1.062–1.152) | 0.051 / 0.063 | −0.22 (−0.25 to −0.18) |
| SP1 | 1.42 | 1.090 (1.041–1.140) | 0.057 / 0.076 | −0.22 |
| D1 | 1.43 | 1.124 (1.070–1.177) | 0.061 / 0.053 | −0.18 |
| I1 | 1.43 | 1.079 (1.035–1.123) | 0.063 / 0.067 | −0.18 |
| F1 | 1.44 | 1.072 (1.022–1.123) | 0.065 / 0.083 | −0.21 |
| E1 | 1.39 | 1.089 (1.051–1.127) | 0.048 / 0.064 | −0.18 |
| E2 | 1.42 | 1.072 (1.033–1.110) | 0.054 / 0.074 | −0.19 |
| E3 | 1.40 | 1.069 (1.032–1.108) | 0.063 / 0.065 | −0.19 |

- **Corners are clearly over-dispersed** (Poisson 1.39–1.44), so NB2 is the right family.
- **NB2's α, moment-matched in sample, is still too small out of sample.** It leaves 7–12% more
  variance than allowed, with every range above 1. Out of sample the means carry their own
  error, which an in-sample α can't see. The intervals are a little too narrow, so a line far
  from the mean is priced a little too confidently.
- **Home and away corners are negatively correlated given the means** (−0.18 to −0.22 in every
  league): when one side wins more corners the other wins fewer. Model (f) treats them as
  independent. That does not affect a team line, but it would misprice a match-total corner line
  built by adding the two (too wide). For Corners, who own model (f).

**Method table** (the models in scope; "verdict" is on the method, not on profit):

| Model | Target | Method | Data and size | Assumptions checked | Alternatives tried (recorded) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Match model | 1X2, 3 classes (via a score matrix) | Dixon-Coles: Poisson goals with a low-score correction, xG-blended targets, time decay | football-data + Understat; 306–552 matches a league-season, 730-day windows (about 600–1,100 matches) | Poisson around the means holds (0.92–1.08); independence roughly; 0-0 over-corrected | ML on Elo/xG/form/rest, a tuned DC, a DC+price blend: bake-offs 1–3 (runs 37542756710, 37543374450; lower leagues and big four: `docs/lab.md`): nothing beats the price | Right family; the 0-0 cell and shrinkage (phase 1) are the levers |
| Blend (Lean's p_bet) | 1X2 | Multinomial logit on log price and log model, 28-day refits | Pinnacle close + model, from 2019/20; about 1,000+ rows a fit | Calibration in the backtest files | Learned edge thresholds, filters, price bands (`docs/lab.md`) | Right method; at its data limit (phase 1) |
| Cup model (UCL) | 1X2 | Cross-league goals-only DC with ridge | ESPN UEFA + football-data leagues; about 120 UCL matches a season | Not checked here (stage 2 scores it) | None recorded | Never compared with an alternative: an open gap |
| Corners model (f) | Corners per team, counts | Shrunk team ratios, NB2 per side | football-data HC/AC; 730 days | Over-dispersed (NB2 right), α a little small out of sample, home–away correlation −0.2 ignored | Corners bake-offs 1 and 2 (`docs/totals.md`), recalibration, cup corners: (f) chosen, nothing beats the price | Right family; α and the joint model are the levers |
| Goals distributions (totals) | Team and total goals, counts | The match model's score matrix | As the match model | As goals above | Totals bake-off (`docs/totals.md` "Verdict (totals)") | As the match model |
| Goalscorer B | Scores (binary) | NB regression per player on factors, Dixon-Coles team means | Understat players, five leagues | Calibration recorded (`docs/player_props.md` §14) | Candidates A–H, B-cal (§9, §14): B kept | Right method; ranks like the books (AUC 0.746) |
| Player shots (parked) | Shots / on target, counts | NB2 with a start/sub mixture | Understat shots, E0 | Stage-1 checks in `E0_players.json` (data-log) | Blend with the line, segments (`docs/player_props.md` §7) | Parked; no new work |

**What stage 1 says.**
- Every live model uses a method that fits its target type, and the counting assumptions mostly
  hold.
- Three specific fixes are worth testing, and the grid in phase 3 can take them:
  - the match model's 0-0 cell (ρ fitted on goals);
  - its rating shrinkage (phase 1);
  - corners' out-of-sample α and the home–away correlation (Corners' call).
- The cup model is the one never compared with an alternative.
- **A note on the holdout:** the 1X2 bake-offs (1 and 3) and corners bake-off 1 each opened their
  2024/25 holdout once in October. 2024/25 is therefore locked for strategies (the strategy
  search) but not untouched for model comparisons. The tuning programme's judged read must say
  so.

## Model evaluation, stage 2: scorecards (owner via the lead, 8 Nov; method written before any run)

**What it is.** One out-of-sample scorecard for each model, each set beside the market's price on
the same rows. It is descriptive: there is no pass rule, and nothing live changes because of it.
The file is `lab/model_scorecard.json`. 2024/25 stays locked. This first part covers:

- the 1X2 match model;
- the Lean blend;
- Pinnacle's fair early and close prices;
- the corner model (f).

The cup model, goalscorer B, the goal distributions, the retired shots model and the bake-off
candidates come in later parts. Each part's method is written here before it runs.

**1X2: model, blend, Pinnacle early, Pinnacle close.**
- **Rows:** `residual_map.load_league`'s outcome rows.
  - Eight leagues, 2019/20–2023/24, in the seasons the Lean backtest scores (90%+ coverage).
  - Weekly walk-forward model, as live: xG weight 0.7, goals only where there is no xG.
  - Blend refitted every 28 days.
  - Only matches that all four series price are used.
- **Per series, pooled and per league:**
  - **Log loss:** 1X2, per match. Its 95% range resamples matches (2,000 draws, seed 0), and
    so does the paired difference against Pinnacle's early price.
  - **Brier score:** the sum over the three outcomes.
  - **ROC AUC:** with `lab/auc.py`'s `compare` (imported, not edited), over every outcome row,
    with a paired difference against the early price.
  - **Calibration:** intercept and slope, with ranges clustered by match (`calibration.reliability`).
  - **Argmax confusion matrix:** 3 × 3, actual by the outcome each series makes most likely,
    and its accuracy.
- **Confusion matrices at each live strategy's threshold.** Each outcome row is "picked" when the
  strategy would bet that side.
  - **Model 12%:** the side with the largest p_model × Pinnacle early odds − 1, when that is at
    least 0.12.
  - **Lean:** `lean_backtest.bets`' picks: z ≥ 1 on the blend, all odds.
  - Reported:
    - the 2 × 2 counts (picked or not, won or lost);
    - the picks' win rate, set beside their mean implied chance (1/odds) and their mean
      Pinnacle fair early chance;
    - the picks' recall, as the share of all winning outcomes.
  - This shows whether a strategy's picks win more often than the price says. It is the
    classification view of the CLV results already on record.

**Corners: model (f), team corners.**
- **Rows:** `model_assumptions.corner_walk` (model (f), refitted every 28 days on the 730 days
  before), eight leagues, 2017/18–2023/24. That is stage 1's sample. There is no corner price
  history, so there is no market column.
- **Baseline:** each block's league mean home and away corners over the same 730 training days.
- **Per series, pooled and per league:**
  - RMSE and MAE of the mean against the count;
  - the NB2 log score (model (f): its fitted α; baseline: Poisson);
  - the coverage of the central 80% and 90% intervals (NB2 for (f), Poisson for the baseline),
    as the share of counts inside each interval.
  - (f) minus baseline, with match-resampled 95% ranges, for RMSE and the log score.

**Run.** `tuning.yml` `phase=scorecard`: a job per league, then a pool job that writes the file and
prints it in base64 chunks with its SHA-256, as `residual_map` does. No key, 0 credits.

### Stage 2, part 1: results (run 42470580721, descriptive)

Run note: attempt 1 lost four league jobs to the uv download outage before any code ran. "Re-run
failed jobs" completed them on the same commit (1171b4a0).

**1X2, 2019/20–2023/24.** 13,667 matches priced by all four series. Log loss (lower is better)
and ROC AUC (higher is better):

| | Model | Blend | Pinnacle early | Pinnacle close |
| --- | --- | --- | --- | --- |
| Log loss, pooled | 1.0225 | 1.0062 | 1.0051 | 1.0020 |
| AUC, pooled | 0.662 | 0.679 | 0.680 | 0.683 |

- **Per league:** the model is behind Pinnacle's early price in every league, by 0.007 (D1) to
  0.022 (E2). The blend is within 0.003 of the early price everywhere. It is level with or ahead of
  the early price only in I1 (0.9650 vs 0.9653), SP1 (0.9734 vs 0.9743) and E1 (1.0406 vs 1.0405),
  where Pinnacle's close is no better than its early price either.
- **Model 12%'s picks:** 6,333 outcome rows. They won 27.0%, against 28.7% implied by the odds
  and 27.7% by Pinnacle's fair early price. The picks win less often than even the fair price
  says, so the 12% "edge" is the model's over-confidence. This agrees with the CLV record.
- **Lean's picks:** 2,461. They won 40.4%, against 41.0% implied and 40.0% fair. Their win rate
  tracks the fair price: the blend adds nothing the price lacks.
- Calibration slopes, Brier scores, the paired log-loss ranges and the 3 × 3 argmax confusion
  matrices are only in the JSON file (below), not in the run's summary lines.

**Corners: model (f) against the league-mean baseline, 2017/18–2023/24.**
- Pooled RMSE: 2.666 for (f) against 2.745 for the baseline.
- Pooled log score: −2.352 against −2.427.
- (f) beats the baseline in every league. The gain is largest in E0 (RMSE 2.730 vs 2.938) and I1
  (2.716 vs 2.851), and smallest in E3 (2.647 vs 2.668).
- (f)'s central 80% interval covers 84–86% of counts in every league. That is slightly wide:
  whole-number counts make a central interval cover more than its nominal level, so this is
  consistent with the NB2 fit, not a sign that it is too wide.

**The committed file** (`lab/model_scorecard.json`; SHA-256 `3c815c30…c29212`, matching the
run's) adds two things to the summary lines.

Paired log-loss differences against Pinnacle's early price (positive = worse than the early price):

| Series | Difference | 95% range |
| --- | --- | --- |
| Model | +0.0174 | +0.0145 to +0.0201 |
| Blend | +0.0011 | −0.0000 to +0.0023 |
| Close | −0.0030 | −0.0043 to −0.0019 |

The close is the only series that beats the early price.

Calibration slopes (1 = calibrated, below 1 = over-confident):

| Series | Slope | 95% range |
| --- | --- | --- |
| Model | 0.93 | 0.88 to 0.97 |
| Blend | 0.98 | 0.94 to 1.03 |
| Early | 1.01 | 0.97 to 1.06 |
| Close | 1.02 | 0.97 to 1.06 |

The model is over-confident: its range is below 1. The blend fixes that.


### Stage 2, part 2: method (written before any run; descriptive, no pass rule)

**(a) The goal distributions** (the score matrix behind the Goals rows and the team totals):
- **Rows:** the same walk-forward as part 1, eight leagues, 2019/20–2023/24, with the score
  matrix kept. It uses the live model as it now stands, with each league's ratings ridge
  (`leagues.match_ridge`, merged after part 1 ran). Amended before any run: part 1 scored the
  model without the ridge.
- **Total goals over/under 2.5:**
  - log loss, Brier, AUC and the calibration slope for the model's chance, set beside Pinnacle's
    Shin-fair early and close O/U 2.5 (football-data P>2.5, PC>2.5);
  - only matches all three price are used;
  - the paired log-loss difference against the early price, with a match-resampled 95% range.
- **Total goals as a distribution (0 to 6+):**
  - the ranked probability score of the model's distribution, against a baseline: Poisson at
    the league's mean total over the same 730 training days;
  - the share of matches inside the model's central 80% interval.
- **Each team's goals:** RMSE and MAE of the expected goals; the log score against the
  baseline's Poisson at the league mean for home and away goals.

**(b) The cup model (UCL):**
- **Rows:** `cup_model.history`'s walk-forward chances (Monday refits on matches before them)
  on the Champions League matches with a bought close (2024/25 and 2025/26, `EVAL_SEASONS`).
- **Reported:** log loss, Brier, AUC and the calibration slope beside Pinnacle's Shin-fair close
  and DraftKings' close on the same matches, and the paired log-loss difference against
  Pinnacle's close.
- These seasons are the closes already read by `cup_backtest` (published since October). No new
  data is opened, and the domestic 2024/25 lock is not touched.

**(c) Goalscorer B:**
- **Rows:** the 2025/26 development starters that `goalscorer-test.yml` (`design=dev`, no key,
  0 credits) joins to cached prices. These are the rows `lab/auc.py` read. Their artifacts have
  a 7-day retention, so they are rebuilt by one dispatch.
- **Reported:** log loss, Brier, AUC and calibration for B beside the season-goals and season-xG
  benchmarks and the best price (1/odds, margin included: no book quotes a No price).
- **At the priced test's threshold T = 20%:** the picks' win rate beside their mean 1/odds
  (picked = B × best odds − 1 ≥ 0.20).
- §16's judged forward window is not read.
- **Source (amended before (c) ran, lead 8 Nov):** the per-match Understat player files for SP1,
  D1, I1 and F1 were lost from the cache before 1 Nov, so the rows cannot be rebuilt (run
  42474646236 failed for those four). B is scored instead from Player props' rescue of the 1 Nov
  development artifacts: artifact 13615572896, "goalscorer-1nov-rescued", which holds
  `judged_<league>.csv.gz` for all five leagues, 2025/26, from dev run 41346853368. Those rows
  were built at commit 182a2c3, before `FIT_OPTIONS` made the fit reproducible, so a rebuild
  could differ slightly in B's chances.

**Run.**
- (a) and (b): `tuning.yml` `phase=scorecard2` (a job per league for (a), one cup job, a pool
  job).
- (c): the pool job fetches the rescued artifact by id (input `goal_artifact`, through the
  artifacts API with the workflow token; `goal_run` remains for a whole run's
  `goalscorer-dev-*` artifacts).
- All three are added to `lab/model_scorecard.json` as `goals`, `cup` and `goalscorer`.


### Stage 2, part 2: results (run 42476689024, descriptive)

An earlier run (42476331121, at the commit before the goalscorer input existed) scored only (a)
and (b), and was not read. This run is the read.

**(a) Goal distributions** (the live model with its ridge, eight leagues, 2019/20–2023/24).
- **O/U 2.5:** log loss 0.6836 for the model, 0.6765 for Pinnacle's early price and 0.6745 for
  its close; AUC 0.582, 0.603 and 0.608.
  - The model is worse than the early price by +0.0071 (+0.0053 to +0.0087).
  - As in 1X2, the model trails the price on totals.
- **Total goals (0 to 6+):**
  - ranked probability score 0.1439, against 0.1452 for the league-mean Poisson baseline;
  - the model's central 80% interval covers 88.6% of matches. With whole-number goals and few
    classes a central interval over-covers, so this is not a sign that the spread is too wide.
- **Each team's goals:** RMSE 1.147 against the baseline's 1.200; log score −1.448 against −1.490.
- So the model clearly beats a no-skill baseline, and is clearly behind the market.

**(b) Cup model, UCL** (302 matches with a bought close, 2024/25–2025/26).
- Log loss: 0.9535 for the model, against 0.9449 for Pinnacle's close.
- The ranges, the DraftKings close and the calibration are in the JSON file.

**(c) Goalscorer B** (the rescued 1 Nov development rows, five leagues, 2025/26 starters).
- **Log loss:** 0.2913 for B, 0.3181 for the season-xG benchmark, 0.4603 for season goals and
  0.2953 for the best price as 1/odds.
- **B beating 1/odds is not an edge.** No book offers a No price, so 1/odds keeps the bookmaker's
  margin and overstates every chance; it is not a fair price. The fair-price comparison is the
  priced test's (§16).
- **At T = 20%:** 2,113 picks. They won 9.5%, against 10.1% implied by 1/odds. Even at a price
  that includes the margin, the picks win less often than the price says.

**The committed file.** The pool log prints `model_scorecard2.json` (SHA-256 `9ee625d1…97c8db`).
It goes beside part 1's file by the same route as part 1 (the lead decodes and commits it).


### Stage 2 extras: the bake-off candidates, from recorded results (no new runs)

The retired shots model is skipped (lead, 8 Nov). Every line below is copied from the verdict
already on record; nothing was re-run.

| Study | Candidates | Recorded verdict | Where |
| --- | --- | --- | --- |
| 1X2 bake-off 1 (E0) | (a) live DC + xG, (b) hierarchical Poisson, (c) LightGBM, (d) multinomial logistic, (e) stack with the early price | None adds to Pinnacle's early price, on development or holdout; picks' CLV −3.6% to −5.1% | "Verdict (bake-off 1)" |
| 1X2 bake-off 2 (E1–E3) | goals-only versions of a–e | Log loss 0.016–0.021 worse than the early price; no blend weight above 0; CLV −3.8% to −4.9% | "Verdict (bake-off 2)" |
| 1X2 bake-off 3 (SP1, D1, I1, F1) | a–e with xG | None passes; picks give up 3–7% against the close; Serie A's stack the one near miss | "Verdict (bake-off 3)" |
| Corners bake-off 1 (round 11) | match-total and team-corner models | Total: the league average is as good. Team: gain over the average, but over-confident (slopes below 0.80); none passes | `docs/totals.md` |
| Corners bake-off 2 (round 13) | (f) and rivals | (f) is the finalist in E0, I1 and F1 (locked test 3 Feb 2027); no finalist in SP1, D1 or E1 | `docs/totals.md` |
| Goalscorer (A–H) | B, B-cal and benchmarks | B passes the pooled forward model-quality check (log loss vs season xG +0.057, +0.040 to +0.075); the priced test runs to 1 Feb 2027 | `docs/player_props.md` §14, §16 |
| Model settings (tuning) | ratings ridge, ρ, ξ, window, xG weight, blend refits | Only the per-league ridge passes (2025/26 judged read); live since 8 Nov | "Model settings: the judged read on 2025/26" |
| LASSO on the residual | 13 pre-match factors | No edge; the study closes and 2024/25 is not opened | "LASSO on the market residual" |

**Reading:** every model family tried improves on a no-skill baseline and none adds to
Pinnacle's price. The only change that passed a judged test (the ridge) is a prediction-quality
gain in the goals-only leagues, not a price edge.

### Corner dispersion f-oos: scoring for the corners team

The pre-registration is the corners team's (`docs/totals.md` "Corner dispersion: candidate
f-oos"), and is followed exactly. Code: `lab/corner_foos.py`, `tuning.yml`
`phase=foos-dev` then `phase=foos-judged`.
- **Development (2017/18–2023/24):** (f) and f-oos through `corner_walk` on identical blocks.
  Reported: NB2 dispersion, PIT deciles, 50%/90% coverage, and the per-match summed binary log
  loss at both teams' half lines 2.5–8.5, with the paired difference f-oos − (f) and its range.
- **The judged read (2025/26, once):** only if development shows an improvement. The holdout is
  unlocked from 2025-07-01 with a logged reason. Any row outside 2025/26 is refused; 2024/25 is
  training only; no season after 2025/26 is loaded.
- Discrete central intervals over-cover by construction, so coverage is compared between the two
  models, not against the nominal level.

**Development result** (also in `docs/totals.md`):

- **Run:** `tuning.yml` `phase=foos-dev`, run 42477403136, frozen code 94e7be2f.
- **Sample:** 23,934 matches in the eight corner leagues, 2017/18–2023/24. (f) and f-oos were
  refitted on identical 28-day blocks.
- **Half-line log loss** (summed over both teams' lines 2.5–8.5, per match): (f) 7.3999, f-oos
  7.3975. Difference **−0.0025 (−0.0041 to −0.0009)**; f-oos is better, and the range is below 0.
- **NB2 dispersion:** 1.085 for (f), 1.023 for f-oos. f-oos is near 1 in every league:
  1.015–1.037, against 1.069–1.124 for (f).
- **PIT deciles:**
  - (f) is U-shaped: 0.107 in the bottom decile, 0.105 in the top, and down to 0.096 in the
    middle. Its chances are too narrow.
  - f-oos is flat at 0.099–0.102.
- **Coverage:** 50% interval 59.8% → 61.0%; 90% interval 92.7% → 93.3%. Whole-number counts
  over-cover by construction, so this is read between the two models, not against the nominal
  level.
- **Per league** (difference, 95% range):

  | League | Difference | 95% range |
  | --- | --- | --- |
  | E0 | −0.0068 | −0.0118 to −0.0022 |
  | E2 | −0.0040 | −0.0068 to −0.0010 |
  | F1 | −0.0039 | −0.0093 to +0.0015 |
  | I1 | −0.0032 | −0.0087 to +0.0022 |
  | SP1 | −0.0021 | −0.0078 to +0.0034 |
  | E1 | −0.0019 | −0.0056 to +0.0017 |
  | E3 | −0.0009 | −0.0037 to +0.0020 |
  | D1 | +0.0033 | −0.0040 to +0.0113 |

  Seven leagues point the same way; D1 points the other way, with a range that includes 0.
- **Verdict:** development shows an improvement, so the pre-registered single 2025/26 judged
  read is warranted. It is dispatched only after this record is merged and the lead says go.

#### f-oos judged read on 2025/26: fail (Model evaluation and tuning, 8 Nov; read once)

- **Run:** `tuning.yml` `phase=foos-judged`, run 42478718647, default branch at 2ef62b58 (the
  frozen code of the development run). The `Holdout` was unlocked from 2025-07-01 with the
  pre-registered reason. Seasons loaded: 2022/23–2025/26. 2024/25 was training only, and nothing
  after 30 June 2026 was loaded.
- **Sample:** 3,408 matches in 2025/26, eight corner leagues.
- **Half-line log loss** (per match): (f) 7.3831, f-oos 7.3804. Difference **−0.0027 (−0.0069
  to +0.0011)**. The range includes 0, so the read **fails** the pre-registered rule (range
  below 0). The point estimate matches development's (−0.0025), but one season is too small to
  confirm it.
- **Descriptive, as in development:**
  - Dispersion: 1.101 for (f), 1.049 for f-oos.
  - PIT: (f) is U-shaped again (0.104 bottom, 0.106 top). f-oos is flatter (0.095–0.105).
  - Coverage: 50% interval 60.1% → 60.9%; 90% interval 93.1% → 93.6%.
- **Per league** (difference, 95% range):

  | League | Matches | Difference | 95% range |
  | --- | --- | --- | --- |
  | E0 | 380 | −0.0123 | −0.0226 to −0.0027 |
  | E3 | 552 | −0.0064 | −0.0160 to +0.0024 |
  | I1 | 380 | −0.0050 | −0.0166 to +0.0060 |
  | SP1 | 380 | −0.0039 | −0.0235 to +0.0148 |
  | E2 | 552 | −0.0032 | −0.0074 to +0.0011 |
  | D1 | 306 | −0.0013 | −0.0196 to +0.0195 |
  | E1 | 552 | −0.0004 | −0.0060 to +0.0055 |
  | F1 | 306 | +0.0154 | −0.0013 to +0.0308 |

  Seven leagues point toward f-oos. F1 points the other way, with a range that just includes 0.
  In development, D1 was the one league pointing the other way. So no league is consistently
  worse.
- **Verdict:** fail. (f) keeps its in-sample α in `corners_live`, and nothing live changes.
  f-oos is not re-read on 2025/26. Any further test needs its own pre-registration on unused
  data (2026/27 once the season ends, outside E0/I1/F1's locked bake-off 2 test). Its gain is
  tiny either way: about 0.003 in log loss per match, on lines far from the mean, against a
  6% margin.

## Model tuning programme, phases 2 and 3 (continued from "Model tuning programme" above)

### Phase 2: ceiling analysis (pre-registered 2026-11-08, before any run)

**Question.** Where in the pipeline is the upside? The pipeline runs: data → match model →
blend → bet rule → execution (which book, when). For each stage in turn, swap in a perfect
or best-available version and measure how much the Lean rule's results improve. **Every
oracle is descriptive and never tradable.** No verdict and no bet comes from this phase.

**The base.**
- The Lean backtest as `backtest-lean` builds it (`lean_backtest.league_report`): the model
  walk-forward from 2019-07-01 (two-season burn-in), the blend's 28-day fits, σ per fit, Lean's
  1σ rule on every side at every price (the all-odds replay), entry at Pinnacle's early price.
- Eight domestic leagues, scored seasons 2019/20–2023/24 (coverage ≥ 90%). 2024/25 is never
  loaded.
- End metrics: bets; CLV against Pinnacle's Shin-fair close (per $1); ROI per $1. Each comes
  with a 95% range from 2,000 bootstrap draws, seed 0, resampling bets (one bet per match).

**Stages** (each changes one thing from the base):
- **(a) Information ceiling.** The blend's chance is replaced by Pinnacle's fair close for that
  match. Same σ, same rule, same early entry. This is how much the Lean rule earns if it knew
  the close.
- **(b) Better form data, upper bound.** The model's chance is replaced, in training rows and
  targets, by independent Poisson 1X2 on the match's own post-match xG. The blend is then
  refitted walk-forward as usual. The five Understat leagues only (I1 2022/23 has no xG), so
  (b) is compared with the base on the same leagues.
- **(c) Rule tuning ceiling.** Lean's z cut swept over {0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3}. The
  best CLV is chosen in hindsight on the same rows. Reported with every cut, so the
  hindsight gain is visible.
- **(d) Execution: line shop.** Base picks on the matches the bought ten-book history covers
  (2020/21–2023/24, `dk_price_backtest`'s bodies). The pick is entered at the best price among
  the ten books at the 48 h look (each quote ≤ 6 h old, `dk_price_backtest.quote`) instead of
  Pinnacle's early price.
- **(e) Timing.** The same picks on the same matches, entered at Pinnacle's early price (the
  base), DraftKings' 48 h price, the best price at 48 h, and Pinnacle's quoted close (whose
  CLV is minus its margin by construction; ROI is the comparison there).

**Output.** One table: stage, bets, CLV and ROI with ranges, and the gain over its
reference:
- (a), (b) and (c) are compared with the base (on the same leagues for (b));
- (d) and (e) are compared with the base picks' Pinnacle-early entry on the same matches,
  paired by bet.

**Configurations counted:** 8 z cuts + 4 other stages = 12 toward the programme's count.

**Code.** `lab/tuning_ceiling.py`; `tuning.yml` `phase=ceiling`. The league jobs restore the
paid `odds-history-` cache (read only, with the archive fallback); no key, 0 credits. Log line
`TUNING_CEILING_JSON`.

### Phase 3: grid search on the never-tuned settings (pre-registered 2026-11-08, before any run)

**Question.** Do better values exist for the settings nobody ever tuned (settings audit), when
each one is chosen only on earlier seasons?

**Blocks.** Each block is varied one at a time from today's defaults, so the count stays honest
and every block's gain is its own:
- **A. Time decay × xG weight.** xi ∈ {0.0010, 0.0015, 0.0019, 0.0025, 0.0035} × xG weight ∈
  {0, 0.3, 0.5, 0.7, 0.85, 1} in the five xG leagues (30 configurations each). xi alone in E1–E3,
  which have no xG (5 each).
- **R. Ratings ridge** (added after phase 1, before this registration): ridge ∈ {0, 0.1, 0.3, 1,
  3} on `DixonColes`' attack and defence, at today's xi and xG weight (5 each).
- **B. Window × minimum team matches.** Window ∈ {365, 540, 730, 1,095} days × minimum ∈ {4, 6, 8}
  (12 each).
- **C. The blend's cadence.** Refit ∈ {14, 28, 56} days × minimum rows ∈ {200, 300, 500} (9 each),
  on today's model.
- **Not in this phase:**
  - Corners' 300-match minimum: Corners own model (f); asked before any work.
  - A goals-only ρ: stage 1's 0-0 finding needs a model change (`DixonColes` fits ρ with the
    rest), which is Moneyline's to build; noted for them.

**Method.**
- Every configuration is run walk-forward from 2017-07-01 to 2024-07-01: weekly model refits;
  for C, the blend's own cadence on the default model.
- **Nested choice:** for each season S from 2019/20 to 2023/24, the configuration with the lowest
  1X2 log loss over the seasons before S (from 2017/18; for C, from the blend's first fits) is
  used to predict S. The choice is made per league. S never chooses anything.
- Scored against today's default on the same rows: each block's rows are those every
  configuration in it predicts.
- 2024/25 is never loaded.

**Measures**, per block, per league and pooled:
- the nested configuration's out-of-sample log loss and the default's;
- the **gain** = default − nested per match, with a 95% range (2,000 draws resampling matches,
  seed 0);
- the configuration chosen for each season (stability: the same value chosen every season, or
  not);
- the best configuration in hindsight, as a descriptive upper bound only.

**Pass rule** (to recommend a change): a block's pooled gain has its range above 0. CLV and ROI
are descriptive and are computed only for a block that passes, with the Lean backtest re-run
on the nested setting. Any change goes into the single judged 2024/25 read at the end; nothing
goes live from development alone.

**Configurations counted:**
- per xG league: 30 + 5 + 12 + 9 = 56;
- per E1–E3 league: 5 + 5 + 12 + 9 = 31;
- 373 in all, toward the programme's count (with phase 1's 72 and phase 2's 12: 457).

**Code.** `lab/tuning_grid.py`; `tuning.yml` `phase=grid` (a job per league, then a pool job;
no key, 0 credits). Log line `TUNING_GRID_JSON`.

**Judged read (lead's decision, 8 Nov; added after phase 3's run was dispatched and before any
of its results were read).**
- **Model settings** (a phase 3 block that passes, any ridge, ρ or corner α change, LASSO's
  log-loss gain) are judged once on **2025/26**:
  - It was never used for match or corner model comparisons, and it is outside the
    development seasons.
  - Log loss is scored against today's defaults on the whole season, whose results are complete.
  - Pinnacle's fair price is the benchmark where football-data has it. About half of 2025/26 is
    priced in some leagues, so coverage is reported.
- **Before that read is pre-registered,** check that `xg-good-` holds the 2025/26 Understat files
  for E0, SP1, D1, I1 and F1, and name any gap. Goalscorer development used 2025/26 player rows;
  that is a different model and doesn't touch these settings.
- **2024/25 stays locked for any strategy-level read** (a betting rule's CLV), as the strategy
  search kept it. It was opened once in October for model comparisons (bake-offs 1 and 3, and
  corners bake-off 1); the final write-up states both.
- **Named candidates for that read, if development supports them:** ρ (the 0-0 correction),
  and corners' α and home–away correlation (Corners' model).

### Phase 3, block P: the low-score correction ρ (pre-registered 2026-11-08, before it runs)

Stage 1 found the fitted ρ over-predicts 0-0 in every league. Moneyline's `DixonColes(rho_option=)`
(PR #213; off by default, so the live model is unchanged) now allows ρ to be fixed or shrunk.
- **Block P:** ρ ∈ {free (today), fixed at 0 (no correction), penalty k·ρ² with k ∈ {1, 10, 100,
  1,000}}, at today's xi, xG weight, window and minimum. That is 6 configurations per league,
  48 in all (the programme's count rises to 505).
- **Penalty scale:** the penalty is added to the weighted log-likelihood, which sums about a few
  hundred decayed matches. So k = 1 barely moves ρ, and k = 1,000 holds it near 0. The grid
  spans that range.
- **Method, measures and pass rule:** exactly as the other blocks: nested per league and season
  on earlier seasons, scored against the default on the same rows, pass = pooled gain range
  above 0.
- **Follow-up, only if P passes:** the 0-0 and 1-1 cells under the chosen ρ (stage 1's measure),
  as a descriptive check. This run computes log loss only.
- **Judged read:** on 2025/26 if it passes (the lead's decision above).
- **Run:** `tuning.yml` `phase=grid-rho` (`tuning_grid --blocks P`).

### Phase 2: results (2026-11-08; `tuning.yml` `phase=ceiling` run 42463207351, 0 credits, no key)

Descriptive. Every oracle is labelled never tradable.
- **Seasons:** eight leagues, 2019/20–2023/24.
- **The base reproduces the recorded Lean backtest:** 2,462 bets, CLV −3.1% (−3.4% to −2.8%),
  ROI −1.3%. (`lean_backtest.json`'s −3.1% includes 2024/25.)

| Stage | Bets | CLV vs Pinnacle's close | ROI | CLV gain over its reference |
| --- | --- | --- | --- | --- |
| Base (Lean, z ≥ 1, Pinnacle early) | 2,462 | −3.1% (−3.4 to −2.8) | −1.3% | – |
| (a) the chance = Pinnacle's fair close | 3,475 | **+9.8%** (+9.6 to +10.1) | +13.6% | **+12.9 points** |
| (b) the model = Poisson on post-match xG (5 leagues) | 2,812 | −1.3% (−1.6 to −1.0) | +80%* | +1.2 (+0.6 to +1.7) vs −2.5% on the same leagues |
| (c) z cut in hindsight (best: 1.25) | 1,233 | −3.0% (−3.4 to −2.5) | −1.2% | +0.15 (−0.4 to +0.7) |
| (d) same picks, best of ten books at 48 h | 2,171 | −2.1% (−2.5 to −1.7) | −0.4% | **+1.0** (+0.9 to +1.2), paired |
| (e) same picks, DraftKings at 48 h | 2,171 | −4.9% | −3.2% | −1.8 (−1.9 to −1.6), paired |
| (e) same picks, Pinnacle's quoted close | 2,171 | −2.8% | −0.5% | +0.3 (−0.0 to +0.6), paired |

\* (b)'s ROI uses the match's own outcome-linked xG, so it is not a measure of anything tradable.
Its CLV is the meaningful number.

**z cuts:** CLV is flat across every cut:
- 0.5: −3.1% (6,266 bets)
- 0.75: −3.1%
- 1: −3.1%
- 1.25: −3.0%
- 1.5: −3.1%
- 2: −3.6% (177)
- 2.5: −2.6% (56)
- 3: −0.6% (21)

The rule's threshold is not where the loss is.

**Best book at the 48 h look:** Pinnacle on 1,127 of 2,171 picks, then DraftKings 284, BetRivers
184, Caesars 160, BetMGM 140, BetOnline 109, FanDuel 100, Bovada 61, ESPN Bet 6.

**Reading: where the ceiling is.**
- **Information:** knowing what the close knows is worth about 13 points of CLV. Every other
  stage is worth 1 point or less. The loss is not in the rule, the timing or the book; it is
  that the model and blend don't know what the market learns by kickoff.
- **Better form data:** even the match's own post-match xG lifts CLV by only 1.2 points. Form
  data alone, however good, does not reach the close.
- **Line shopping:** across ten books at 48 h it gains 1.0 point, leaving −2.1%. It narrows the
  loss and does not close it. Line shop vs Pinnacle (the live track) is the test of whether the
  best price alone, without the model, beats Pinnacle.
- **Implication for the programme:** stage 3's remaining effort is best spent on information the
  market prices before the close (the LASSO's factors, team news), not on rule tuning.

### Phase 3: results (2026-11-08; `tuning.yml` `phase=grid` run 42463376432, 0 credits, no key)

373 configurations; eight leagues; nested per league and season, 2019/20–2023/24; gains are
the default's log loss minus the nested choice's, per match.

| Block | Matches | Default | Nested | Gain (95% range) | Pass |
| --- | --- | --- | --- | --- | --- |
| A: xi × xG weight | 16,300 | 1.02135 | 1.02139 | −0.00005 (−0.00063 to +0.00051) | no |
| **R: ratings ridge** | 16,300 | 1.02135 | **1.01894** | **+0.00240 (+0.00167 to +0.00314)** | **yes** |
| B: window × minimum | 15,778 | 1.02030 | 1.02003 | +0.00028 (−0.00056 to +0.00108) | no |
| C: blend refit × minimum rows | 16,270 | 1.00444 | 1.00443 | +0.00002 (−0.00005 to +0.00008) | no |

**Block R, per league** (gain; the ridge chosen each season):
- **E1** +0.0042 (+0.0019 to +0.0065), **E2** +0.0054 (+0.0025 to +0.0086), **E3** +0.0055
  (+0.0032 to +0.0080): ridge 3 every season.
- D1 +0.0008 (ridge 3, range across 0); F1 +0.00004 (ridge 1–3).
- E0, I1 and SP1 about 0 (0 to 0.3 chosen).
- **Caution: 3 is the top of the grid.** In E1–E3 the best value may be larger. The judged read
  uses the frozen grid's rule as is (no new values are added after reading this).

**The other blocks:**
- **A:** the nested picks lean toward faster decay (xi 0.0025–0.0035), but gain nothing pooled.
- **B:** E1 alone gains +0.0027 (+0.0008 to +0.0048) with 1,095 days and minimum 4. F1 loses
  −0.0019 (−0.0035 to −0.0004). Pooled is about 0: one league of eight in each direction is
  what chance gives.
- **C:** the blend's cadence doesn't matter.

**Reading.** Shrinking the team ratings toward average improves the model's log loss by 0.0024
pooled, about an eighth of its 0.020 gap to Pinnacle's close. Almost all of it is in the three
goals-only English leagues, where the model has no xG to steady the ratings; there the gain is
0.004–0.005, about a fifth of their gap. This is phase 1's diagnosis confirmed: the model's
error is fitting optimism, and shrinkage is the lever. No other never-tuned setting matters.

**Next, as pre-registered.**
- The Lean backtest is re-run on the nested ridge for its CLV and ROI (descriptive).
- R becomes a named candidate for the single judged read on 2025/26, with the rule frozen:
  - per league, the ridge with the lowest log loss over the development seasons 2017/18–2023/24
    (2024/25 is not used, and 2025/26 never chooses);
  - 2025/26 log loss against today's default, pass = range above 0;
  - Pinnacle's fair price on the priced matches as the benchmark, with coverage reported;
  - 2025/26 Understat coverage checked first.

### Phase 3, block R2: a wider ratings ridge for the judged read's choice (pre-registered 2026-11-08, after block R's result and before R2 runs)

- **Why:** block R chose ridge 3, the top of its grid, every season in E1–E3. The lead suggested
  widening the choice before the 2025/26 judged read, which development never touched.
- **Said plainly:** this grid is set after seeing 3 win in development. That is why it is only a
  development choice. The judgement is on 2025/26, a season no setting has been chosen on.
- **Block R2:** ridge ∈ {0, 1, 3, 10, 30} at today's other settings, 5 per league, 40 in all.
- **Method:** as the other blocks. Nested per league and season on 2019/20–2023/24, scored against
  the default, pass = pooled gain range above 0 (descriptive here; R has already passed).
- **The judged read's ridge per league:** the value with the lowest log loss over the
  development seasons 2017/18–2023/24 in this block.
- **Run:** `tuning.yml` `phase=grid-ridge` (`tuning_grid --blocks R2`).
- **Count:** the programme's configuration count rises to 545.

### Phase 3, block R2: results (`tuning.yml` `phase=grid-ridge` run 42464940851, attempt 2 after a uv download outage; 0 credits)

- **Pooled gain:** +0.00270 (+0.00151 to +0.00389) over 16,300 matches, 40 configurations.
- **No league chose 30**, the new top value, so the optimum is now inside the grid.

| League | Gain (95% range) | Ridge chosen, season by season (2019/20–2023/24) |
| --- | --- | --- |
| E3 | +0.0079 (+0.0036 to +0.0125) | 10, 10, 10, 10, 10 |
| E1 | +0.0048 (+0.0006 to +0.0093) | 3, 10, 10, 10, 10 |
| E2 | +0.0043 (+0.0006 to +0.0083) | 3, 3, 10, 10, 3 |
| D1 | +0.0008 (−0.0018 to +0.0034) | 3 every season |
| F1 | +0.00004 | 3, 3, 1, 1, 1 |
| E0 | −0.0002 | default ×4, then 1 |
| I1 | 0 | default every season |
| SP1 | −0.0002 | 1, then default ×4 |

**Reading.**
- Among the goals-only leagues, the stronger ridge (10) beats 3 in E1 and E3.
- The xG leagues need little or none: the xG targets already steady the ratings.
- The judged read's per-league ridge is chosen by the rule pre-registered for R2. That is the
  lowest log loss over all of 2017/18–2023/24, computed by the judged-read code, so this
  season-by-season table does not set it.

## Model settings: the judged read on 2025/26 (FROZEN 2026-11-08 with the lead's approval, before any 2025/26 result is read)

**What is judged.**
- **Candidate R:** today's match model with a per-league ratings ridge. Each league's value is the
  one in {0, 1, 3, 10, 30} (block R2's grid) with the lowest mean log loss over the development
  seasons 2017/18–2023/24.
  - This is set after development showed ridge 3 (block R) and then 10 (block R2) doing best.
  - It is legitimate only because 2025/26 has never been used to choose or compare anything.
- **Candidate P: not included.** Block P failed in development (below), so the candidate is the
  ridge alone: one hypothesis, 95% ranges, no Bonferroni.

**The season.**
- 2025/26, 2025-07-01 to 2026-06-30, eight leagues; results are complete.
- The model is refitted weekly as live. Its 730-day training windows include 2024/25's results as
  training data only. 2024/25 is never scored here; it stays locked for strategy-level reads (a
  betting rule's CLV), as the strategy search kept it. It was opened once for model comparisons
  in October (bake-offs 1 and 3, corners bake-off 1).
- **Data check (run 42464974995, counts only):** 2025/26 Understat xG is attached to every
  match in all five xG leagues: E0 380/380, SP1 380/380, D1 306/306, I1 380/380, F1 306/306.
  No gap, so no league runs goals-only for this reason. E1–E3 are goals-only as always. Goalscorer development used 2025/26 player rows; that is a
  different model and doesn't bear on these settings.

**Measure and pass rule.**
- **Primary:** the pooled per-match difference in 1X2 log loss, today's default minus the
  candidate, over every 2025/26 match both predict. 95% range from 2,000 bootstrap draws
  resampling matches, seed 0. **Pass: the range's lower end above 0.**
- **Descriptive:**
  - per league;
  - E1–E3 together;
  - both models against Pinnacle's fair early and close on the matches football-data prices,
    with coverage per league (2025/26 is only about half priced in some leagues).

**Multiple testing.**
- The programme has logged 545 configurations in development: phase 1 72, phase 2 12, phase 3
  373 + P 48 + R2 40.
- Development only chose. The judged read tests one pre-specified hypothesis (the ridge),
  at 95%.

**What a pass would mean for live.**
- Moneyline adds the per-league ridge to the live fit (`DixonColes(ridge=)` already exists).
- The Lean blends are refitted (`fit-match-blends`), and the backtests re-run.
- The owner decides whether it goes live.
- A pass is about prediction accuracy (log loss), not profit. The ceiling analysis shows the
  model's gap to the close is information, so a better-calibrated model is unlikely on its own to
  make Lean profitable.

**A fail** changes nothing, and the settings stay as they are.

**Block P's development result** (`tuning.yml` `phase=grid-rho` run 42464660129, attempt 4 after
uv download outages; 48 configurations, all eight leagues):
- **Pooled gain:** −0.00002 (−0.00043 to +0.00042). **Fails.**
- **Per league:** E0 +0.0006, E1 +0.0002, E2 +0.0005, E3 +0.0002, F1 +0.0003, D1 −0.0005,
  I1 −0.0008, SP1 −0.0011. Every range includes 0.
- **The choices waver** between fixed 0 and the penalties, and E0 picks ρ = 0 every season.
- **Reading:** the 0-0 over-prediction stage 1 found is real but costs too little log loss for
  shrinking ρ to help out of sample. ρ stays as it is, and the named candidate is closed.

**Run.** `tuning.yml` `phase=judged` (`lab/tuning_judged.py`: per league the ridge chosen on
2017/18–2023/24, then default vs candidate over 2025/26, weekly refits; a pool job gives the
verdict). Run once, from team/model-tuning after the PR that holds this frozen text is open.

### Result: PASS (run 42467772606, read once)

`tuning.yml` `phase=judged` run 42467772606. In attempt 1, D1's job failed at the uv download
(the GitHub 504 outage) before any code ran, and the pool then ran on seven leagues; that pool
was not the frozen read and was not read. "Re-run failed jobs" ran D1 on the same commit
(9db60d88), and attempt 2's pool, with all eight leagues, is the read.

**Primary:** 3,284 matches. Default 1.02344, candidate 1.02066, gain **+0.00278 (+0.00040 to
+0.00532)**. The lower end is above 0, so it **passes**.

**The ridge chosen per league on 2017/18–2023/24, and its 2025/26 gain (descriptive):**

| League | Ridge | Gain | 95% range | Priced |
| --- | --- | --- | --- | --- |
| E0 | 0 (default) | 0 | – | 198 of 368 |
| SP1 | 0 (default) | 0 | – | 170 of 362 |
| I1 | 0 (default) | 0 | – | 186 of 368 |
| D1 | 3 | −0.00234 | −0.00661 to +0.00217 | 143 of 300 |
| F1 | 1 | −0.00029 | −0.00197 to +0.00144 | 147 of 300 |
| E1 | 10 | +0.00496 | −0.00107 to +0.01128 | 259 of 540 |
| E2 | 3 | +0.00976 | +0.00181 to +0.01899 | 135 of 522 |
| E3 | 10 | +0.00408 | −0.00588 to +0.01536 | 139 of 524 |

- **E1–E3 together:** 1,586 matches, +0.00625 (+0.00181 to +0.01132).
- **The gain is the goals-only leagues'.** In the five xG leagues the ridge is 0 in three. It is
  slightly worse in D1 and F1, with both ranges including 0, as in development.
- **Against Pinnacle, on the 1,377 matches priced at the close:**
  - Default 1.0204, candidate 1.0119; Pinnacle early 0.9955, close 0.9961.
  - In E1–E3 (533 priced): default 1.0882, candidate 1.0654, close 1.0513.
  - The ridge closes about a third of the model's gap to the price overall, and about 60% of it
    in the lower leagues. The model is still behind Pinnacle everywhere.

**What happens next** (as frozen above):
- Moneyline can add the per-league ridge to the live fit: E1 10, E2 3, E3 10, D1 3, F1 1, E0, SP1
  and I1 0. Setting D1 and F1 to 0 would also be defensible, since their development gains were
  tiny and both 2025/26 gains are negative; but the judged candidate is the rule as frozen, so
  any change is the owner's call.
- The owner decides whether it goes live. If it does, the Lean blends are refitted and the
  backtests re-run.
- This is a log-loss result, not a profit result.

## Market-move factor model (owner via the lead, 8 Nov; FROZEN 2026-11-08, before any code or fit)

**Question.** Pinnacle's price moves between the early quote and the close. Can any part of
that move be predicted at decision time? If it can, betting the predicted direction at the
early price earns positive CLV by construction. Two earlier results point here:
- **The ceiling analysis** (phase 2 above) put most of the gap in what the close knows and the
  early price doesn't: +12.9 CLV points.
- **LASSO on the market residual** asked whether factors predict the *result* beyond the early
  price. They don't (−0.00010, −0.00055 to +0.00037). This asks a different question: what
  explains the *move*?

**What is new, and what isn't.**
- **Free signals (6 Oct, `docs/edge.md` round 2)** already regressed the move on single signals,
  mostly in the Premier League.
  - Out-of-sample R² was −0.6% to +1.6%. Every bet test had negative CLV.
  - The best, soft books vs Pinnacle at football-data's early price, had R² +1.6% and CLV −2.5%.
- **The residual map** found nothing.
- **New here:**
  - the target is the move, modelled jointly on many frozen factor groups in eight leagues;
  - a cross-book group at a *timed* look: every book in the bought ten-book history (US books
    included) against Pinnacle at kickoff − 48 h.
- The football-data cross-book factor (b-fd below) repeats the 6 Oct signal, inside the joint
  model. It is not new evidence on its own.
- The expected result is a small R² and negative CLV. This write-up will say so if that's what
  comes out.

**Target.** Per match and outcome k (home, draw, away): m_k = log(c_k / e_k), where e and c are
Pinnacle's Shin-fair early and closing chances. Also reported in points of probability, c_k − e_k.
Two designs differ only in what "early" is:

- **Design A, football-data's early price.**
  - Leagues: all eight (E0, SP1, D1, I1, F1, E1, E2, E3).
  - Early = football-data's Pinnacle PSH/PSD/PSA; close = PSCH/PSCD/PSCA.
  - Training rows from 2017/18; scored out of sample 2019/20–2023/24.
  - football-data collects the early prices on the Friday (weekend games) or Tuesday (midweek)
    before kickoff. Its other books' early columns are taken at the same moment.
- **Design B, the ten-book 48 h look.**
  - Leagues: the eight leagues in the bought ten-book history (paid `odds-history-` cache,
    0 credits).
  - Early = Pinnacle's quote in the snapshot at kickoff − 48 h. Close = Pinnacle's quote in the
    close snapshot.
  - Each quote is updated at most 6 h before its snapshot (`dk_price_backtest.quote`, unchanged).
  - Training from 2020/21; scored out of sample 2021/22–2023/24.
  - Snapshot files requested on or after 2024-07-01 are never opened (filtered by file name).
  - football-data's early price is **not** used in design B: it may be taken after the 48 h
    look, which would be look-ahead. Every price feature in B comes from the 48 h snapshot.

**Rows.** One row per match with a full early and close 1X2 for its design. Results come from
football-data. `lab.harness.Holdout` from 2024-07-01 is checked on every loaded and scored row.

**Factor groups.** Frozen here. Each uses only information available at decision time.
Results-based factors use only matches kicked off before kickoff − 4 days. That is LASSO's
convention, and it is earlier than both designs' early price.

- **(a) LASSO's 13 groups, unchanged:** rest, europe, xg_luck, form_vs_market, newcomer,
  season_phase, model_gap, price_shape, motivation, congestion, last_match, red_card, sot_form.
  These are the 46 features of `lasso_residual.build_factors`. In design B, model_gap and
  price_shape are recomputed against Pinnacle's 48 h fair price instead of football-data's.
- **(b) Cross-book disagreement at the look.**
  - **b-fd (design A):** at football-data's early moment.
    - Per side, log(fair / Pinnacle fair) for Bet365 and for the market average (`Avg`).
    - Per side, log(Max odds / Pinnacle odds).
    - Per side, the sd of fair chances across the named books present (B365, BW, IW, WH, VC).
    - The count of those books.
    - Pinnacle's overround and the average's overround.
  - **b-10 (design B):** at the 48 h snapshot, over the books quoting with the same 6 h
    freshness.
    - Per side, the mean, the max and the sd of log(book fair / Pinnacle fair) over the
      non-Pinnacle books.
    - Per side, DraftKings' and FanDuel's own log ratio. Missing becomes 0 (the training mean
      after scaling) and is flagged by the count.
    - The count of non-Pinnacle books quoting.
    - Pinnacle's overround and the mean overround of the others.
- **(c) Market structure.**
  - The favourite is home (1/0), and the favourite's fair chance.
  - Long shots: the home side and the away side under 20% fair (two flags).
  - League (seven flags, E0 the base).
  - Midweek kickoff (Tuesday to Thursday).
  - Design A only: days from football-data's collection day to kickoff. The collection day is
    the previous Friday for Friday–Monday kickoffs and the previous Tuesday for Tuesday–Thursday
    kickoffs; football-data doesn't record the time. Design B's look is always 48 h.
- **(d) Team-news proxies at the look.**
  - Games in hand: the team's league matches played before kickoff − 4 days, minus the league's
    median at that day.
  - A cup or UEFA match within 4 days after kickoff. Fixtures are known in advance; this is a
    rotation risk.
  - Cup congestion before kickoff is already in (a)'s congestion group.
  - **Lineup rotation is dropped.** Its data is gone: Understat's per-match player files are lost
    for SP1, D1, I1 and F1. Rebuilding it from ESPN summaries would take about 16,000 requests.
  - **Confirmed lineups are out.** They arrive after the look, and they are Research lab's
    16 Nov study (told 8 Nov). Any use of that study's result is a later step with its own
    pre-registration.
- Nothing else is added. Groups: design A 13 + b-fd + c + d = 16; design B 13 + b-10 + c + d = 16.

**Model.**
- Two linear targets per match, m_home and m_away, each clipped to ±0.5 for fitting. The draw's
  prediction is derived: ĉ_k = e_k·exp(m̂_k) for home and away, ĉ_draw = 1 − ĉ_home − ĉ_away
  (clipped to at least 0.01), m̂_draw = log(ĉ_draw / e_draw).
- Features are standardised on each refit's training rows; missing values become 0 (LASSO's
  `Scaler`).
- **Primary estimator: group lasso.**
  - Squared loss over both targets.
  - Penalty λ·Σ_g √(2·|g|)·‖B_g‖₂, where B_g holds group g's coefficients for both targets.
  - Unpenalised intercepts; fitted by FISTA in numpy.
  - λ path: 20 values from λ_max down to 10⁻³·λ_max. λ is chosen as in LASSO: fit on the window
    before its last 365 days, score squared error on those days, then refit the whole window at
    the chosen λ.
  - *Amended 8 Nov, before any code ran:* design B's first blocks have only 2020/21 before
    them, so nothing precedes the 365-day cut. When fewer than 1,000 training rows precede the
    cut, the validation uses the last third of the window's rows by kickoff instead. This
    applies to both designs and to the ridge baseline.
  - *Implementation note:* before 2019/20, football-data's aggregate columns are Betbrain's
    (`BbAv*`, `BbMx*`). b-fd's average and maximum use them for 2017/18–2018/19 training rows.
    Only 2019/20 onward is scored.
- **Beside it, descriptive: a ridge baseline** with the same validation. α is chosen from
  {0.1, 1, 10, 100, 1,000, 10,000} × the number of rows / 1,000.
- **Walk-forward:** 28-day blocks of decision days (kickoff − 4 days). Each block's fit uses
  only matches kicked off before the block's first decision day; their closes are known then.

**Measures.**
- **Out-of-sample R², the judged measure.** On the clipped targets, home and away together:
  1 − Σ(m − m̂)² / Σ(m − m̄)², where m̄ is each block's training-window mean (the no-factor
  forecast). Its range resamples matches (2,000 draws, seed 0, ratio of resampled sums).
  Also reported, descriptive:
  - R² on the unclipped targets;
  - R² per league and per season;
  - the mean move in points;
  - the mean realised move on sides in the top decile of the predicted move.
- **R² per group, descriptive:** a ridge fit on that group alone (plus intercept), same walk.
  Also how often the group lasso keeps each group.
- **Decision rule.**
  - At the early price, each outcome's predicted CLV = early odds_k × ĉ_k − 1.
  - Bet the outcome with the largest predicted CLV if it is at least **T = 0.01**: one bet per
    match, $1.
  - The predicted move must cover Pinnacle's margin, so this rule may bet rarely.
  - CLV = early odds × Pinnacle's Shin-fair close − 1. ROI from the result, descriptive.
  - Descriptive beside it: T = 0 and T = 0.02. In design B, also the same picks entered at the
    best of the ten books at the look (`tuning_ceiling.best_at_look`).

**Pass rule.** Two designs are tested, so each design's ranges are 97.5% (Bonferroni over 2).
A design passes only if all three hold, for the group lasso:
1. the R² range is above 0;
2. the rule (T = 0.01) has at least 300 bets;
3. the rule's CLV range is above 0.

95% ranges are shown too. If either design passes, the lead is asked before 2024/25 is opened
for a single judged read. If neither passes, the study closes and 2024/25 isn't spent. The ridge
baseline, the per-group fits and the descriptive thresholds can't make a design pass.

**Run.** One development run: `odds-check.yml` `task=market-moves`, 0 credits, no key. It restores
the paid `odds-history-` cache with the archive fallback and fetches no snapshots. Intermediate
snapshots between the look and the close are not needed and will not be bought.

The code (`lab/market_moves.py`) is written after this section is committed, and the run is read
once.

### Result: fail; the move is partly predictable but not past the margin (run 42538752719, read once)

`odds-check.yml` `task=market-moves`, run 42538752719, code 98261495, 0 credits, no key.

- **Data.**
  - The paid `odds-history-` cache was restored; nothing was bought.
  - Design A: 23,880 rows, of which 16,928 matches were scored, 2019/20–2023/24.
  - Design B: 12,659 matches with Pinnacle at both the look and the close in the bought history,
    of which 10,176 were scored, 2021/22–2023/24. Coverage per league ran 72% (F1, E3) to 100% (D1).
  - The UEFA results (4,828 events) and every domestic cup-season loaded completely.
  - Six of design B's 34 refits used the amended last-third validation.
- **The move.**
  - Home sd 0.084–0.086, draw 0.056–0.059, away 0.105 in log terms.
  - The mean absolute move is about 2.3 points (home), 1.0 (draw) and 2.1 (away).
  - The draw drifts up on average (+0.6% to +1.0%); home and away drift down.
  - Under 0.2% of moves were clipped at ±0.5.

| | Design A (football-data early) | Design B (ten-book 48 h look) |
| --- | --- | --- |
| Out-of-sample R², group lasso (97.5% range) | **+1.91%** (+1.35% to +2.50%) | **+2.82%** (+2.16% to +3.44%) |
| R² unclipped / ridge baseline | +1.92% / +1.94% | +2.72% / +2.64% |
| Cross-book group alone (ridge) | +1.34% | +1.45% |
| Next best group alone | model_gap, price_shape +0.14% | market_structure +0.40%, last_match +0.34% |
| Top decile of predicted moves: predicted / realised | +4.3% / **+1.9%** (+0.49 points) | +5.0% / **+2.3%** (+0.60 points) |
| Rule T = 0.01: bets (draws) | 1,006 (871) | 813 (774) |
| Rule CLV vs Pinnacle's close (97.5% range) | **−1.59%** (−2.08% to −1.06%) | **−1.29%** (−1.83% to −0.76%) |
| Rule ROI (95% range) | −2.5% (−12.6% to +8.5%) | −7.9% (−20.9% to +4.3%) |
| Descriptive: T = 0 / T = 0.02 CLV | −1.47% / −1.55% | −1.25% / −1.68% |
| Descriptive: same picks at the best of the ten books | – | −0.67% (−1.29% to +0.03%) |
| Verdict | R² yes, ≥ 300 bets yes, CLV **no** → fail | R² yes, ≥ 300 bets yes, CLV **no** → fail |

- **Per league** (R², 95% range):
  - Design A: D1 +3.3%, E0 +2.0%, E1 +0.2%, E2 +1.2%, E3 +0.2%, F1 +2.1%, I1 +3.2%, SP1 +3.4%.
    E1's and E3's ranges include 0.
  - Design B: D1 +2.8%, E0 +4.0%, E1 +1.9%, E2 +2.3%, E3 +3.2%, F1 +0.7%, I1 +3.0%, SP1 +5.0%.
    D1's and F1's ranges include 0.
  - Every season is above 0 except design A's 2021/22 (+0.5%, −0.3% to +1.3%).
  - The rule's CLV is below 0 in every league in both designs.
- **What the group lasso kept.** The cross-book group was kept in 100% (A) and 97% (B) of refits.
  Most other groups were kept often too, but none explains more than 0.4% alone.

**What this means.**
1. **The move is partly predictable at the look, unlike the result (LASSO).** About 2–3% of its
   variance is out-of-sample predictable, and the range is well above 0 in both designs. Almost
   all of it is cross-book disagreement: when the other books rate a side higher than Pinnacle
   does, Pinnacle's close moves toward them. This repeats the 6 Oct free-signals finding (+1.6% in
   the Premier League) in eight leagues and at the bought 48 h look. It is real and steady, but
   small.
2. **It doesn't pay at Pinnacle's price.**
   - The top decile of predicted moves moved +1.9% to +2.3%, about half the prediction.
   - Pinnacle's margin on a side is about 2.5–3%, so the predicted move doesn't cover it.
   - The rule's CLV is −1.3% to −1.6%, with its range below 0. That is better than a random side
     at Pinnacle early (−3.6%, `docs/edge.md`), and still a loss.
3. **The rule bet almost only draws** (87% in A, 95% in B):
   - The draw is derived as 1 − home − away, so small home and away predictions add up there.
   - The draw also drifts up on average, which the training mean already carries.
   - Its predicted CLV (+2.5% to +2.8%) overstated the realised −1.3% to −1.6%.
   - This is recorded as it ran: the judged read is done and is not re-run with a different draw
     treatment.
4. **Line shopping comes closest:** −0.67% (−1.29% to +0.03%), descriptive only. Entering the same
   picks at the best of the ten books at the look nearly closes the gap. This agrees with the
   ceiling analysis (best of four books at 48 h: +1.0 points) and with the live "Line shop vs
   Pinnacle" track, which already tests a model-free version of this, pre-registered.
   - Any further test needs its own pre-registration: the move model's picks entered at the best
     book. It would use the bought history's unused season, 2024/25 (locked), so it needs the
     owner's approval first.

**Verdict:** fail in both designs, on the CLV condition. The study closes. 2024/25 is not spent and
nothing live changes.

## Late team news (Research lab, 16 Nov 2026; lead's brief; 30 Nov: untestable at a 15-min cadence and DraftKings' prices)

**Question** (the owner's of 8 Oct; the tuning ceiling's one open lead): do team-news events
arrive before DraftKings' price moves, how fast does DraftKings react compared with Pinnacle,
and does betting DraftKings' price after the news, before it moves, beat the close?

**Step 1: counts only** (16 Nov; data-log `team_news/` and the every-book log
`odds_log/<code>_books_*.jsonl`; no close, CLV or result read; 0 credits):
- 468 matches have a `first_confirmed_at`. 278 have no every-book rows: that log started on
  28 Oct.
- A match is usable when Pinnacle and DraftKings have a quote downloaded before the XI was
  first seen and another downloaded after it, before kickoff. Each publish run downloads its
  odds before it checks ESPN, so the rows logged in the run that first sees the XI were
  downloaded before the news. Counted by download time, **89 matches** are usable (190 by
  log time).
- We see the XI late: the median `first_confirmed_at` is **29 min before kickoff** (10th–90th
  percentile 14–44 min), while lineups are public about an hour before. That is ESPN's step
  running at the publish cadence.
- After the XI there is usually **one** logged moment before kickoff (median 1, 90th
  percentile 2), normally the −15 close run.
- At entry prices only: in 41 of the 89 matches Pinnacle's fair price moved at least 1 point
  after the XI. In 12 of them DraftKings' quote on that side was unmoved and under 15 min
  old: about 12 candidate bets in 19 days.

**Why it isn't testable yet.** The lag from the XI to a book's first move can't be measured
below about 15 min. The entry moment is nearly always Pinnacle's last pre-kickoff quote
itself, so a rule's CLV would only be the DraftKings vs Pinnacle gap at the close (a line
shop, which the live "Line shop vs Pinnacle" track already tests), not a news effect.

**Next.** Moneyline's lineup-window publish runs at kickoff −75, −60 and −45 min in each
cluster went live on 16 Nov (PR #253). The −30 run came back with the close-snapshot fix (PR
#254); in E0, SP1, D1, I1 and F1 the −25 goalscorer run stands in for it. About two weeks later (around 30 Nov),
Research takes these counts again on the log from 16 Nov. It
then pre-registers the rule here before any CLV is read, and Model evaluation reviews it first:
- entry at the first logged moment after the XI;
- the close at the −15 run;
- a minimum number of bets set from those counts.

**Step 1 again: counts on the denser log (30 Nov; counts only, no close, CLV or result read; 0
credits).** Code `lab/late_news.py` (CLI `python -m soccer_stats.lab.late_news --log-dir
<data-log> --since --until`, log line `LATE_NEWS_COUNTS_JSON`), run on data-log as of 30 Nov
11:53 UTC. Window: kickoffs after the lineup runs went live (16 Nov 13:10 UTC, PRs #253 and
#254) up to 30 Nov 11:00. The international break leaves 20–29 Nov: 10 match days.

Model evaluation's flags of 26 Nov are applied:
- An entry moment must be after the XI and more than 18 min before kickoff, so the −15 close run
  is never an entry. A match whose only post-XI moment is the close run is not usable.
- Timing is counted in run steps.
- The entry prices are set beside the prices at the last moment before the XI, which is the
  control for disagreement between the books that was already there.

Two definitions:
- The XI time is the earlier of the two teams' `first_confirmed_at`; both were always seen in the
  same run.
- A moment is one download with a Pinnacle and a DraftKings row. The every-book log writes every
  book on every refresh, so unchanged prices are moments too.

| | 28 Oct–16 Nov (old cadence) | 20–29 Nov (lineup runs) |
| --- | --- | --- |
| Matches with an XI / with every-book rows | 199 / 190 | 201 / 194 |
| Usable (a moment before the XI and an entry moment) | 16 | **139** |
| XI first seen, min before kickoff (10th / 50th / 90th) | 14 / 29 / 45 | 24 / **44** / 59 |
| Entry moments per match (0 / 1 / 2) | 174 / 15 / 1 | 55 / 135 / 4 |

- **Usable by league:** E0 18, SP1 15, D1 15, I1 8, F1 13, E1 16, E2 20, E3 22, UCL 12.
- **The entry.** The lag from the XI to the entry moment is 15 / 20 / 30 min (10th / 50th / 90th
  percentile). The entry is 24 / 24 / 29 min before kickoff, usually the −25 goalscorer run or
  the −30 lineup run. There is still only one moment between the XI and the close.
- **Run-to-run changes,** in the last 120 min, with a median step of about 20 min. Each book's
  quote changed:

| | Pinnacle | DraftKings |
| --- | --- | --- |
| Steps before the XI (471) | 65% | 30% |
| The step across the XI (172) | 91% | 56% |
| Steps after it (37) | 87% | 60% |

  DraftKings reacts to the news within one run step about half the time.
- **At the entry prices, on 139 usable matches (417 sides).**
  - Pinnacle's fair price moved at least 1 point on 49 matches.
  - DraftKings' quote had changed on 78.
  - Pinnacle moved at least 1 point while DraftKings was unchanged on 11 matches (9 sides moved
    toward).
  - **DraftKings' price was never at or above Pinnacle's fair price after the XI.** Over all 417
    sides, DraftKings' price × Pinnacle's fair − 1 is at most −0.5%, median −5.8%. On the 9 sides
    where Pinnacle moved toward and DraftKings stood still, it is at most −0.5%, median −3.3%. So
    the rule "bet DraftKings after the news while it lags Pinnacle, at a gap ≥ T" opens **0 bets at
    T = 0, 1% or 2%**.
  - **The best of DraftKings, FanDuel, BetMGM and BetRivers** clears Pinnacle's fair price by
    ≥ 2% on 4 matches at the entry, against 6 at the last moment before the XI (≥ 1%: 6 and 6).
    The news doesn't open these gaps. They are the line shop's, which the live "Line shop vs
    Pinnacle" track already tests at every moment.

**Recommendation (Model evaluation agreed, 30 Nov): no rule is pre-registered, and the late-news
lead closes as untestable at a 15-min cadence and DraftKings' prices** (kickoffs 20–29 Nov, 139
of 194 matches usable, 16 at the old cadence). This is not a finding of "no news effect". The
entry comes a median 20 min after the XI, and by then DraftKings has changed on 56% of steps. Any
window in which DraftKings is stale would sit in the first few minutes after the XI, which this
log can't see. Only a finer cadence around lineup time, which costs credits, could test that. It
would need costing first and is the lead's or the owner's call; it isn't recommended, since
DraftKings' margin is larger than every gap seen here.

The denser log answers the timing questions:
- the XI is seen about 44 min out;
- Pinnacle moves across the news step 91% of the time, DraftKings 56%;
- DraftKings' lag is real but smaller than its margin. Where it hasn't moved yet, its price is
  still about 3% under Pinnacle's fair price.

A rule needs DraftKings above the fair price, and that happened 0 times in 139 matches.

Model evaluation's power calculation (sd of CLV about 9% from the DraftKings replay, 881 Lean
bets, CLV range −6.4% to −5.2%; a 2-point edge at 80% power needs about 160 bets) can't be met
at 0 bets in 10 days. Nothing live changes.

If the owner wants it kept open, the only design with a sample is descriptive, with no bet:
does DraftKings' next step follow Pinnacle's post-XI move? It would report the share of
Pinnacle's move DraftKings matches by the next step and the share of sides moving the same way,
bootstrapped by kickoff cluster, with no CLV or result read. It isn't a betting test, so it needs
no pre-registration.

## An xG fallback without Understat (owner via the lead, 26 Nov; FROZEN before any code or fit)

**Why.** Understat has been down since 2 Nov 2026 (CLAUDE.md "Understat outage"); a GitHub issue of
24 Nov still reports it failing. Since then E0, SP1, D1, I1 and F1 run goals-only for every new
match. This measures two things:
- how much the outage costs the live match model;
- whether a free proxy built from football-data's shots can stand in for xG.

Football-data publishes shots for every live league, E1–E3 included, so a proxy could also help the
three goals-only leagues. Development only: 2019/20–2023/24 scored, 2024/25 locked
(`lab.harness.Holdout`), 0 credits, no key, no live change.

**The model.** The live match model, unchanged: `dashboard.match_model(league, xg_weight)`, with
the league's ratings ridge (`leagues.MATCH_RIDGE`). It runs through `backtest.walk_forward` from
2019-07-01, as `cli._early_preds` does for the match backtests. Training rows start from 2017/18.
The only difference between the three forms is the `home_xg`/`away_xg` columns the model is given,
and its xG weight:

- **(a) Understat xG as today.** `xg.with_xg` on the `xg-good-` files (the Wayback seasons
  included), weight 0.7 (`publish.XG_WEIGHT`).
  - I1 2022/23 has no xG, so its matches fall back to goals inside the model, as in every backtest.
  - In E1, E2 and E3 there is no Understat, so (a) is the goals-only model, identical to (b).
- **(b) Goals only.** Weight 0.
- **(c) A shots proxy.** Weight 0.7. Each team's proxy goals in a match = α·HST + β·(HS − HST):
  shots on target and the other shots, from football-data's own files.
  - α and β are fitted per league by least squares, without an intercept, of the team's goals on
    those two columns. The fit uses 2017/18–2018/19 only, the training seasons before anything is
    scored. They are then frozen.
  - The proxy uses only the match's own shot counts, as xG uses the match's own shots, so there is
    no look-ahead: the model is fitted on earlier matches only.
  - A match without HS uses α' · HST, with α' fitted the same way on HST alone. A match without
    HST has no proxy, and the model falls back to goals.
  - *Amended 26 Nov, before any result was scored or read:* α and β are fitted by non-negative
    least squares (`scipy.optimize.nnls`). In the first run (45778868864, rerun 45779212063 with
    diagnostics) the plain fit gave E0 a negative β, so a team with few shots on target and many
    other shots got a proxy below 0 (minimum −0.20). The model can't fit negative goals, and every
    fit stopped ("ABNORMAL") before any league was scored. A negative weight on shots also
    makes no sense as an xG idea. Where β would be negative it is 0, and the proxy is α·HST.
- **Descriptive beside them: (c-sot).** The proxy from shots on target alone (α' · HST), weight 0.7.

**Rows.** Every match each form predicts. The three forms are compared on the same rows: matches
all of them predict, keyed on league, season, home and away. Results come from football-data.

**Measures.**
1. **Model log loss (1X2).** The paired per-match differences (b) − (a), (c) − (a) and (c) − (b),
   each with a 95% range over 2,000 match-resampled draws (seed 0).
   - Pooled over the five Understat leagues: the headline.
   - Per league and per season.
   - In E1–E3, (c) − (b) alone, since (a) = (b) there.
2. **The blend.** For each form, `lean_backtest.walk_forward` gives the blend `pb_*`: refits every
   28 days on Pinnacle's close beside that form's walk-forward chances. Blend log loss uses the same
   paired differences on matches all three forms' blends score, in the seasons the Lean backtest
   includes (`lean_backtest.coverage`: early and close prices both on ≥ 90% of matches).
3. **Lean's picks.** For each form, `lean_backtest.bets` (the 1σ rule at Pinnacle's early price,
   $1, all odds), reported:
   - bets, CLV against Pinnacle's fair close and ROI, each with 95% ranges;
   - the share of picks the same as (a)'s on the same matches;
   - pooled and per league.
4. **Recovery share.** The part of xG's gain the proxy recovers: R = (LL_b − LL_c) / (LL_b − LL_a),
   on the model's mean log loss, pooled over the five Understat leagues. Its 95% range is the
   ratio of resampled means. It is shown only when LL_b − LL_a's range is above 0: there is
   nothing to recover if xG adds nothing.

**What would make (c) a proposal.** The switch-on rule is "use the proxy for matches after the last
good Understat file". It goes to the owner as a pre-registered proposal only if both hold, pooled
over the five Understat leagues:
1. the blend's (c) − (b) log-loss range is below 0 (the proxy improves on goals-only where it
   would be used);
2. R's point estimate is at least 0.5 (it recovers most of xG's gain on the model).

For E1–E3, the proxy is proposed separately, and only if their pooled blend (c) − (b) range is
below 0.

Nothing here is a betting test. Lean's CLV is descriptive. A proposal changes nothing live until the
owner approves it and it ships as its own change.

**Run.** `tuning.yml` `phase=xg-fallback`: a job per league, then a pool job. It restores
`raw-data-` and `xg-good-` with the archive fallback, uses no key, and is read once. The code
(`lab/xg_fallback.py`) is written after this section is committed.

### Result: the outage costs the raw model, not the blend; the shots proxy recovers little (run 45783076386, read once)

`tuning.yml` `phase=xg-fallback`, run 45783076386, code 8bd7d99b (the non-negative amendment above),
0 credits. Runs 45778868864 and 45779212063 stopped at their first failing fit, before anything was
scored, and nothing from them was read.

- **The proxy.** With weights held at 0 or above, β (the other shots) came out 0 in every league.
  The proxy is shots on target alone: α from 0.270 (I1) to 0.319 (D1) goals per shot on target. So
  (c) and (c-sot) are the same model (they differ only in rounding). Shots and shots on target were
  present for every scored match. xG was present for every match except I1 2022/23 (none) and a
  handful in F1 2017/18 and I1 2023/24.

| Pooled, five Understat leagues | Model (8,671 matches) | Blend (7,023 matches) |
| --- | --- | --- |
| Log loss (a) Understat xG | 0.98680 | 0.97507 |
| (b) goals only − (a): the outage's cost | **+0.0060** (+0.0036 to +0.0084) | **+0.00005** (−0.00041 to +0.00054) |
| (c) proxy − (a) | +0.0053 (+0.0033 to +0.0072) | −0.00001 (−0.00053 to +0.00051) |
| (c) proxy − (b) goals only | −0.0007 (−0.0035 to +0.0023) | −0.00007 (−0.00050 to +0.00038) |
| Recovery share R | **0.12** (−0.54 to +0.48) | not shown: xG's gain on the blend isn't above 0 |

- **Per league** (model, (b) − (a); (c) − (b)):
  - E0 +0.0074 (+0.0016 to +0.0131); −0.0050 (−0.0115 to +0.0014). E0's R is 0.68, the one league
    where the proxy gets most of the way.
  - SP1 +0.0092 (+0.0037 to +0.0144); −0.0006.
  - D1 +0.0051 (+0.0004 to +0.0100); +0.0010.
  - F1 +0.0049 (−0.0006 to +0.0104); +0.0013.
  - I1 +0.0031 (−0.0010 to +0.0072); +0.0001.
  - Per season, xG's gain on the model is above 0 in four of five seasons. The proxy beats goals
    only in three, never with a range below 0.
- **E1–E3 (no Understat).** Proxy minus goals only:
  - model +0.0008 (−0.0014 to +0.0031), with E2 +0.0031 the worst;
  - blend −0.0004 (−0.0011 to +0.0004).
- **Lean's picks** (all odds, Pinnacle's early price, $1):

| | Understat leagues: bets / CLV (95%) / ROI | E1–E3: bets / CLV / ROI |
| --- | --- | --- |
| (a) Understat xG | 1,385 / −2.44% (−2.88 to −2.02) / −0.8% | = (b) |
| (b) goals only | 1,258 / −2.54% (−2.98 to −2.10) / −2.4% | 1,172 / −3.67% (−4.13 to −3.20) / +2.4% |
| (c) proxy | 1,324 / −2.58% (−3.00 to −2.16) / +1.6% | 1,190 / −3.87% (−4.35 to −3.38) / +0.7% |

  - Of (a)'s 1,385 picks, (b) made the same pick on 957 matches and (c) on 969, the same side every
    time. The rest differ by which matches pass the 1σ cut.
  - Every CLV range is below 0, and the forms overlap.

**Verdict and what it means.**
1. **The outage's cost.** Goals-only is clearly worse for the raw model (+0.0060 log loss, range
   above 0, in every Understat league).
2. **It barely reaches the live strategy.** The blend leans on the price, and xG's gain there is
   +0.00005 (−0.00041 to +0.00054). Lean's CLV moves from −2.44% to −2.54%, within the ranges. The
   outage costs the live Lean track about 0.1 CLV points, not measurably more.
3. **The shots proxy does not stand in for xG.** It recovers about 12% of xG's gain on the model
   (−54% to +48%). Its blend gain over goals only is not above 0. In E1–E3 it doesn't help either.
   Off-target shots add nothing: their weight was 0 in every league.
4. **Proposal: none.** Both pre-registered conditions fail, in both groups. The switch-on rule ("use
   the proxy after the last good Understat file") is not proposed. Nothing live changes.
   - When Understat returns, `odds-check.yml` `task=understat-backfill` restores xG as planned.
