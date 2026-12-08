# Totals markets: corners, goal lines and team totals (round 8, second task)

The owner asked on 8 Oct about three two-sided totals markets:
- **A. corners**;
- **B. total goals at every line** (0.5–5.5, not just 2.5);
- **C. each team's own goal total.**

Research only: 0 credits, no key passed, nothing live changes. A ≤40-credit live probe of
which books price these markets is a separate decision for the owner. This work spends
nothing.

## Pre-registration (2026-10-09, before any data was loaded)

**Leagues and seasons.**
- Leagues: E0, SP1, D1, I1, F1 (with xG) and E1 (goals only).
- Every model is fitted only on earlier matches. Scored seasons are 2017/18–2024/25;
  earlier seasons train only.
- 2025/26 is dropped before anything is computed. It is the lab's locked season, and its
  prices are thin.

**Questions, per market and line.**
1. Is the model well calibrated?
2. Does it beat a simple baseline?
3. Where prices exist, does it add anything to them?

### A. Corners (a new count model)

- **Data:** football-data's HC/AC (corners), HS/AS (shots) and FTHG/FTAG.
- **Features,** all from the team's earlier league matches (the last 10, across seasons,
  at least 3 needed):
  - each side's corners for and against, and shots for and against, each as a log ratio
    to the league average over the 365 days before;
  - the match model's expected goals for each side, from the Dixon-Coles walk-forward:
    log supremacy and log total (game state and opponent strength).
- **Model** (primary): independent NB2 regressions for home corners and away corners
  (`models.player_counts.NBRegression`). The distribution of the total is their
  convolution.
  - Refitted every 28 days on the 730 days before (`lab.harness.walk_forward`).
  - Needs at least 1,000 earlier matches.
- **Bivariate check** (descriptive, not a test):
  - the correlation of the home and away Pearson residuals;
  - log loss of the total under independence vs a single NB2 fitted directly on total
    corners with the same features.
- **Baseline:** NB2 on total corners with the league's mean and dispersion over the 730
  days before (no team information).
- **Lines:** 8.5, 9.5, 10.5, 11.5.
- **Prices:** every football-data column name across the six leagues and nine seasons is
  scanned for a corner price, to confirm there are none (expected).

### B. Goal totals at 0.5–5.5

- **Model:** the existing Dixon-Coles walk-forward score matrix, unchanged:
  `backtest.walk_forward`, weekly refits, xG weight 0.7 (goals only for E1).
  P(over) = the matrix's mass above the line.
- **Baseline:** the league's over rate at that line over the 365 days before the match.
- **At 2.5 only:** Pinnacle's early and closing over/under prices (football-data
  P>2.5/P<2.5 and PC>2.5/PC<2.5), made margin-free with Shin's method, in seasons where
  both cover at least 90% of matches. Through `lab.metrics.evaluate`:
  - market = Pinnacle early, CLV vs the fair close;
  - pass = `lab.metrics.passes` (blend-weight range > 0 and CLV range > 0).
- The other lines have no prices in football-data: calibration and baseline only.

### C. Team totals at 0.5, 1.5 and 2.5

- **Model:** the same matrix's row and column marginals.
- **Baseline:** the league's home (or away) over rate at that line over the 365 days
  before.
- No prices.

### Tests and family

1. **Beats the baseline** (one test per league × market-line).
   - The paired log-loss gain (baseline minus model) for over/under.
   - Pass: its range is above 0.
   - Market-lines per league: corners 4, goal totals 6, team totals 6 (3 lines × home and
     away), so 16 per league and 96 tests across six leagues.
2. **Pinnacle at 2.5:** 2 metrics × 6 leagues = 12 tests.
3. **Family:** 108 tests, so Bonferroni ranges are 1 − 0.05/108 = 99.954%.
   - Ranges resample whole matches, with 20,000 draws so the far tails are resolved.
4. **Calibration** is described, not tested.
   - Reported per market-line: predicted vs observed over rate with a 95% range
     (calibration in the large), the logistic recalibration slope with a 95% range, and a
     10-bin table.
   - A Bonferroni-wide range would make "calibrated" too easy to claim, so calibration
     uses 95%.
   - A line counts as well calibrated if both 95% ranges contain the ideal (observed −
     predicted = 0; slope = 1).

**Note added before any real run** (from the synthetic tests): two checks at 95% per
line flag about 1 perfectly calibrated line in 10 by chance. Across 96 market-lines,
about 10 flags are expected from chance alone. A market counts as miscalibrated only
if its flags are many, or if they point the same way (for example, every line
over-predicting).

### Reading the result, per market

- **Well calibrated:** the line's calibration in the large and its slope are both
  consistent with ideal.
- **Beats a simple baseline:** test 1 passes.
- **Where an edge could plausibly be:**
  - Only where the model is calibrated and beats the baseline, and is either priced
    softly or not priced at football-data at all. A model that beats a climatology
    baseline is not evidence that it beats a bookmaker.
  - Where no prices exist, the honest statement is "untested against any price".
  - At 2.5 against Pinnacle, the round-2 E0 result (model 0.6794, close 0.6755; CLV
    −2.9%) is the prior.

### Code

`src/soccer_stats/edge/totals.py`; `odds-check.yml` `task=totals` with `league`. Tests
include no look-ahead.

## Results (2026-10-09, `odds-check.yml task=totals`, 0 credits, no key)

Runs: E0 37863800450, SP1 37863803667, D1 37863806642, I1 37863809156, F1 37863811872,
E1 37863814409.
- Scored seasons are 2017/18–2024/25: 2,374–4,236 matches per league. Corners score from
  2017/18 (D1 from 2018/19), once 1,000 earlier matches exist.
- Gain ranges are 99.954% (108 tests). Calibration ranges are 95%.

**Corner prices.** None. Of 156–157 football-data columns per league, none is a corner
price. Corners are untested against any price.

### Does the model beat the simple baseline? (test 1, lines passing)

| League | Goal totals (of 6) | Team totals (of 6) | Corners (of 4) |
| --- | --- | --- | --- |
| E0 | 0 | 6 | 0 |
| SP1 | 3 (2.5, 4.5, 5.5) | 6 | 0 |
| D1 | 1 (3.5) | 6 | 0 |
| I1 | 0 | 6 | 0 |
| F1 | 2 (2.5, 3.5) | 6 | 0 |
| E1 | 0 | 0 | 0 |
| **All** | **6 of 36** | **30 of 36** | **0 of 24** |

- **Team totals** beat the league-rate baseline clearly. Log-loss gains are +0.02 to
  +0.06 per match, with every range above 0, in all five top leagues.
- **Goal totals:** the point gains are positive almost everywhere (+0.001 to +0.017),
  but only 6 of 36 ranges clear the Bonferroni bar.
- **Corners:** gains are −0.005 to +0.002 and no range clears 0.
- **E1** (goals only): no line beats the baseline in any market. Its goal-total log loss
  is worse than the baseline at 5 of 6 lines (all but 5.5).

### Is it well calibrated? (95%; about 1 line in 10 is flagged by chance)

| Market | Lines calibrated | Recalibration slope (1 = ideal) | Reading |
| --- | --- | --- | --- |
| Team totals, top 5 | 24 of 30 | 0.83–1.06, mostly 0.94–1.05 | **Well calibrated.** Six flags, mostly the 2.5 line over-predicted by 1–2.5 points (SP1, I1). |
| Goal totals, top 5 | 8 of 30 | 0.46–0.96, mostly 0.7–0.85 | **Over-confident.** Predictions spread too far: high totals too high, low totals too low. The average rate is close (within ±2 points). |
| Corners, top 5 | 0 of 20 | 0.14–0.75 | **Badly over-confident.** The features carry almost no signal for the total. |
| E1, every market | 0 of 16 | 0.25–0.69 | **Over-confident.** The goals-only model is too sharp for the Championship. |

### Corners: independent vs bivariate check (descriptive)

- The home and away residuals are negatively correlated in every league (−0.16 to
  −0.23). When one side wins more corners, the other wins fewer, so independent counts
  give the total too wide a spread.
- The direct NB on the total has a better count log loss than the independent
  convolution everywhere. It beats the league-average baseline only in E0, SP1 and I1, by
  0.002–0.003 a match. The independent model never beats the baseline.

### Goal totals at 2.5 against Pinnacle (test 2; 2019/20–2024/25, the seasons with prices)

| League | Matches | Log loss: model / early / close | Blend c (range) | 12% bets | CLV (range) | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 2,192 | 0.6783 / 0.6732 / 0.6730 | +0.02 (−0.44 to +0.48) | 294 | −3.0% (−4.7 to −1.5) | no |
| SP1 | 2,200 | 0.6780 / 0.6704 / 0.6688 | −0.03 (−0.43 to +0.33) | 416 | −4.1% (−5.3 to −3.0) | no |
| D1 | 1,727 | 0.6574 / 0.6511 / 0.6470 | −0.00 (−0.43 to +0.50) | 215 | −3.7% (−5.4 to −1.8) | no |
| I1 | 2,177 | 0.6828 / 0.6770 / 0.6749 | +0.02 (−0.41 to +0.42) | 321 | −3.0% (−4.5 to −1.5) | no |
| F1 | 1,954 | 0.6846 / 0.6769 / 0.6718 | −0.06 (−0.54 to +0.39) | 327 | −3.4% (−4.8 to −1.8) | no |
| E1 | 3,164 | 0.6957 / 0.6832 / 0.6824 | −0.05 (−0.36 to +0.28) | 857 | −3.7% (−4.4 to −3.1) | no |

The model trails Pinnacle's early price by 0.005–0.013 log loss and earns no blend weight.
The 12% rule's CLV range is below 0 everywhere. This repeats the round-2 E0 result (CLV
−2.9%) in six leagues.

## Verdict (totals), per market

- **A. Corners: no.**
  - The pre-registered model doesn't beat a league-average baseline at any line in any
    league, and it is badly over-confident.
  - Football-data has no corner prices, so there is nothing to test against.
  - No plausible edge from this model. Corners would need different information
    (playing styles, live game state), not a reworked version of these features.
- **B. Goal totals at 0.5–5.5: no.**
  - The model is directionally better than a league average but rarely significantly so,
    and its spread is over-confident at every line.
  - At 2.5, where prices exist, it loses to Pinnacle in all six leagues (CLV −3% to −4%).
  - Other lines have no prices in football-data, so they are untested against any book.
    The over-confidence and the 2.5 result make an edge at the other lines unlikely.
- **C. Team totals: well calibrated and beats a simple baseline in the top five leagues,
  but untested against any price.**
  - This is the only market where the model is both calibrated and clearly better than
    climatology.
  - That isn't evidence it beats a bookmaker. Team totals come from the same expected
    goals that lose to Pinnacle on 1X2 and on the 2.5 total, and books price them off
    those same sharp lines.
  - Any edge would have to come from a book pricing team totals more softly than its own
    match lines. Only the ≤40-credit live probe the lead proposed (awaiting the owner's approval) can tell: which books
    quote team totals on both sides, and at what margin. Worth that probe; not worth
    building anything before it.
- **E1:** the goals-only model is over-confident in every market. It shouldn't be shown
  for E1 totals without recalibration.
- Nothing passes; no handover; no live change.

## Live market probe (round 8, third task; owner-approved 9 Oct, hard cap 40 credits; written before any call)

**Question.** For each of the six leagues (E0, SP1, D1, I1, F1, E1): which bookmakers on
The Odds API quote these markets on both sides, at which lines, and at what margin?
- (a) team totals;
- (b) alternate goal totals;
- (c) corners totals.

BTTS and player shots on target are noted in passing.

**Budget.**
- Hard cap 40 credits, counted from `x-requests-last`.
- A call is skipped if its maximum cost would pass the cap, or would leave under 3,000
  credits on the shared key (`player_goal_odds.CappedBudget`).
- Cap 0 is a dry run: only the free events lists are fetched.
- The key goes only to this task. It is never printed.

**Method,** league by league in the order E0, SP1, D1, I1, F1, E1:
1. **Events list** (free). Take the soonest upcoming match; markets open nearer
   kickoff.
2. **Discovery.** `/events/{id}/markets` in all five regions lists the market keys each
   bookmaker offers. About 1 credit; the first call's real cost sets the estimate for the
   rest.
3. **One odds call.** `/events/{id}/odds` for the target keys discovery found, with a
   `bookmakers=` list of up to 10 books (10 books cost one region), so the cost is
   about one credit per market.
   - Target keys, in priority order: team totals (`team_totals`,
     `alternate_team_totals`), alternate goal totals (`alternate_totals`), any key with
     "corner", `btts`. Player shots on target are added in E0 only.
   - Each league gets an even share of the credits left. Lower-priority keys are
     dropped first.

**Outputs, per league and market** (no model, no bets):
- the books listing it;
- the books quoting both sides at the same line (and for team totals the same team);
- the lines;
- the margin per two-sided pair (1/over + 1/under − 1): median and range per book.

Also reported:
- every market key discovered;
- the credits spent and the balance before and after.

**Reading.**
- A two-sided market with a median margin of 5% or less is "close to fair": a model
  could be checked against it.
- 5–8% is soft but testable.
- Above 8%, or one-sided, isn't bettable at our level of accuracy. Player shots at
  FanDuel were over-only, and the goalscorer books listed no "No" price at all.
- Team totals are judged at the book with the lowest median margin.

**Code.** `edge/market_probe.py`; `odds-check.yml` `task=markets` with `cap`. The key is
passed only to this task, and cap 0 is a dry run.

### Results (2026-10-09 05:39 UTC; `odds-check.yml task=markets cap=40`, run 37889595473)

**Credits.** 39 of the 40-credit cap: 22,535 before, 22,496 after.
- Events lists: free.
- Discovery: 1 credit per league.
- Odds: 4–6 per league, one per market.
- The dry run before it (run 37889446400) spent 0.

**Matches probed** (the soonest in each league):
- E0: Arsenal v Leeds, 10 Oct.
- SP1: Málaga v Espanyol, 9 Oct.
- D1: Dortmund v Bremen, 9 Oct.
- I1: Genoa v Fiorentina, 10 Oct.
- F1: Lens v Lyon, 9 Oct.
- E1: West Ham v QPR, 9 Oct.

Discovery found 62–70 books per league. The top five leagues have about 75 market keys,
including team totals, alternate goal totals, corners (match, team, first half), cards,
BTTS and many player props. The Championship has 32 keys: no team totals and no player
props.

**Two deviations from the plan,** both found in the output:
- The corner keys counted as targets ahead of BTTS (the rule took every key containing
  "corner"). With a 6-credit share per league, BTTS and shots on target were priced only
  in the Championship. Discovery still says which books list them.
- In E0 the ten books chosen didn't include Pinnacle. Pinnacle lists alternate goal
  totals, corners and BTTS in every league, E0 included (the discovery bodies), so E0 has
  no Pinnacle price for goal totals or corners: the Pinnacle ranges below cover five
  leagues. It lists no goal team totals anywhere, so no team-total price is missing.
  (Corrected by the lead at merge; the PR said Pinnacle listed only corners.)

**Median two-sided margin per book** (1/over + 1/under − 1 at the same line; ranges
across books):

| Market | E0 | SP1 | D1 | I1 | F1 | E1 |
| --- | --- | --- | --- | --- | --- | --- |
| Team totals, alternate lines 0.5–5.5 | 10 books, 5.0–8.7% (Bovada 5.0, FanDuel 6.0, BetMGM 7.0) | 7 books, 5.9–8.7% (FanDuel 5.9) | 7, 6.5–9.3% (FanDuel 6.5) | 7, 6.4–9.9% (FanDuel 6.4, BetMGM 6.5) | 7, 6.3–9.7% (FanDuel 6.3, DraftKings 6.4) | none offered |
| Team totals, main line | FanDuel 6.3%, BetMGM 7.6% | 6.0%, 8.0% | 6.4%, 7.8% | 6.8%, 8.4% | 6.4%, 7.8% | none |
| Alternate goal totals 0.5–8.5 | 10 books, 4.0–6.7% (Pinnacle not asked) | Pinnacle 3.7%, others 5.0–6.5% | Pinnacle 4.8%, others 5.0–6.4% | Pinnacle 3.6%, others 4.7–8.8% | Pinnacle 3.7%, others 5.0–6.1% | Pinnacle 4.0%, UK books 6.1–10.0% |
| Corner totals (match) | 10 books, 6.6–9.6% (Pinnacle not asked) | Pinnacle 5.6%, others 7.0–9.8% | Pinnacle 6.0%, 7.0–9.4% | Pinnacle 5.6%, 7.6–9.7% | Pinnacle 6.2%, 8.0–10.1% | Pinnacle 5.4%, LeoVegas 8.8% |
| Corner team totals | 9 books, 6.6–11.1% | Pinnacle 6.9%, 7.0–11.1% | Pinnacle 6.9%, 7.5–11.2% | Pinnacle 7.0%, 7.5–11.1% | Pinnacle 6.6%, 8.2–11.1% | Pinnacle 5.8% |
| BTTS | listed by 32 books | 24 | 24 | 23 | 22 | 10 books priced: Pinnacle 4.5%, others 6.9–8.2% |
| Player shots on target (listed) | 7 books (FanDuel, Kambi books, William Hill) | 6 | 6 | 5 | 5 | none |

- **Every market here is quoted on both sides** at most books and lines. This is
  unlike player shots (FanDuel over-only) and the goalscorer market (no "No" price
  anywhere).
- **Betfair's exchanges** (AU, UK) show 0.7–1.2% on goal totals, but their prices are
  before commission (about 5% of winnings), so the real cost is higher.
- **Pinnacle quotes no goal team totals on this API** in any league, only corners. The
  team totals have no sharp reference price. The cheapest quotes are FanDuel's (5.9–6.8%
  median) and Bovada's in E0 (5.0%).
- Margins are medians over all lines a book quotes. Lines far from the middle carry more
  margin.

**Reading, as pre-registered.**
- **Team totals: soft but testable, not close to fair.**
  - The best book is 5.0% (Bovada, E0 only) and FanDuel is about 6% in every top league.
    That is roughly twice Pinnacle's margin on the match total.
  - The model was well calibrated on team totals and beat a league average. To be
    bettable it would also have to beat a ~6% margin, with no sharp price to tell how
    good the book's line is.
  - Testing that needs prices over time: the closing team-total line at FanDuel, logged
    like the DraftKings h2h log. A one-off probe can't show it.
- **Alternate goal totals:** close to fair at Pinnacle (3.6–4.8%) and soft elsewhere
  (5–7%). The model already loses to Pinnacle on the 2.5 line.
- **Corners:** soft everywhere (Pinnacle 5.4–6.2%, others 6.6–11%), and the corner
  model beats no baseline.
- **Championship:** no team totals and no player props on this API. Only goal totals,
  corners and BTTS.
- No live change. No further spend is proposed here; logging FanDuel's team totals would
  be a new owner decision.

## Cost of logging team totals live (round 9; estimate only, 0 credits, nothing switched on)

The owner asked on 9 Oct for an exact cost before deciding whether to log team-total
prices, so the model's CLV can be tested. **This is an estimate. No call was made and
nothing is live.**

**What would be logged.**
- **Books:** FanDuel in E0, SP1, D1, I1 and F1, plus Bovada in E0. The Championship has no
  team totals on The Odds API.
- **Markets:** `team_totals` (the main line per team), and optionally
  `alternate_team_totals` (0.5–5.5).
- **Snapshot plans per match:**
  - lean: the close only;
  - base: 24 hours before kickoff and the close;
  - rich: 24 hours, 6 hours and the close.

**Cost per call** (the market probe's `x-requests-last`, run 37889595473):
- One `/events/{id}/odds` call per match per snapshot. It costs 1 credit per market per
  region. FanDuel and Bovada are both in `us`, and up to ten books cost one region, so a
  call costs 1 credit (`team_totals`) or 2 (plus `alternate_team_totals`).
- The events list that gives the ids is free (cost 0 in the probe log).
- So the cost is matches × snapshots × markets. Matches kicking off together don't share
  a call.

**Method.**
- `odds_feed.estimate_snapshot_credits` replays each league's real fixture calendar
  (Understat) against the publish schedule (`publish_runs`).
- A snapshot is the first scheduled run at or after its time. The close is the last
  scheduled run before kickoff.
- `soccer-stats estimate-team-totals --months 2026-10,2026-11,2026-12`; `backfill.yml`
  `estimate_month` with a month list (no key).
- Run: `backfill.yml` run 37940224476, 0 credits.

### Credits per month (`team_totals` / with `alternate_team_totals`)

| Month | Matches (5 leagues) | Lean (close) | Base (24 h + close) | Rich (24 h + 6 h + close) |
| --- | --- | --- | --- | --- |
| Oct 2026 | 189 | 189 / 378 | 378 / 756 | 567 / 1,134 |
| Nov 2026 | 158 | 158 / 316 | 316 / 632 | 474 / 948 |
| Dec 2026 | 165 | 165 / 330 | 330 / 660 | 495 / 990 |
| **Average a month** | 171 | **171 / 341** | **341 / 683** | **512 / 1,024** |

**Per league, base plan, `team_totals` only:**

| League | Oct | Nov | Dec |
| --- | --- | --- | --- |
| Premier League | 76 | 64 | 120 |
| La Liga | 72 | 70 | 60 |
| Bundesliga | 72 | 54 | 54 |
| Serie A | 86 | 74 | 60 |
| Ligue 1 | 72 | 54 | 36 |

- December's Premier League (60 matches) includes the festive midweek rounds.
- November has an international break.
- Every match's close lands within 30 minutes of kickoff on the schedule. European
  kickoffs fall in the 10:00–22:00 UTC window, where publish runs every 15 minutes.
- November and December still use placeholder kickoff times on Understat. That changes
  when a snapshot is taken, not how many there are, so the cost holds.

### Against the balance

The balance is about 22,496 on the shared key. Live match odds already take about 4,050 a
month (`docs/leagues.md`), which on its own lasts about 5½ months.

| Plan | Extra a month | All live spend a month | Months on 22,496 |
| --- | --- | --- | --- |
| None (today) | 0 | ≈ 4,050 | ≈ 5.6 |
| Lean, `team_totals` | 171 | ≈ 4,220 | ≈ 5.3 |
| Base, `team_totals` | 341 | ≈ 4,390 | ≈ 5.1 |
| Base, with alternates | 683 | ≈ 4,730 | ≈ 4.8 |
| Rich, with alternates | 1,024 | ≈ 5,070 | ≈ 4.4 |

These are upper bounds: GitHub throttles scheduled runs, so some snapshots would be
missed. The baseball app's use of the shared key comes on top.

### How fast priced matches build up (from 9 Oct 2026)

| | All five leagues | Premier League alone |
| --- | --- | --- |
| After 4 weeks | 203 matches | 40 |
| After 8 weeks | 357 matches | 80 |
| Time to ~150 matches | about 3 weeks | about 13 weeks |

Each match gives two team totals (home and away), so the number of priced lines is about
twice the match count at the main line, and more with alternates.

### How it would plug in (not built)

1. **Fetch.** In `publish`, alongside the DraftKings match odds: for each top-five match
   due a snapshot, one `/events/{id}/odds` call for FanDuel (and Bovada in E0), markets
   `team_totals` (+ alternates).
   - Use the same budget guard as the matchday leagues: stop below 3,000 credits on the
     freshest balance (`MATCHDAY_RESERVE_CREDITS`), so the Premier League's match odds
     and the baseball app keep priority.
   - Cache each body per event and snapshot.
2. **Log.** Write `odds_log/<code>_team_totals_<YYYY-MM>.jsonl` on `data-log`, append-only
   and deduplicated like the DraftKings log. One row per match × team × line × snapshot:
   - over and under prices, the margin-free chance and the book;
   - `snapshot` (24h, 6h or close), `fetched_at` and minutes before kickoff;
   - the model's chance at that moment: the team's goal marginal from the same score
     matrix that sets `p`. The totals research found this marginal well calibrated in the
     top five leagues.
3. **Score.** CLV per row against FanDuel's own de-margined close for that team and line:
   - the snapshot's chance vs the close's fair chance, and the model's side;
   - plus log loss, model vs the close.
   - Through `lab.metrics` with ranges that resample whole matches. With no sharp
     reference (Pinnacle lists no goal team totals), the close is the only benchmark.
4. **Rules.** No bets and no paper trades until CLV clears its range. Any rule would be
   pre-registered in `docs/lab.md` before the data are read.

**Recommendation, if the owner wants it:** the base plan with `team_totals` only, about 340
credits a month.
- CLV needs an entry price and a close. The lean plan (about 170) has only the close, so
  it can compare the model with the closing price but can't measure CLV.
- The rich plan's 6-hour snapshot adds a second entry point near team news. It is worth
  adding only if the base plan shows something.
- Alternates double the cost for lines far from the middle, which carry more margin.

## Live team-total logging (built; owner approved the base plan on 9 Oct)

FanDuel's `team_totals` (Bovada too in the Premier League, in the same `us` call; no
alternates) in E0, SP1, D1, I1 and F1. Two snapshots per match. Data only: no paper
trades. Code: `team_totals.py`.

**From 10 Oct (owner-approved): match totals and Pinnacle in the same call.** Each
snapshot call asks for `markets=team_totals,totals` at `bookmakers=fanduel,bovada,pinnacle`.
Up to ten books count as one region, and the API bills per market requested, so a call
costs 2 credits instead of 1 (counted from `x-requests-last` as before). Pinnacle quotes
no goal team totals on this API, so it adds the match total only: a sharp, margin-free
reference beside FanDuel's team totals. FanDuel's and Bovada's match totals come back in
the same call and are logged too. About **682 credits a month** (base plan, 341 calls ×
2; Oct ~756, Nov ~632, Dec ~660 as upper bounds), with the hard cap raised to 800.

**When a snapshot is taken (each publish run):**
- **Look:** the first run that finds the kickoff 18 to 30 hours away.
  - Runs are at least hourly, so a throttled or skipped run still leaves several chances
    inside the 12-hour window.
- **Close:** the first run within 30 minutes of kickoff.
  - Up to 75 minutes out, a run also takes the close if no later scheduled run is left
    before kickoff (kickoffs outside 10:00–22:00 UTC, where runs are hourly).
  - A run that misses the window simply misses that snapshot. `minutes_before` records
    how close each one was.
- **Never twice:** every call is recorded (event, snapshot, cost, balance), and a recorded
  pair is never fetched again, even when FanDuel returned nothing.
  - The record lives on data-log (`odds_log/team_totals_calls_<YYYY-MM>.jsonl`, read
    before each build) and in the local cache.
- **Event ids:** taken from the league's cached DraftKings body, since every book shares
  the same ids. A match with no event there is skipped, not looked up.

**Budget:**
- No call when the freshest balance seen is under 3,000 credits
  (`MATCHDAY_RESERVE_CREDITS`). The freshest balance is the newest of any league's
  DraftKings meta and the last team-total call; it is re-checked after every call from
  the response header.
- No call that would take this calendar month's team-total calls past 800 credits
  (`MONTHLY_CAP`; 450 until 10 Oct), a hard stop above the ~682 estimate. A call is
  budgeted at `COST_PER_CALL` = 2.
- The Premier League's match odds and the baseball app keep priority.
- Only the default branch fetches (`TEAM_TOTALS_DIR` is set there alone), so a dispatch
  on another branch never spends credits it couldn't log.

**Log:** `odds_log/<code>_team_totals_<YYYY-MM>.jsonl` on data-log, append-only and
deduplicated. Both markets share the file. One row per market × book × team (or the
match) × line with both sides priced:
- `market`: `"team_totals"` or `"totals"` (the match total). **Rows logged before 10 Oct
  have no `market` field and are team totals**: read them with `team_totals.market_of`,
  or `load_rows`, which fills it in.
- league, home, away, kickoff, event_id, snapshot (look/close), book, team, side, line.
  On a `totals` row `team` is null, `side` is `"match"`, and `line` is the point exactly
  as the book returned it (Pinnacle's main line may be 2.25, 2.5, 2.75 or 3.0; it is
  never rounded or assumed to be 2.5).
- over and under prices, the Shin margin-free `fair_over`/`fair_under`, and `margin`;
- `fetched_at` (FanDuel's `last_update`, else the download time, with `time_source`),
  `downloaded_at` and `minutes_before`;
- `p_model_over`: the model's chance that the team scores more than the line. It comes
  from the card's own score matrix, the same one that sets `p`, with team news applied
  in the Premier League (`goals_cdf` on each card, cumulative to 6 goals). On a `totals`
  row it is the chance that both teams together score more than the line
  (`total_goals_cdf`). For a quarter or whole line it is P(goals > floor(line)), so
  settle pushes and half stakes yourself rather than reading it as the bet's chance.

The call record gains `markets` ("team_totals,totals") beside `books`; it is still one
row per (event, snapshot), deduplicated, and a recorded pair is never fetched again.

The DraftKings log reader only reads `<code>_<YYYY-MM>.jsonl`, so the two logs never mix.

**Publish log line:** "Team totals: N calls, C credits, R rows (T match totals); month M
of 800 credits, credits left X", plus the reason when it stopped.

**Analysis:** `odds-check.yml` `task=team-totals`, no key. It reads team totals only
(`team_totals.pairs(rows, results, market="team_totals")`, the default; the match totals
are `market="totals"`, with `y` = 1 when the total is at or under the line). It pairs
each look with the close for the same match, book, team and line, adds the team's goals
from football-data, and scores FanDuel rows through `lab.metrics.evaluate`:
- the model against the look's fair price (gain, blend weight);
- the 12% rule's CLV against FanDuel's de-margined close;
- model vs close log loss;
- calibration tables for the model and the close.

It prints "not enough data yet" below 50 settled matches with both snapshots. That is
about two weeks across the five leagues at the estimated pace.

## Corners bake-off (round 11; owner's request 9 Oct; pre-registered 2026-10-09, before any code or data)

**Why.** In round 8 the corner model (independent home/away NB2 on form features) lost to
a league average at all 24 lines and was badly over-confident. The owner asked for a
proper corners model. 0 credits; research only.

**Data and seasons.**
- Data: football-data's corners (HC/AC), shots (HS/AS) and results, and the match model's
  expected goals (the Dixon-Coles walk-forward, as in round 8). Leagues: E0, SP1, D1, I1,
  F1 and E1.
- Data years 2014/15–2024/25. 2025/26 is never loaded.
- Development is scored on 2017/18–2023/24. Matches from 1 July 2024 are dropped before
  anything is computed, including the match model's fit.
- The holdout, 2024/25, is opened once per league in a separate run, with a logged reason
  (`lab.harness.Holdout`), for the development finalists only.
- Every candidate is refitted every 28 days on the 730 days before the block
  (`lab.harness.walk_forward`) and needs 1,000 earlier matches.
- Features use earlier matches only. The match model's expected goals come from its own
  weekly walk-forward.

**Candidates** (each gives home and away corner distributions, plus the total):
- **(a) Baseline.** The league average over the window: an NB2 for home corners, one for
  away corners and one for the total, at the league mean and moment-matched dispersion.
- **(b) Team averages, shrunk.**
  - Each team's corners for and against over the window, as ratios to the league's
    home/away means, shrunk toward 1 with 10 pseudo-matches.
  - λ_home = μ_home · for(home) · against(away); λ_away = μ_away · for(away) ·
    against(home).
  - NB2 per side with a moment-matched dispersion. The total is the convolution.
- **(c) Corner ratings,** Dixon-Coles style.
  - log λ_home = μ + h + att(home) + def(away); log λ_away = μ + att(away) + def(home).
  - Time decay with a half-life of 180 days, and Gaussian priors on att/def (sd 0.2),
    fitted by MAP on the corner counts (the lab's `HierPoisson`, one shared home edge).
  - NB2 per side with a moment-matched dispersion. The total is the convolution.
- **(d) Ratings plus match context.**
  - An NB2 regression per side on log λ from (c) plus context: the match model's log
    supremacy and log total, and each side's 10-match shots for/against form (log ratios
    to the league).
  - L2-regularised (`NBRegression`). The total is the convolution.
- **(e) Direct total.**
  - The total's mean is (d)'s λ_home + λ_away. Its NB2 dispersion is estimated on the
    totals themselves (moment-matched on the window), which absorbs the negative
    home/away correlation (about −0.2 in round 8).
  - Total lines only; its team lines are (d)'s.
- No separate bivariate model: (e) handles the correlation for the total, and team lines
  are marginals.

**Lines.**
- Match total: over 8.5, 9.5, 10.5, 11.5 (four lines).
- Team corners: home and away, each over 3.5, 4.5, 5.5 (six lines).

**Metrics and pass rule.**
- For each candidate and line group (total, team), the per-match mean log-loss gain over
  baseline (a) across that group's lines. Ranges resample whole matches.
- Each line's recalibration slope (logistic of the outcome on logit(p); 1 is ideal).
- All candidates are scored on the same matches: those every candidate predicts.
- A candidate **passes** a group in a league if:
  - its gain range is above 0, at the Bonferroni level; and
  - every line in the group has a slope point estimate within **0.80–1.25**.
- **Development family:** (b), (c) and (d) on 2 groups, (e) on 1, so 7 tests per league
  and 42 in all: 99.881%.
- **Finalists:** per league and group, the candidate with the best development gain
  (passing or not).
- **Holdout family:** 2 groups × 6 leagues = 12 tests, 99.583%. A finalist passes if it
  meets the same rule on 2024/25.
- Log loss, Brier and calibration tables are also reported.

**Reading.**
- A league's corners model is recommended only where its finalist passes on the holdout.
  It would go in the app as display-only corner over/unders on the match sheet, labelled
  as model estimates that have not been tested against any bookmaker price.
- A price test would mean logging Pinnacle's live corner prices, about a 5.5–6% margin in
  round 8's probe. That is a separate owner decision with its own cost estimate. Nothing
  is spent here.

**Code.** `edge/corners.py`; `odds-check.yml` `task=corners` with `league` (no key).
- Holdout runs take `reason` and `finalists` ("total=<x>,team=<y>").
- Tests include no look-ahead.

### Corners bake-off: development results (2017/18–2023/24; recorded before any holdout)

Runs: `odds-check.yml` `task=corners`, commit 3962d0d, 0 credits, no key: E0 38003805694,
SP1 38003808230, D1 38003810294, I1 38003812234, F1 38003814395, E1 38003816937. (A first
batch on ec0cb6a failed in five leagues on a read-only array in the ratings fit; fixed in
3962d0d, with a test. The Spain run in that batch gave the same numbers.) Gain = mean
per-match log-loss gain over the league average (a) across the group's lines, range at
99.881%; slopes = the lowest and highest line slope (band 0.80–1.25).

Each team's corners (over 3.5 / 4.5 / 5.5, home and away):

| League | Matches | (b) team averages | (c) corner ratings | (d) ratings + context |
| --- | --- | --- | --- | --- |
| E0 | 2,558 | +0.046 (+0.032..+0.059), 0.84–0.98, **pass** | +0.046 (+0.031..+0.060), 0.73–0.94 | +0.047 (+0.032..+0.062), 0.73–0.88 |
| SP1 | 2,570 | +0.016 (+0.005..+0.026), 0.67–0.75 | +0.016 (+0.004..+0.027), 0.62–0.70 | +0.015 (+0.003..+0.026), 0.56–0.72 |
| D1 | 1,980 | +0.032 (+0.018..+0.045), 0.79–0.94 | +0.033 (+0.018..+0.047), 0.73–0.85 | +0.035 (+0.020..+0.051), 0.72–0.87 |
| I1 | 2,562 | +0.036 (+0.024..+0.047), 0.85–0.93, **pass** | +0.038 (+0.026..+0.051), 0.78–0.89 | +0.038 (+0.025..+0.051), 0.75–0.84 |
| F1 | 2,399 | +0.013 (+0.004..+0.022), 0.67–0.87 | +0.008 (−0.003..+0.019), 0.56–0.66 | +0.014 (+0.003..+0.024), 0.62–0.75 |
| E1 | 3,701 | +0.009 (+0.002..+0.016), 0.59–0.72 | +0.009 (+0.000..+0.017), 0.53–0.66 | +0.011 (+0.002..+0.019), 0.57–0.72 |

Match total (over 8.5 / 9.5 / 10.5 / 11.5):

| League | (b) | (c) | (d) | (e) direct total |
| --- | --- | --- | --- | --- |
| E0 | +0.003 (−0.005..+0.011), 0.53–0.78 | +0.001, 0.42–0.62 | +0.001, 0.45–0.64 | +0.000, 0.41–0.57 |
| SP1 | +0.006 (−0.002..+0.015), 0.57–0.87 | +0.004, 0.51–0.70 | +0.003, 0.49–0.71 | +0.001, 0.44–0.63 |
| D1 | +0.001 (−0.008..+0.011), 0.38–0.53 | +0.001, 0.41–0.51 | −0.001, 0.33–0.45 | −0.003, 0.31–0.41 |
| I1 | +0.009 (−0.001..+0.018), 0.72–0.87 | +0.007, 0.57–0.77 | +0.005, 0.58–0.74 | +0.003, 0.53–0.66 |
| F1 | +0.000 (−0.008..+0.008), 0.36–0.64 | −0.007, 0.20–0.38 | −0.003, 0.32–0.48 | −0.005, 0.29–0.42 |
| E1 | +0.001 (−0.006..+0.007), 0.43–0.58 | −0.004, 0.34–0.44 | −0.003, 0.36–0.44 | −0.004, 0.32–0.40 |

Reading:
- **Each team's corners carry real information.** Every candidate beats the league average
  in every league, and the range clears 0 for 17 of 18 league × candidate pairs. The gain is
  largest in E0 (+0.046 a line) and smallest in the Championship (+0.01).
- **But almost all are over-confident** (slopes below 0.80). Two pass the full rule: (b), the
  shrunk team averages, in E0 and Serie A. The ratings models, (c) and (d), spread their
  chances further and are less calibrated.
- **The match total is not predictable beyond the league average.** No candidate's range
  clears 0 in any league, and every one is over-confident (slopes 0.20–0.87). The direct
  total (e) is the worst of them, so the home/away correlation is not what goes wrong.
- **Finalists, by the pre-registered rule (best development gain, passing or not):** total
  (b) in all six leagues; team lines (d) in E0, D1, F1, E1 and (c) in SP1, I1. In E0 and I1
  the rule picks a finalist that does not pass, over (b), which does. That is the rule as
  written. The holdout runs exactly these finalists: E0, D1, F1, E1 `total=b,team=d`; SP1,
  I1 `total=b,team=c`.

### Corners bake-off: holdout results (2024/25, opened once per league) and verdict

Runs: `odds-check.yml` `task=corners` with `reason` and `finalists`, commit c491838, 0
credits, no key: E0 38004172501, SP1 38004174573, D1 38004177405, I1 38004179990, F1
38004182745, E1 38004185144. Each log prints "HOLDOUT OPENED at 2026-10-09T23:24Z" with the
reason. Ranges at 99.583% (12 tests).

| League | Matches | Total: (b) gain, slopes | Team: finalist, gain, slopes | Passes |
| --- | --- | --- | --- | --- |
| E0 | 364 | −0.003 (−0.026..+0.019), 0.17–0.55 | (d) +0.045 (+0.007..+0.082), 0.66–0.98 | no |
| SP1 | 363 | +0.003 (−0.016..+0.022), 0.32–0.88 | (c) +0.013 (−0.014..+0.040), 0.44–0.83 | no |
| D1 | 284 | −0.001 (−0.023..+0.021), 0.27–0.74 | (d) +0.014 (−0.028..+0.051), 0.48–0.70 | no |
| I1 | 352 | +0.015 (−0.011..+0.041), 0.67–1.05 | (c) +0.017 (−0.016..+0.049), 0.55–0.76 | no |
| F1 | 291 | −0.005 (−0.025..+0.014), −0.18–0.52 | (d) +0.032 (+0.001..+0.061), 0.62–1.17 | no |
| E1 | 522 | −0.001 (−0.019..+0.016), 0.18–0.62 | (d) +0.032 (+0.010..+0.053), 0.72–1.18 | no |

**Verdict: no candidate passes in any league, so nothing is recommended for the app.**
- **Match total corners:** the league average is as good as any model, in development and
  on the holdout. The app should not show a model total-corners line.
- **Each team's corners:** the models know something. On the holdout the gain range clears
  0 in E0, Ligue 1 and the Championship, and in development it clears 0 almost everywhere.
  But every finalist has at least one line outside the 0.80–1.25 slope band, and in every
  league the failing lines are below 0.80 (a few holdout lines in Ligue 1 and the
  Championship sit above 1, inside the band). Development and holdout both say the same
  thing: the chances are mostly too spread out. On ~300 holdout
  matches the slope ranges are wide (roughly ±0.4), so the band test there is noisy, but
  the development slopes (2,000–3,700 matches) point the same way.
- **What could follow (not done, needs its own pre-registration):** a per-league
  recalibration of the team-corner model, logit(p) = a + b·logit(p_model) fitted on earlier
  seasons only, as B-cal did for the goalscorer. Testing it fairly needs fresh data: the
  2024/25 holdout is now spent, and 2025/26 has not been touched. Display only.
- **Prices:** football-data has no corner prices, so nothing here says anything about
  beating a bookmaker. A price test would mean logging Pinnacle's live corner prices (about
  5.5–6% margin in round 8's probe). That is a separate owner decision with its own cost
  estimate. Nothing was spent.

## Team-corner recalibration (round 12; owner's request 10 Oct; pre-registered 2026-10-10, before any code or run reads a 2025/26 corner outcome)

**Why.** In the corners bake-off, each team's corner models carried information (gain over
the league average, ranges above 0 in E0, Ligue 1 and the Championship on the 2024/25
holdout) but were over-confident (slopes below 0.80). This test asks whether a simple
recalibration, as goalscorer B-cal did, fixes that on data no corners work has touched:
2025/26. 0 credits; research only.

**Coverage (counts only, `task=corner-coverage` run 38022238320).** Every 2025/26 match has both corner counts: E0 380 of 380, SP1 380/380, D1 306/306, I1
380/380, F1 306/306, E1 552/552. No outcomes were read.

**Models: no re-choosing.** The 2024/25 holdout finalists stay: team (d) ratings + match
context in E0, D1, F1 and E1; (c) corner ratings in SP1 and I1. Their raw chances come
from the bake-off code unchanged (`edge/corners.py`, the same walk-forward: refit every 28
days on the 730 days before each block, 1,000 earlier matches). The baseline is the
league average (a), as before. Match totals are left out (they never beat the average).

**Recalibration.**
- Per league: logit p = a + b·logit(p_model), **one fit per league pooled across the six
  team lines** (home and away, over 3.5 / 4.5 / 5.5), each match contributing six rows.
  Pooling: two parameters per league, fitted on about 15,000–22,000 rows; the
  over-confidence was similar across lines in the bake-off (slopes 0.55–0.90).
- Fitted by maximum likelihood (plain logistic, no penalty) on the finalist's
  walk-forward predictions for 2017/18–2024/25 only. 2024/25 now counts as seen.
- Development view (descriptive, no pass rule): each season 2018/19–2024/25 recalibrated
  with a fit on the seasons before it only, raw and recalibrated side by side.

**Test season: 2025/26.**
- Every run that does not open it drops all matches from 1 July 2025 before anything is
  computed (the match model's fit included). The test run opens it once per league with
  a logged reason (`lab.harness.Holdout`), predicts it with the same walk-forward, and
  applies the 2017/18–2024/25 fit unchanged.
- Raw and recalibrated are scored side by side, each against the league average (a).

**Pass rule** (the bake-off's, unchanged):
- the per-match mean log-loss gain over (a) across the six team lines has a whole-match
  bootstrap range above 0 at the Bonferroni level; and
- every line's recalibration slope point estimate is within **0.80–1.25**.
- Family: 6 leagues × 2 (raw, recalibrated) = 12 tests, **99.583%**. Log loss, Brier and
  calibration tables are also reported.

**Reading.**
- A league's recalibrated model that passes would be recommended as display-only team
  corner over/unders on the match sheet, labelled as model estimates not tested against
  any price. A raw model that passes is reported but not recommended over a passing
  recalibrated one.
- Power: 2025/26 has 306 matches in D1 and F1, 380 in E0, SP1 and I1, and 552 in E1
  (fewer get scored: the walk-forward needs each side's earlier form), like the 2024/25 holdout (284–522). On ~300 matches each line's slope range is about
  ±0.4, so the band test is noisy there; D1 and F1 are the thinnest.
- A price test would still need Pinnacle's live corner prices (a separate owner
  decision). Nothing is spent.

**Code.** `edge/corner_recal.py`; `odds-check.yml` `task=corner-recal` with `league`
(development view, 2025/26 dropped first) and with `reason` (opens 2025/26 once).

### Team-corner recalibration: development view (descriptive; recorded before 2025/26 is opened)

Runs: `task=corner-recal`, commit ed2caf1, 2025/26 dropped first, 0 credits: E0 38022657681,
SP1 38022659193, D1 38022660746, I1 38022662228, F1 38022663678, E1 38022665072. Each season
2018/19–2024/25 is recalibrated with a fit on the seasons before it; ranges at 95%.

| League | Matches | Fit b (2018→2024) | Raw: gain, slopes | Recalibrated: gain, slopes |
| --- | --- | --- | --- | --- |
| E0 | 2,566 | 0.89 → 0.86 | +0.047, 0.73–0.85 | +0.049 (+0.040..+0.057), **0.84–0.98** |
| SP1 | 2,569 | 0.81 → 0.81 | +0.015, 0.57–0.73 | +0.017 (+0.011..+0.023), 0.71–0.88 |
| D1 | 2,067 | 0.66 → 0.84 | +0.035, 0.73–0.82 | +0.035 (+0.027..+0.043), **0.89–0.99** |
| I1 | 2,547 | 0.90 → 0.90 | +0.033, 0.77–0.82 | +0.033 (+0.026..+0.040), **0.87–0.93** |
| F1 | 2,332 | 0.76 → 0.84 | +0.017, 0.68–0.81 | +0.018 (+0.013..+0.024), **0.83–1.00** |
| E1 | 3,703 | 0.81 → 0.84 | +0.015, 0.64–0.80 | +0.016 (+0.011..+0.020), 0.76–0.95 |

Reading (descriptive, not the test): the fits are stable from season to season (b about
0.8–0.9, a near 0). Recalibrating keeps the gain, nudges it up slightly, and brings every
line into the slope band in E0, D1, I1 and F1. La Liga (home 3.5 at 0.75, away 3.5 at
0.71) and the Championship (home 4.5 at 0.76) stay below it. One pooled intercept for home
and away leaves a small bias on some lines (E1 home 3.5: 75.5% over vs 71.8% predicted);
that is the pre-registered spec and stays as is for the test.

### Team-corner recalibration: 2025/26 test and verdict (opened once per league, 10 Oct)

Runs: `task=corner-recal` with `reason`, commit 87e15d0, 0 credits, no key: E0 38022933421,
SP1 38022934931, D1 38022936740, I1 38022938644, F1 38022940785, E1 38022942019. Each log
records the opening, e.g. E0 "HOLDOUT OPENED at 2026-10-10T04:07:44Z (rows from
2025-07-01): Round 12 team-corner recalibration: pre-registered 2025/26 test
(pre-registration 4ab84a3, development view 87e15d0)". The recalibration was fitted on
2017/18–2024/25 and applied unchanged. Ranges at 99.583% (12 tests).

| League | Matches | Fit a, b | Raw: gain (range), slopes | Recalibrated: gain (range), slopes | Pass |
| --- | --- | --- | --- | --- | --- |
| E0 | 358 | +0.025, 0.853 | +0.022 (−0.014..+0.057), 0.51–0.71 | +0.026 (−0.005..+0.057), 0.60–0.83 | no |
| SP1 | 352 | +0.006, 0.814 | +0.018 (−0.014..+0.048), 0.39–0.80 | +0.021 (−0.006..+0.047), 0.48–0.99 | no |
| D1 | 291 | +0.044, 0.829 | +0.016 (−0.016..+0.047), 0.47–0.82 | +0.017 (−0.010..+0.044), 0.56–0.99 | no |
| I1 | 358 | −0.016, 0.873 | +0.027 (−0.004..+0.057), 0.58–0.91 | +0.028 (**+0.001..+0.055**), 0.66–1.04 | no |
| F1 | 289 | −0.005, 0.847 | +0.029 (−0.002..+0.060), 0.62–1.13 | +0.029 (**+0.002..+0.057**), 0.73–1.33 | no |
| E1 | 528 | +0.022, 0.864 | +0.022 (**+0.004..+0.040**), 0.65–1.15 | +0.022 (**+0.007..+0.038**), 0.75–1.33 | no |

Lines outside 0.80–1.25 after recalibration: E0 away 3.5 (0.60), away 5.5 (0.65);
SP1 home 5.5 (0.48); D1 home 3.5 (0.56), home 4.5 (0.66); I1 away 3.5 (0.66), away 4.5
(0.79); F1 home 3.5 (1.33), away 4.5 (0.73); E1 home 5.5 (1.33), away 3.5 (1.29), away
5.5 (0.75).

**Verdict: nothing passes in any league, raw or recalibrated.** No team corners on the
match sheet; no live change.

Reading:
- Each team's corner model still carries information on a season nothing had touched:
  the gain over the league average is positive in every league (+0.016 to +0.029 a
  line), and after recalibration its range clears 0 in Serie A, Ligue 1 and the
  Championship (the Championship's raw range too).
- Recalibration helps a little and as designed: gain up in every league but the
  Championship (unchanged), and the median line slope moves towards 1. But it shrinks
  every line by the same factor, and in 2025/26 some lines were still over-confident
  (E0's away lines, D1's home lines) while others overshot (F1 home 3.5, E1 home 5.5 at
  1.33).
- The slope test is noisy on one season: each line's slope range is about ±0.3–0.5 on
  290–530 matches, so a line can leave the band by chance. With 6 lines a league, all six
  inside the band is a strict bar at this size. That is the rule as pre-registered; it
  is not relaxed after the fact.
- Next, if wanted: a further season (2026/27, from about May 2027) scored the same way
  would double the sample. A price test still needs Pinnacle's live corner prices (a
  separate owner decision). Nothing is proposed now.


Lead review notes (10 Oct):
- Timeline checked against the commits and run start times: coverage commit fb7a69c
  03:54:56 UTC, coverage run 38022238320 03:55:08 (prints only played / with HC and AC
  counts per league), pre-registration 4ab84a3 03:55:48, code ed2caf1 04:02:17,
  development runs 04:02:23–04:02:31 (no reason; 2025/26 dropped first, no opening
  logged), development view recorded in 87e15d0 04:06:55, test runs 04:07:02–04:07:10,
  each logging one "HOLDOUT OPENED" line (04:07:44–04:08:04). No other run opened 2025/26.
  Every 2025/26 number in the table above matches its job log.
- The development view printed inside the six test runs scores 9–12 more matches than the
  development runs above (E0 2,576 vs 2,566, SP1 2,579 vs 2,569, D1 2,076 vs 2,067, I1
  2,557 vs 2,547, F1 2,341 vs 2,332, E1 3,715 vs 3,703): one final matchday of 2024/25.
  `backtest.walk_forward` (the match model's expected goals) predicts in weekly windows
  that stop at the last window edge before the data ends, so when the data ends in May
  2025 the last few days get no expected goals; with 2025/26 loaded they do. Those rows
  are 2024/25 and predicted from earlier matches only, so it is not look-ahead; the
  yearly fits agree to five decimals. The test's recalibration fit used the fuller set.
## Team totals against the main market (round 13; owner's request 10 Oct; pre-registered 2026-10-10, before any team-total outcome is read)

**Why.** Soft books often price side markets off their own main lines. If FanDuel's team
totals lag or mis-derive from the main match market, a price taken from that market
could beat FanDuel's team-total price where our own model can't. This test scores that
idea against FanDuel's own close. 0 credits, no key, data already logged; research only.

**What is logged today (plumbing check, no results read; data-log on 10 Oct 07:55 UTC).**
- FanDuel team totals: 51 look rows across E0, SP1, D1, I1 and F1 (lines 0.5 to 3.5, mostly
  1.5), 0 close rows yet, all from the first run on 9 Oct.
- DraftKings odds log: 1,521 h2h rows in six leagues and **0 over/under 2.5 rows**. DraftKings
  returns no 2.5 total on the bulk odds endpoint, so the main-market price below rests on
  h2h. The spec still uses a logged O/U 2.5 row if one ever appears (rule below).
- Median gap between consecutive logged DraftKings h2h downloads per fixture: about 1.7 h in
  E0, about 3.1 h in the matchday leagues (their refresh is every 3 h from 48 h out).

**Unit.** One FanDuel row = one match × team × line, at the **look** snapshot (18–30 h
before kickoff), paired with the same match × team × line at the **close**. Bovada rows,
rows without a close, and lines that are not x.5 (pushes) are left out. The result is the
team's full-time goals (football-data), 0 = over won, 1 = under won.

**1. Market-derived chance (candidate a).**
- Input: DraftKings' margin-free prices as logged (`fair`, Shin): h2h always; O/U 2.5 too if a
  totals row exists. For each FanDuel look row, the last logged DraftKings row of that
  fixture and market whose `downloaded_at` is at or before the FanDuel row's
  `downloaded_at` (what we had in hand when the look was taken).
- Freshness: dropped when that DraftKings download is more than **N = 6 hours** older than the
  FanDuel download, or missing. The report counts drops per league.
- Fit: independent **Poisson** goals (no Dixon-Coles correction, rho = 0), means λh and λa in
  [0.05, 6], chosen to minimise the **sum of squared differences** between the score
  matrix's probabilities and DraftKings' fair probabilities over every outcome supplied
  (home/draw/away, plus over/under 2.5 when present), with equal weight per outcome.
  Score matrix 0..10 goals a side. h2h alone gives two free numbers for two means, so it
  is matched exactly; the total then rests on the draw price, which pins it only loosely.
  This is the textbook "goals implied by the 1X2" method a soft book could itself use.
- Chance: P(team goals > line) = 1 − Poisson CDF(floor(line); λ of that team).

**2. Candidates.**
- (a) market-derived, as above;
- (b) our model: `p_model_over`, logged with the row at fetch time;
- (c) **fixed 50/50 blend** on the logit scale: logit p = ½ logit(a) + ½ logit(b). No fitted
  weight, in development or confirmation: a few hundred rows can't fit a weight reliably,
  and changing the blend between the two stages would undo the confirmation. The weight
  each candidate would earn beside FanDuel's look price (`lab.metrics.blend_weight`) is
  reported, descriptive only.

**3. Bet rule and scoring.**
- At the look, bet the over or the under (the larger edge) when candidate chance ×
  FanDuel's raw (margined) price − 1 ≥ t, for **t ∈ {2%, 5%, 10%}** (`lab.metrics.pick_bets`;
  at most one bet per row). Flat 1 unit.
- Scored through `lab.metrics.evaluate`: CLV = price × FanDuel's de-margined closing chance −
  1; ROI; both with ranges resampling whole matches; log loss against FanDuel's de-margined
  look and close; calibration tables (10 bins) for each candidate and for FanDuel's look.
- Family: 3 candidates × 3 thresholds = **9 tests, 99.444% ranges** (Bonferroni).
- **Pass** (per candidate × threshold): the CLV range's lower bound is above 0 AND there
  are at least **30 bets**. ROI and its range are reported but don't gate: on a few dozen
  bets they are too wide to decide anything, which is why the lab judges on CLV. The
  blend-weight half of the lab's usual rule is dropped here: it needs a sharp market to
  sit beside, and FanDuel's ~6% margin isn't one.
- Descriptive, no results needed: how often FanDuel's price disagrees with the
  market-derived chance by more than its margin, i.e. a·over > 1 or (1 − a)·under > 1 at the
  look (an edge above 0 against the raw price), per league, and how many reach each t.

**4. Samples and what a pass leads to.**
- **Development.** Run when `team_totals.report`'s gate is met: at least **50 settled
  matches** with a FanDuel look, a close, a result and a DraftKings quote within N. Every
  eligible match up to the run is scored. This is the first and only look at those matches.
- **Nothing passes:** stop. The report says so; no confirmatory sample, no app change.
- **Something passes:** freeze one rule, the passing (candidate, t) with the largest CLV
  lower bound (ties: the smaller t), and score it once on a **fresh forward sample**: matches
  kicking off after the last kickoff in the development run, until **150 settled matches**
  (about three to four weekends across five leagues). One test, 95% range, same pass rule
  (CLV lower bound above 0 and at least 30 bets).
- A confirmed rule goes to the owner as a proposal for **paper trades** only (pre-registered
  again before any start), never live bets. A rule that fails confirmation is dropped.

**5. Build.** An extension of `team_totals.report` and `odds-check.yml` `task=team-totals`
(which then also copies data-log's DraftKings month files). Plumbing (counts, joins,
freshness drops, the disagreement distribution) never reads results. The development run
is dispatched by the lead once the gate is met.

**Addendum, 2026-10-10 (plumbing check on the 51 logged look rows, no results read).**
The h2h-only fit can't pin the total, and that decides the answer:
- Plain Poisson (the spec): the implied totals run from 2.2 to 5.4 goals (Augsburg v Bayern
  5.4, PSG v Le Mans 4.8). Against FanDuel's fair over chance the market-derived chance is
  lower in 40 of 51 rows (mean −3.4 points; −5.4 at the 1.5 line). 40 rows beat FanDuel's
  raw price on one side, 15 by 5% or more.
- The same fit with a Dixon-Coles correction flips it: rho −0.1 puts the market-derived
  chance above FanDuel's in 82% of rows (+1.6 points at 1.5), rho −0.2 in 100% (+7.7). Each
  0.1 of rho moves the implied total by about 0.4–0.5 goals.
- So with h2h alone, candidate (a) mostly measures the choice of rho, not the market. The
  test would still be scored honestly (CLV against FanDuel's close), but it couldn't tell
  "FanDuel mis-derives its team totals" from "our total is off".
- What would fix it is a total from a real price: FanDuel's own main `totals` (the owner's
  idea, a side market against the book's own main line), or Pinnacle's goal totals (sharper,
  3.6–4.8% margin). Either is an extra market on calls we make anyway: about +340 credits a
  month at the base plan's two snapshots. That is the owner's call.
- The spec above stands unless the lead and owner amend it before the development run;
  any amendment is written here, timestamped, before the gate is met. The code already
  uses a logged O/U 2.5 row for the total when one exists.

**Amendment 1, 2026-10-10 ~08:15 UTC (before any team-total outcome is read; nothing has been scored).**
Why: the addendum above (a counts-only plumbing finding) showed the h2h-only total hangs
on rho, and on 10 Oct the owner approved a paid total anchor. From Moneyline's next PR,
every team-total snapshot call asks for `markets=team_totals,totals` at FanDuel, Bovada
and Pinnacle (2 credits a call). The totals rows land in the same files with
`market: "totals"`, `side: "match"`, `line` as returned (2.5, 2.75, 3.0 …) and Shin
`fair_over`/`fair_under`; older rows have no `market` and count as team totals. This
amendment replaces sections 1–4 where they differ; everything not mentioned stands.

- **Anchor.** For a FanDuel team-total look row, the book's `totals` rows from the **same call**
  (same event, snapshot and download time). If a book returns several lines, the one whose
  fair over is nearest 0.5. A quarter or whole line is converted with half-stake splitting:
  the break-even over chance under a score matrix is Σ win / Σ (win + lose) over the
  line's halves (2.75 = 2.5 and 3.0; a push on 3.0 neither wins nor loses).
- **Fit with an anchor.** Poisson means λh = s·T and λa = (1 − s)·T. For each split s, T is
  solved so the matrix's break-even over chance at the anchor line equals the book's fair
  over **exactly**; s is chosen to minimise the squared error against DraftKings'
  margin-free h2h (the same quote, freshness rule and N = 6 h as before). So the total comes
  from the totals price and the home/away split from the h2h.
- **Candidates in the test family:**
  - **(a′) FanDuel-anchored:** the total from FanDuel's own main totals. The owner's idea: a
    side market against the same book's main line.
  - **(a″) Pinnacle-anchored:** the total from Pinnacle's main totals (3.6–4.8% margin).
  - **(b) our model**, unchanged.
  - **(c) 50/50 logit blend of (a″) and (b):** if the model adds anything, it should add it to
    the sharpest market estimate. Fixed weight, as before.
  - Thresholds unchanged (2%, 5%, 10%): **4 × 3 = 12 tests, 99.583% ranges**. Pass rule unchanged
    (CLV range above 0 and at least 30 bets).
- **(a) h2h-only is now descriptive only**, outside the family: scored and printed beside
  the others, never a pass and never frozen.
- **Gates and the single development look.** The anchored candidates score only snapshots
  that carry their anchor. The development run waits until **(a′) and (a″) each have 50
  settled matches** with their anchor (counted from the first anchored snapshot, about
  three weeks after Moneyline's PR merges). That one run scores every candidate at once, (b)
  on all its eligible matches including the earlier, unanchored ones. Nothing is scored
  before it, so it stays the only development look and one 12-test family.
- **Coverage, reported every run (counts only):** FanDuel look rows with each anchor, with
  each line type (x.5, quarter, whole), and the anchor's median line.
- **Confirmation** unchanged: the one frozen rule, 150 settled matches kicking off after the
  development run's last kickoff, at 95%; for an anchored rule, only matches with its
  anchor count.

Lead review notes (10 Oct): Amendment 1 says "~08:15 UTC"; it was committed at 08:05:26
UTC (08ed591), before the anchored code (b88a80a, 08:13) and before any outcome was read
(no `odds-check.yml` run since round 12's at 04:07 UTC). Lead fix: the older
model-vs-close `report`, which `task=team-totals` also prints, scores the model's outcomes,
so it now waits for this test's gate too (`team_totals.gated_min_matches`); otherwise a run
before the anchors had 50 matches would have looked at candidate (b) early.

### Team totals: development result (run 43243468899, 12 Nov 2026; read once)

The gate was reached on 12 Nov (FanDuel-anchored 71 settled matches, Pinnacle-anchored 203),
and the lead dispatched the single pre-registered development run: `odds-check.yml`
`task=team-totals`, other inputs blank (run 43243468899, job 131269810515, log line
`MARKET_TEST_JSON`). 12 tests at 99.58% ranges; last kickoff 8 Nov 20:00 UTC.

| Candidate | Matches (rows) | Log loss gain vs FanDuel's look | Rule t = 2%: bets, CLV vs FanDuel's close | ROI |
| --- | --- | --- | --- | --- |
| (a′) FanDuel-anchored | 71 (127) | −0.0019 (−0.0084 to +0.0045) | 1 bet, −7.8% | – |
| (a″) Pinnacle-anchored | 203 (372) | +0.00004 (−0.0038 to +0.0041) | 2 bets, −5.4% (−7.8% to −3.0%) | – |
| (b) our model | 213 (389) | −0.0126 (−0.0331 to +0.0073) | 199 bets, **−4.7% (−6.1% to −3.3%)** | −12.8% (−32.9% to +7.6%) |
| (c) 50/50 blend of (a″) and (b) | 203 (372) | −0.0042 (−0.0150 to +0.0069) | 91 bets, −4.6% (−7.0% to −2.5%) | −18.7% |
| (a) h2h-only (descriptive) | 213 (389) | −0.0086 (−0.0261 to +0.0097) | 261 bets, −5.1% (−6.3% to −4.0%) | −7.1% |

- **Verdict: fail.** `passes: []`. No candidate reaches 30 bets with a CLV range above 0 at
  any threshold; at 5% and 10% the model's CLV is −4.6% and −4.9%, every range below 0. The
  anchored candidates almost never disagree with FanDuel by 2%: FanDuel prices its team totals
  in line with its own main totals and with Pinnacle's.
- **The model adds nothing beside FanDuel's price:** its blend weight is c = −0.13 (−0.94 to
  +0.78). The anchored candidates' weights are +0.24 (FanDuel) and +0.31 (Pinnacle), both
  ranges across 0.
- **As pre-registered, nothing passes, so the test stops**: no frozen rule, no confirmation
  sample, no app change. Logging continues (lead, 12 Nov): it is cheap and it is the only data
  any later team-goals idea would have.
- This also answers the owner's 12 Nov question for team goals: there is nothing for a Blend
  Lean on team goals to build on, since neither our model nor the anchors carry signal beside
  FanDuel's price.

## Corners: what's left to try (round 13, task 2; plan only, no runs, nothing spent)

**Where things stand.** Rounds 8, 11 and 12 used up both recent seasons for corners: 2024/25
was the bake-off holdout and 2025/26 the recalibration test. Both have been opened, so
neither can judge a new corners model. What we know:
- Each team's corners carry real information (gain over the league average +0.01 to
  +0.05 a line, in every league and on both unseen seasons), but the chances come out
  too spread out. Only the simplest model, shrunk team averages (b), passed the slope
  band on development, and only in E0 and Serie A.
- The match total isn't predictable beyond the league average in any league. The direct
  total model (e) did worst of all, so the home/away correlation is not the main problem.
- No price has ever been tested: football-data carries no corner prices.

**The test season rule.** Any new corners model is tuned on 2017/18–2023/24 (already seen,
fine for development), may then be refitted on everything up to 2025/26, and is judged
only on **2026/27, scored forward**. Two pre-registered options:
- a **mid-season check** on matches up to 31 Jan 2027 (about 170 in D1 and F1, 210–240 in E0, SP1 and I1, 340 in E1; football-data
  publishes corner counts with each result), opened once, with the bake-off's pass rule;
- or the **full season** in late May 2027 (306–552 per league).
The mid-season check is the better use of time: it answers by February. Anything that
passes then still needs the price test below before it could mean money.

**Candidates (all free, data already cached or in football-data):**

| # | Idea | What it tries to fix | Effort | Expected value |
| --- | --- | --- | --- | --- |
| 1 | **Shrink harder, by design.** Team corners for/against with a heavier, pre-registered prior (more pseudo-matches, or an empirical-Bayes prior fitted on earlier seasons). | The over-confidence: (b), the most shrunk model, was the only one near the band. | Small (a parameter of (b)) | **Highest.** It targets the one failure we keep seeing. |
| 2 | **Market game state.** Pinnacle's pre-match 1X2 from football-data turned into an expected goal difference, plus the size of the favourite, as inputs to each team's corners. Favourites camp in the opponent's half and win corners; lopsided matches skew the split. | A sharper "who will dominate" signal than our match model's supremacy, which (d) already uses. | Medium | Medium. Pinnacle prices cover about 50% of 2025/26 but nearly all earlier seasons, so this can still be developed fully. |
| 3 | **Richer style features** from football-data: shots, shots on target, fouls and cards, each for and against over the last 10 matches; and Understat's deep completions and PPDA for the top five leagues (free, already downloaded with xG). | Style: teams that cross and shoot from distance win corners; low-block opponents concede them. | Medium | Medium-low. (d) already had 10-match shots form and was the least calibrated, so more features risk more over-fitting. Pair with idea 1. |
| 4 | **Both teams together** (the lead's (i)): total ~ NB, home share ~ beta-binomial given the total, or a Gaussian copula on NB sides with a fitted negative correlation (−0.16 to −0.23 seen). | The total's spread. | Medium | **Low.** The direct total (e) already modelled the total's own spread and still lost; the total's mean is the problem. Worth it only if ideas 1–3 make the team lines pass. |

Recommended order: 1, then 2 (with 1), then 3 (with 1). 4 only if a team-line model passes.
One bake-off, pre-registered before any code, in the six leagues, on development
2017/18–2023/24, with each finalist frozen before 2026/27 is scored. Effort for 1–3 is
about one round, 0 credits.

**What a price test needs (the owner's call).**
- Pinnacle quotes corners on The Odds API (eu region): match corner totals at 5.4–6.2% and
  corner team totals at 5.8–7.0% (market probe, 9 Oct), all six leagues. Soft books are
  6.6–11%.
- Log them like the team totals: one `/events/{id}/odds` call per match per snapshot, one
  credit per market per region, a look (18–30 h) and a close (≤30 min).
- Credits per month (from the team-total estimate: about 171 a month per credit-per-call for
  one snapshot in five leagues, about 225 with the Championship):
  - corner team totals only, look + close, six leagues: **about 450 a month**;
  - plus match corner totals: about 900 a month;
  - close only, team corners (enough to score a model against Pinnacle's fair close, not
    to test a bet rule's CLV): about 225 a month.
- Sample: about 225 matches a month in six leagues, so 150 priced matches in about three
  weeks and a full test (300+) in about six.
- Best timing: start logging when a model passes the mid-season check (February 2027), or
  earlier if the owner wants the prices on file anyway. Nothing is spent until the owner
  says so.

## Corners bake-off 2 (round 13; lead-approved 10 Oct; pre-registered 2026-10-10, before any code)

**Why.** Rounds 11 and 12 found that each team's corner models carry information but are
too confident, and that the simplest, most shrunk model came closest to calibration. The
lead accepted the plan above: one bake-off of ideas 1–3, developed on 2017/18–2023/24 and
judged once, on 2026/27 matches up to 31 January 2027. 0 credits, no key, no live change.

**Scope.** Each team's corners only: home and away, over 3.5 / 4.5 / 5.5 (six lines), in
E0, SP1, D1, I1, F1 and E1. Match totals are left out (they never beat the league
average). Baseline: (a), the league average NB2, unchanged. The round-11 model (b), shrunk
team averages with 10 pseudo-matches, is printed beside them as a reference, outside the
family.

**Fitting, for every candidate.** The round-11 walk-forward unchanged: refit every 28 days
on the 730 days before each block, at least 1,000 earlier matches, features from earlier
kickoffs only, NB2 dispersion moment-matched on the training window.

**Candidates (the family):**
- **(f) Empirical-Bayes team averages.** As (b), but the shrinkage is estimated on each
  training window instead of fixed: for "for" and "against" separately, k = (average
  within-team variance of a team's per-match ratio) / (variance of the true team ratios,
  method of moments: variance of team means minus the average sampling variance, floored
  at 1e-4). Each team's ratio = (sum + k) / (n + k). Nothing is tuned on outcomes.
- **(g) (f) plus game state from Pinnacle.** NB2 regression per side (the bake-off's
  `NBRegression`, same L2) on log of (f)'s rate plus two features from Pinnacle's early 1X2
  in football-data (margin removed with Shin): log(P(home) / P(away)) and the favourite's
  chance max(P(home), P(away)). A match without Pinnacle early prices gets (f)'s chances.
- **(h) (f) plus style.** NB2 regression per side on log of (f)'s rate plus 10-match form,
  for and against, as log ratios to the league's per-team mean over the year before (as
  `totals.corner_features` does for corners and shots): shots, shots on target, fouls and
  cards (yellow + 2 × red), all from football-data. Understat's deep completions and PPDA
  are left out (not in the cached files; fetching them is a separate job). A match without
  every feature gets (f)'s chances.

**Development (2017/18–2023/24).** Every match from 1 July 2024 on is dropped before
anything is computed (the match model's fit included). Pass, per league × candidate: the
per-match mean log-loss gain over (a) across the six lines has a whole-match bootstrap
range above 0 at the Bonferroni level, AND every line's recalibration slope is within
0.80–1.25. Family: 3 candidates × 6 leagues = **18 tests, 99.722%**.

**Finalist per league:** among the candidates that pass in that league, the one with the
largest development gain (ties: f, then g, then h). **A league where nothing passes has no
finalist and no test** (a change from round 11, whose rule took the best gain even when it
failed).

**Test: 2026/27, kickoffs from 1 July 2026 to 31 January 2027.**
- Locked like the goalscorer forward window: every match from 1 July 2026 is dropped before
  anything is computed unless the run is given a `reason`, which is logged with the time
  (`lab.harness.Holdout`). Nobody has read a 2026/27 corner outcome: rounds 8, 11 and 12
  loaded data only up to 2024/25 or 2025/26.
- **Opened once, not before 3 February 2027** (football-data adds results within a day or
  two). The window ends at kickoffs before 1 February 2027 whenever it is opened.
- Training for the test: the same walk-forward, which by then fits on the 730 days before
  each block (so 2024/25 and 2025/26 count as training data, never as a test).
- Expected matches: about 170 in D1 and F1, 210–240 in E0, SP1 and I1, 340 in E1. A league
  with fewer than 120 scored matches in the window is reported but not judged.
- Pass: the same two conditions, at the Bonferroni level for the number of leagues with a
  finalist (at most 6: 99.167%).
- A pass means team corners can be shown on the match sheet as model estimates, untested
  against any price, and makes the Pinnacle corner price test (about 450 credits a month)
  worth putting to the owner. Nothing else changes.

**Code.** `edge/corners2.py` (reusing `edge/corners.py`); `odds-check.yml`
`task=corners2` with `league` (development) and with `reason` (the February test).

### Corners bake-off 2: development results (2017/18–2023/24; recorded before any test)

Runs: `odds-check.yml` `task=corners2`, commit 7bb70b0, no reason (2026/27 locked), 0
credits, no key: E0 38039635517, SP1 38039636958, D1 38039638336, I1 38039639516, F1
38039640916, E1 38039642433. 18 tests, gain ranges at 99.722%, slope band 0.80–1.25.
Gain = per-match mean log-loss gain over (a) across the six team lines.

| League | Matches | (b) reference | (f) EB team averages | (g) (f) + Pinnacle | (h) (f) + style | Finalist |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 2,660 | +0.0473 (+0.0351 to +0.0595), slopes 0.86–1.00 | **+0.0471 (+0.0348 to +0.0594), slopes 0.86–0.98, pass** | +0.0488 (+0.0351 to +0.0628), slopes 0.77–0.89 | +0.0458 (+0.0323 to +0.0598), slopes 0.73–0.88 | (f) |
| SP1 | 2,660 | +0.0152 (+0.0056 to +0.0248), slopes 0.66–0.74 | +0.0147 (+0.0063 to +0.0230), slopes 0.69–0.79 | +0.0130 (+0.0024 to +0.0236), slopes 0.59–0.69 | +0.0100 (−0.0012 to +0.0212), slopes 0.54–0.66 | none |
| D1 | 2,042 | +0.0303 (+0.0181 to +0.0424), slopes 0.76–0.94 | +0.0294 (+0.0178 to +0.0410), slopes 0.78–0.97 | +0.0297 (+0.0160 to +0.0436), slopes 0.69–0.84 | +0.0261 (+0.0121 to +0.0398), slopes 0.65–0.79 | none |
| I1 | 2,660 | +0.0343 (+0.0242 to +0.0451), slopes 0.84–0.91 | **+0.0340 (+0.0239 to +0.0444), slopes 0.84–0.92, pass** | +0.0344 (+0.0230 to +0.0466), slopes 0.74–0.84 | +0.0309 (+0.0192 to +0.0431), slopes 0.72–0.79 | (f) |
| F1 | 2,485 | +0.0123 (+0.0038 to +0.0207), slopes 0.67–0.85 | **+0.0125 (+0.0059 to +0.0191), slopes 0.84–1.01, pass** | +0.0127 (+0.0032 to +0.0219), slopes 0.62–0.82 | +0.0116 (+0.0016 to +0.0214), slopes 0.60–0.75 | (f) |
| E1 | 3,863 | +0.0090 (+0.0028 to +0.0153), slopes 0.58–0.74 | +0.0099 (+0.0045 to +0.0151), slopes 0.65–0.85 | +0.0097 (+0.0026 to +0.0168), slopes 0.59–0.70 | +0.0069 (−0.0001 to +0.0140), slopes 0.53–0.65 | none |

(f)'s slope per line (home 3.5 / 4.5 / 5.5, away 3.5 / 4.5 / 5.5): E0 0.98 / 0.89 / 0.94,
0.91 / 0.92 / 0.86; SP1 0.69 / 0.77 / 0.79, 0.77 / 0.78 / 0.77; D1 0.78 / 0.79 / 0.79,
0.90 / 0.97 / 0.92; I1 0.89 / 0.91 / 0.88, 0.92 / 0.88 / 0.84; F1 1.01 / 0.89 / 0.98, 0.96 /
0.86 / 0.84; E1 0.74 / 0.65 / 0.78, 0.85 / 0.79 / 0.77. Feature coverage: (g) 99.9–100%,
(h) 98.9–99.4% of scored matches.

- Every candidate beats the league average in every league; (f) and (g) have their gain
  range above 0 everywhere, (h) everywhere but SP1 and E1.
- Only (f) keeps every line's slope in 0.80–1.25, and only in E0, I1 and F1: those three
  have a finalist and a February test. SP1, D1 and E1 have none (D1 misses on its three
  home lines, 0.78–0.79).
- (g) and (h) add a little gain in places but spread the chances out (slopes 0.53–0.89)
  and pass nowhere. Round 11's fixed shrinkage (b, reference) is in band in E0 and I1
  with about the same gain.

### Live corner prices and paper trades (owner's decision, 10 Oct; February test unchanged)

On 10 Oct the owner approved, in the lead session, logging Pinnacle's team-corner prices
live and a corners paper portfolio, in all six live leagues:
- **Prices:** Pinnacle's `alternate_team_totals_corners` (each team's corners; the market
  probe's discovery bodies list it at Pinnacle in all six leagues, one line per team,
  two-sided, median margin 5.8–7.0%). A look 18–30 h and a close ≤30 min before kickoff,
  on the team-total schedule, one `/events/{id}/odds` call per snapshot with
  `bookmakers=pinnacle` and that one market (1 credit). Own monthly cap of 550 credits
  (`corners_live.CORNERS_MONTHLY_CAP`; 500 until the owner raised it on 10 Oct, separate from the team-total test's 800), the
  shared 3,000-credit reserve, a call record per (event, snapshot, market group). Rows in
  `odds_log/<code>_corners_<YYYY-MM>.jsonl` (`market: "team_corners"`), calls in
  `odds_log/corners_calls_<YYYY-MM>.jsonl`. Estimate about 450 credits a month.
- **Paper trades:** model (f) refitted every build on each league's football-data corner
  counts (730 days before the last earlier match, earlier matches only), the model's own
  chance against Pinnacle's quoted price, edge = P(win) × decimal odds + P(push) − 1
  (= p × odds − 1 on a half line) of at least 12%, $10, at most one trade per match, team
  and line (the better of over and under), from a quote downloaded within 3 hours and
  before kickoff. CLV against Pinnacle's de-margined close; settled on football-data's
  corner counts (a whole line that lands exactly is a push). Ledger:
  `paper_trades/<code>_corners_<season>.jsonl`.
- **The February test is unchanged.** Trading these matches live is the owner's explicit
  choice. Its window (2026/27 kickoffs to 31 Jan 2027) stays locked for scoring until 3 Feb
  2027; no live code computes the pre-registered metrics (gain over the league average,
  slopes). The live test reports paper P/L and CLV only. SP1, D1 and E1 have no finalist,
  so their paper trades run model (f) where development found it over-confident.

**DraftKings beside Pinnacle (owner, 20 Oct: "Let's add DraftKings odds for the corner
bets, we'll still keep the Pinnacle track live too").**
- **Prices, same call, same cost.** Each snapshot call now asks
  `bookmakers=pinnacle,draftkings` for the one market. The Odds API bills per market per
  region and counts up to ten named books as one region, so the call stays 1 credit. The
  evidence is our own: the market probe's odds calls (run 37889595473) named ten books from
  the us, eu and au regions and each cost exactly its market count (6, 6, 6, 6, 5, 4). The
  cost is still read from `x-requests-last`, and the cap (550) and the 3,000 reserve are
  checked at `expected_cost` (the dearest two-book call this month, at least 1), so a dearer
  call than expected stops the next one rather than overshooting. Empty calls used to cost
  0 (41 of October's first 165 corner calls); one where only DraftKings answers now costs 1,
  so October's spend moves toward the 1-a-call estimate (~471 a month), not past it.
- **Where DraftKings quotes them.** The same probe's discovery lists
  `alternate_team_totals_corners` at DraftKings in E0, SP1, D1, I1 and F1, priced there at
  one line per team, two-sided, median margin 7.5–8.2% (Pinnacle 6.6–7.0% at the same
  lines in SP1, D1, I1 and F1; Pinnacle wasn't asked in E0). The Championship lists only
  h2h at DraftKings, so its calls return Pinnacle only. DraftKings also listed it in the
  Europa League match on 15 Oct (run 38747744922), which is off.
- **Rows.** Same file and schema, `book: "draftkings"`. Pinnacle's rows are unchanged
  (two-sided only). DraftKings' keep every line it quotes; a one-sided line is stored with
  the missing side, the fair prices and the margin null.
- **Paper strategy "Model (f) 12% vs DraftKings".** The same model, rule, stake and
  freshness as the Pinnacle track, on DraftKings' quoted price; one trade per match, team,
  line and book (ids end `|dk`). Close: DraftKings' own newest quote at the line before
  kickoff, CLV vs its Shin-fair close (`clv_dk`, two-sided closes only), and CLV vs
  Pinnacle's newest quote at the same team line when Pinnacle has it (`clv_pinnacle`).
  Settled exactly like the Pinnacle trades. The portfolio's live section lists both
  strategies (`strategies`, Pinnacle first). The February test is unchanged.

#### Shadow filter: below 60% (owner, 23 Oct; pre-registered in this commit, before any code)

**Why.** On 23 Oct the Pinnacle track's live calibration split its 55 settled trades by the
model's chance given no push:

| Model chance | Trades | Said | Break-even | Won | P/L |
| --- | --- | --- | --- | --- | --- |
| 60–100% | 32 | 66.3% | 55.1% | 53.1% (36–69%) | −$19.40 |
| 50–60% | 23 | 56% | 49% | 57% | +$43.20 |

CLV against Pinnacle's close is the same in both groups (−5.9% and −6.0%), so the split is
most likely noise. The owner still wants a strategy without the 60%+ bets tracked beside
the original, so the difference can be watched. It is a **shadow filter**: no new bets, no
new ledger rows, only a subset of each corner track's real trades.

**The rule.** For each corner track (Pinnacle, DraftKings), keep the trades whose model
chance given no push, `model_p / (1 − p_push)` (`p_push` missing = 0), is **below 0.60**.
Everything else about the trades (stake, odds, close, settlement) is the parent's. Keys
`pinnacle_below60` and `draftkings_below60`.

**When it is judged.** The 0.60 cut-off was chosen after seeing those 55 settled Pinnacle
trades, so it can't be judged on them. `defined_at` is the time of this commit (stored as
a constant in `trades.py`). Only trades **opened at or after `defined_at`** count toward the
verdict; earlier trades are shown in the app, labelled, and never judged.

**What is judged.**
- **Primary:** CLV against Pinnacle's close (`clv_pinnacle`, which both tracks record;
  trades without it are left out of the CLV comparison). Statistic: mean CLV of the
  filtered trades minus mean CLV of all the parent's trades, both on the parent's trades
  opened since `defined_at`. Its 95% range comes from a bootstrap that resamples **matches**
  (all of a match's trades together; 2,000 draws, seed 0, percentile range); each draw
  recomputes both means on the same resampled trades, and a draw with no filtered trade is
  skipped. The DraftKings track also shows the same difference on `clv_dk`, descriptive only.
- **Secondary (descriptive):** ROI and P/L of the filtered set against the parent's, on the
  same trades.
- **Pass:** the primary difference's 95% range lies entirely above 0. Anything else
  (including too few trades for a range) is not a pass.

**Clarification (23 Oct; set before any judged trade settled).** The primary
statistic uses the same trades as the summaries' `clv_pinnacle`: won and lost trades with a
close. Pushes and voids are left out (and counted as `left_out`), matching the summaries.
The code first counted pushes that had a close, so its means could differ from the table's
CLV column. When this was written, data-log held 9 corner trades opened since `defined_at`,
all still open, so no judged result had been seen.

**Review.** At the 8 Dec live corners review (`trig_01SJk1xh2PSaKfKEe6VfHW2m`), with
whatever sample exists then: both tracks, the filtered and full sets' trades, CLV and ROI
since `defined_at`, the primary difference and its range. No live change follows from it
unless the owner decides one after that review. No other cut-off is tried on these trades.

#### Live review, 8 Dec 2026 (lead; read-only, 0 credits; the shadow filter's single judged read)

Data-log as of 8 Dec 14:58 UTC (`f09dfc5b`). Every corner trade opened up to then: 361 on the
Pinnacle track, 164 on DraftKings'. The ledgers were folded with `paper.load_corner_ledger`.
Profit and ROI are per $10 stake on won and lost trades. CLV is `clv_pinnacle`, against
Pinnacle's de-margined close, on won and lost trades with a value. Ranges are 95%, from 2,000
draws resampling matches (seed 0). "On time" leaves out closes that are the look itself
(`close_snapshot` "look", from before PR #254) and closes taken more than 20 min before kickoff
(the 7–16 Nov goalscorer-run closes). Trades with no Pinnacle quote at their line
(`close_missing`) have no CLV.

| Track, leagues | Trades | W–L (push, void, open) | Profit | ROI (range) | CLV, all closes (range) | CLV, on time (n) | Beat the close |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pinnacle, pooled | 361 | 176–180 (0, 1, 4) | −$240.70 | −6.8% (−16.8 to +3.8) | −5.96% (−6.25 to −5.67) | −5.89% (273) | 2.3% |
| Pinnacle, E0/I1/F1 (passed development) | 133 | 75–58 | +$87.60 | +6.6% (−12.2 to +23.4) | −5.97% (−6.43 to −5.49) | −5.85% (98) | 2.4% |
| Pinnacle, SP1/D1/E1 (over-confident) | 166 | 81–80 (0, 1, 4) | −$81.50 | −5.1% (−21.1 to +11.1) | −5.59% (−6.03 to −5.15) | −5.41% (114) | 2.6% |
| Pinnacle, E2/E3 (never tested) | 62 | 20–42 | −$246.80 | −39.8% (−61.6 to −17.3) | −6.85% (−7.41 to −6.29) | −6.86% (61) | 1.6% |
| DraftKings, pooled | 164 | 96–68 | +$165.80 | +10.1% (−4.7 to +25.3) | −6.47% (−7.06 to −5.88) | −6.35% (115) | 2.8% |
| DraftKings, E0/I1/F1 | 98 | 55–43 | +$50.60 | +5.2% (−13.9 to +24.5) | −6.32% (−7.09 to −5.53) | −6.26% (74) | 4.5% |
| DraftKings, SP1/D1 | 66 | 41–25 | +$115.20 | +17.5% (−7.7 to +42.7) | −6.70% (−7.60 to −5.90) | −6.52% (41) | 0.0% |

Per league, CLV against Pinnacle's close (all closes):

| League | Pinnacle track: trades, CLV, profit | DraftKings track: trades, CLV, profit |
| --- | --- | --- |
| E0 | 47, −5.65%, +$99.10 | 35, −5.63%, +$115.60 |
| SP1 | 52, −5.74%, +$23.00 | 39, −6.10%, +$88.10 |
| D1 | 37, −6.92%, +$40.80 | 27, −7.54%, +$27.10 |
| I1 | 47, −6.02%, −$19.30 | 33, −7.03%, −$48.00 |
| F1 | 39, −6.28%, +$7.80 | 30, −6.46%, −$17.00 |
| E1 | 77, −4.83%, −$145.30 | – |
| E2 | 28, −7.07%, −$112.20 | – |
| E3 | 34, −6.67%, −$134.60 | – |

- **The closes.**
  - Pinnacle track: 342 of 356 won or lost trades have a CLV. 22 of them are a "close = look",
    47 were taken over 20 min before kickoff, and 14 have no Pinnacle quote at the line.
  - DraftKings track: 143 of 164, with 10 close = look, 18 early and 21 missing.
  - Leaving out the bad closes moves no CLV by more than 0.2 points.
- **CLV is below 0 in every league on both books**, every range below 0, at roughly the margin
  (5–7%). Under 3% of trades beat the close. The profit on DraftKings' track (+$165.80) is luck:
  its CLV is −6.5%, worse than Pinnacle's track.
- **DraftKings' own close** (`clv_dk`, descriptive): −7.37% on 152 trades.

**The shadow filter "below 60%", judged once** (trades opened from 23 Oct 08:39 UTC,
`paper.variant_since`, exactly as pre-registered):

| Track | Trades since | Kept (below 60%) | CLV all | CLV kept | Difference (95% range) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Pinnacle | 293 (275 with CLV, 14 no value) | 102 (92 with CLV) | −5.98% | −6.18% | **−0.20 pts (−0.65 to +0.28)** | **not a pass** |
| DraftKings | 161 (140 with CLV, 21 no value) | 54 (43 with CLV) | −6.47% | −6.08% | **+0.39 pts (−0.52 to +1.34)** | **not a pass** |

- **Secondary, descriptive:**
  - Pinnacle: all trades −$257.40 (ROI −8.9%), below 60% −$260.70 (−25.8%).
  - DraftKings: all +$140.00 (+8.7%), below 60% +$40.90 (+7.6%).
- **On on-time closes only:** Pinnacle −0.28 pts (−0.77 to +0.21), DraftKings +0.40 pts (−0.72 to +1.51).
- No other cut-off is tried. The filter adds nothing, as the 23 Oct split suggested (CLV −5.9%
  and −6.0% then).

**Credits:** 428 corner credits in October, 583 in November, 171 to 8 Dec. All are far under the
20,000 cap. About 1 credit a call; empty calls 51, 14 and 7.

**Reading.** With 520 settled trades, ROI is still mostly luck, which its ranges show. CLV is the
measure, and it says the 12% rule on model (f) buys at about the margin's worth below Pinnacle's
close everywhere: −5 to −7%, with almost no trade beating the close. That agrees with the 8 Nov
Task 1 read (−5.8% Pinnacle, −6.6% DraftKings). The leagues where (f) passed development
(E0/I1/F1) are no better than the rest. E2/E3, never tested, are the worst on CLV (−6.9%) and
ROI (−40%). The February locked test (3 Feb 2027) is separate and unchanged. No live change was
made at this review; the owner decides.

### League One and League Two added at Pinnacle (24 Oct; owner pre-approved 20 Oct)

Pinnacle's discovery listed `alternate_team_totals_corners` in League One and League Two on
24 Oct (`odds-check.yml` run 40088231180, 4 credits; DraftKings lists only h2h there; details
in docs/leagues.md "League One and League Two check"). Both join the live corner test with
the same model (f), the same fixed 12% rule and the same paper strategy and below-60% shadow,
at Pinnacle only: `corners_live.LEAGUES` has eight leagues, `PINNACLE_ONLY` = E2, E3. The
corner cap is 750 a month (550 until 24 Oct); estimate 674 / 638 / 716 for Oct / Nov / Dec
(average 676; `backfill.yml` run 40089304166). Settlement is unchanged: football-data's HC/AC
first, else ESPN's `wonCorners` (eng.3, eng.4). Model (f) fits on 1,102 and 1,104 matches
but was never tested in these leagues, so it carries no backtest there. **Listed is not
priced**: the first snapshots may come back with no lines, which the call record shows as
0-row calls at 1 credit each; after six in a row over two or more runs, that league's
snapshot kind (looks or closes, counted apart) pauses for 7 days
(`corners_live.paused_leagues`; League One and League Two only).

## Historical corner prices probe (owner-approved 50-credit cap, 11 Oct; probe only, no backtest)

The question: do The Odds API's historical endpoints carry Pinnacle's team-corner prices
(`alternate_team_totals_corners`, the market logged live since round 14)? If they do, a
priced corners backtest of model (f) follows in the three leagues where it passed bake-off
2 (E0, I1, F1). That backtest is a later step with its own decision; this probe only
answers availability and prices the backtest.

- **Code:** `edge/corner_history.py`, CLI `soccer-stats corner-history-probe --cap N`,
  `odds-check.yml` `task=corner-history` with `cap` (0 = dry run: no calls at all; the key
  is passed to this task only to make the paid calls; the task never pushes).
- **Probe points** (one match each): E0 2025/26 (first Saturday kickoff in February 2026),
  E0 2023/24 (March 2024: how far back the market goes; historical additional markets
  start around May 2023), I1 2025/26 (February 2026), F1 2024/25 (March 2025). The
  Saturday kickoff comes from the cached football-data file (a fixed fallback date
  without one).
- **Calls per point:** one historical events call (`/historical/sports/{sport}/events`,
  1 credit) 24 hours before that kickoff; one historical event-odds call for the listed
  match nearest the kickoff, at its kickoff minus 24 hours, `markets=
  alternate_team_totals_corners`, `bookmakers=pinnacle`, `regions=eu` (10 credits for one
  market and one book; an empty snapshot costs less). Then, only if the cap still allows,
  one more odds call on the E0 2025/26 match 15 minutes before kickoff (does a close
  exist?). With every point priced, the four points cost 44 and the close (10) doesn't fit
  under 50; it runs only if some snapshot came back empty or cheaper.
- **Guards:** `player_goal_odds.CappedBudget` (no call whose maximum cost would pass the
  cap or leave under 3,000 credits on the shared key; cost counted from
  `x-requests-last`). Bodies cached in `data/raw/corner_history/` (and copied into the
  job's 7-day artifact), so a rerun costs nothing. The key reaches no log line, body or
  file: failures log the exception type, API messages are redacted.
- **Report:** per point the event found, the snapshot timestamp returned, whether
  Pinnacle's team-corner quotes came back, lines per team, both sides present, margin
  (1/over + 1/under − 1) and credits counted; the projected backtest cost; a verdict
  (available / partly available, naming the seasons / not available). One
  `CORNER_HISTORY_JSON` line holds everything.
- **Projected backtest cost** (per league E0, I1, F1 and season 2023/24–2025/26): matches
  from the cached football-data files (else 380, or 306 for Ligue 1) × the measured cost
  per odds call, for (a) one look snapshot about 24 h before kickoff and (b) look plus
  close (15 min before), plus one events call (1 credit) per distinct kickoff date and
  snapshot. Dry run (`odds-check.yml` run 38119430417, cap 0, no calls; matches from the
  cached files except I1 and F1 2023/24, which use the standard counts), at the nominal 10
  credits a call: about 3,910–3,935 a league-season for the look in E0 and I1 and
  3,150–3,160 in F1 (look + close twice that); per season about 11,000 for the three
  leagues; all nine league-seasons (3,198 matches) 32,994 for the look and 65,988 for look
  plus close, against about 22,000 credits on the shared key. The backtest would have to be cut down (one league, or one season, or the
  look only) to fit; that is the next decision, not this one. The historical bulk odds
  endpoint takes featured markets only, so team corners need one event-odds call a match
  and snapshot.

### Historical corner prices probe: result and the owner's decision (11 Oct)

- **Run:** `odds-check.yml` run 38119813128 (`task=corner-history`, `cap=50`, from
  `claude/soccer-stats-scaffold` at cf7008b), 06:59 UTC. **4 credits spent** (four events
  calls at 1 credit each; every odds call came back empty and cost 0); balance 22,102 →
  22,098.
- **Every point empty.** HTTP 200, a snapshot within 5 minutes of the time asked, and no
  bookmaker at all for `alternate_team_totals_corners` with `bookmakers=pinnacle`:
  - E0 2025/26, Manchester United v Tottenham Hotspur (7 Feb 2026), the look (24 h before)
    and the close (15 min before);
  - E0 2023/24, Brentford v Chelsea (2 Mar 2024);
  - I1 2025/26, Genoa v Napoli (7 Feb 2026);
  - F1 2024/25, Saint Etienne v Nice (1 Mar 2025).
  - The events lists themselves came back (18–21 matches each), so the empty replies are
    about the market, not the match ids.
- **Verdict: not available.** The Odds API's history carries no Pinnacle team-corner
  prices at any point tried, so a priced historical backtest of model (f) against
  Pinnacle can't be bought (the projection above is moot). Other books' historical corner
  prices were not tried: they carry larger margins and no sharp reference.
- **Owner's decision (11 Oct, lead session):** "let's just do live corners test on all
  leagues and see". No historical backtest; the live test (section above: model (f), 12% on
  its own chance vs Pinnacle's quoted price, $10, one trade per match, team and line, all
  six live leagues, CLV vs Pinnacle's de-margined close) is the priced test. Nothing in the
  live code changes. The app's Team corners backtest stays the research view (model
  accuracy, no money).
- **Reading the live test:** under a few hundred settled bets the P/L is mostly luck, so
  CLV against Pinnacle's close is the main sign. Judge E0, I1 and F1 (where (f) passed
  development) apart from SP1, D1 and E1 (no finalist; (f) over-confident there). Review
  armed for 8 Dec 2026 (lead session, `trig_01SJk1xh2PSaKfKEe6VfHW2m`): trades, ROI and CLV
  with 95% ranges per league, credit use against the 550 cap, settlement working. The
  February test (3 Feb 2027, model accuracy on 2026/27 kickoffs to 31 Jan) stays locked and
  separate.

## Cup corners model (owner, 20 Oct; pre-registered 2026-10-20, before any code or run)

**Why.** The owner (20 Oct): "build cross league models for corners so we can track UCL,
UEL, and Conference League." Model (f) (`corners_live.TeamCornersF`) rates each club only
against its own league, so it can't price a cup match between clubs from two leagues. This
section fixes the candidates, data, scoring and pass rule before any code is written or
any cup corner count is read. 0 credits, no key: football-data and ESPN are free, and
everything runs in GitHub Actions from branch `lead/cup-corners`, printing only (log and a
7-day artifact; nothing is pushed to data-log; no live change).

**Scope.** Each team's corners in a cup match, home and away, over 3.5 / 4.5 / 5.5: the six
team lines of bake-off 2. All three cups: Champions League (UCL), Europa League (UEL),
Conference League (UECL), each with its qualifying rounds (ESPN's `*_qual` slugs) counted
under that cup. No match totals, no prices (The Odds API's history has no team-corner
prices: the 11 Oct probe above), so this tests the model's chances only; a live paper test
would be the priced test, in a follow-up.

**Data.**
- *Domestic corners:* football-data's main-division season files (`cups.FD_MAIN`: E0–E3,
  EC, SC0–SC3, SP1–SP2, D1–D2, I1–I2, F1–F2, N1, B1, P1, T1, G1), HC/AC, seasons
  2022/23–2025/26 for the evaluation. The extra all-season files (`AUT`, `SWZ`, `DNK`,
  `NOR`, `SWE`, `POL`, `ROU`, `FIN`, `IRL`) are expected to carry no HC/AC; the coverage
  check below says. Their club names are still loaded, so that a club from Austria maps to
  Austria (no corner data) instead of a near spelling elsewhere.
- *Cup matches and corners:* ESPN's scoreboards (`cups.season_calendar` through
  `cup_model.european_events`, main and qualifying slugs of all three cups) and each finished
  match's summary (`wonCorners` per team, read with `espn_results.summary_corners`). Seasons
  2022/23 and 2023/24 are history only (they feed the windows); **2024/25 and 2025/26
  (qualifying included) are scored**: kickoffs from 1 June 2024 to 30 June 2026.
  **2026/27 cup corner counts are never scored here** (they stay free for a later forward
  check); 2026/27 summaries are read only to count which current clubs would get a
  chance (below). Each summary's corner counts are cached for good once the match is final
  (`data/raw/cups/corners/`, a few bytes per match).
- *Club mapping:* ESPN names to football-data clubs with `cups.match_team` (aliases, exact
  normalized names, word containment, close spellings; `DENY`), the cup model's matcher,
  against every main and extra file's clubs. A club is keyed by country and football-data
  name, so a promoted or relegated club keeps one identity; at each fit its domestic league
  is the league of its latest domestic match with corner counts before the fit time.

**Fitting (every candidate): walk-forward, weekly.** A fit at every Monday 00:00 UTC with
a cup match that week (as `cup_model.walk_forward`), on matches before that Monday only:
domestic matches dated before it, cup matches kicked off before it, each league's window
the 730 days before its last earlier match (model (f)'s window, at least 300 matches with
corner counts, else that league's clubs are unrated), the cup window the 730 days before
the fit. No tuning on outcomes; every constant below is fixed here.

**Baseline (a): the cup average.** Each cup's mean home and away corners over its earlier
matches with corner counts in the window (qualifying included); NB2 dispersion
moment-matched per side (`corners.mom_alpha`) on those rows. A cup with fewer than 50
earlier rows uses the three cups pooled. Neutral venue (ESPN's `neutralSite`, the finals):
both sides get the average of the home and away means.

**Candidates (the family).**
- **(i) Cross-league (f), no league offsets.** Each club's for/against corner ratios from
  model (f) fitted on its own domestic league at the fit time (`TeamCornersF`, unchanged:
  ratios to the league's home/away means, empirical-Bayes shrinkage estimated on the
  window). A cup match: mean home corners = s(cup, home) × F(home club) × A(away club),
  mean away corners = s(cup, away) × F(away) × A(home), where s(cup, venue) = Σ corners /
  Σ F×A over that cup's earlier rows with both clubs rated (one Poisson scale per cup and
  side; under 50 rows, the three cups pooled). NB2 dispersion per side moment-matched on
  those rows. Neutral venue: both sides use the average of the two scales.
- **(j) (i) plus league offsets.** As (i), plus a corners-for offset o(L) and a
  corners-against offset d(L) per domestic league, so that a club's ratios count less when
  its league is weak: log mean = log s(cup, side) + log F + log A + o(L of the club taking
  the corners) + d(L of the club conceding them). The offsets have a Normal(0, 0.2²)
  prior on the log scale and are fitted (with the six cup scales, unpenalized) by
  maximum a posteriori on the earlier cup rows with both clubs rated: the cup matches tie
  the leagues together. Fewer than 200 such rows: (j) gives (i)'s chances. Dispersion as
  in (i), on (j)'s means.
- **(k) Coverage extension: (j) plus cup-only ratings.** A club with no domestic corner
  data at the fit time (its league has no HC/AC, e.g. Austria, Czechia, Croatia, Cyprus)
  gets ratios from its own earlier cup matches with corner counts in the window: per match,
  r_for = its corners / (s(cup, side) × the opponent's against term from (j)), r_against =
  corners conceded / (s(cup, other side) × the opponent's for term), where an opponent
  without a domestic rating counts as 1; its ratio = (Σ r + k) / (n + k), with k from
  `corners2.eb_shrink` over all such clubs' rows in the window (for and against apart), and
  no league offset. It needs at least 4 such matches, else it is unrated. Domestically rated
  clubs use (j)'s terms unchanged.

**No rating, no chance (the fallback, live and here).** A match where either club is
unrated (no domestic corner data and, under (k), fewer than 4 earlier cup matches with
corner counts) gets no model chance. In the live follow-up such a card would carry no
`corners` block, so no corner paper trade could open on it, as the match model's odds-only
cards (`no_model`) do.

**Scoring.**
- *Sets.* (i) and (j) are scored on set D: matches where both clubs have a domestic rating
  at the fit time. (k) is scored on set X: matches it rates where at least one club is
  rated only from cup matches (on set D, (k) = (j) by construction). The baseline is
  scored on the same matches as each candidate. Matches with a missing corner count are
  dropped before anything (counted).
- *Per line* (bake-off 2's `corner_recal.score`, unchanged): log-loss gain over (a), and
  the recalibration slope (logistic fit of the outcome on logit(p)).
- *Groups:* UCL, UEL, UECL (each with its qualifying rounds) and the three pooled.
- *Family:* 3 candidates × 4 groups = **12 tests, gain ranges at 99.583%** (Bonferroni),
  whole-match bootstrap of the per-match mean gain across the six lines.
- *Pass, per candidate and group:* the gain range is above 0 **and** every one of the six
  lines' slopes is within 0.80–1.25. A group with fewer than 120 scored matches is
  reported, not judged (bake-off 2's minimum).

**Reading the result.**
- A cup gets a corner model if (i) or (j) passes in that cup: its finalist is the passing
  one with the larger gain (ties: (i), the simpler). A cup that isn't judged (under 120
  matches) follows the pooled result. A cup where neither passes gets no corner model, and
  no corner trades follow.
- Clubs without domestic corner data get chances only where (k) passes in that cup (or
  pooled, if the cup isn't judged); otherwise they stay unrated.
- Whatever passes is model accuracy only, against a simple average, never against a price:
  a pass makes a live paper test (Pinnacle's cup team corners, where listed) worth putting
  to the lead and owner, nothing more.

**Coverage check first (counts only; recorded below before the scoring run).** One run
(`odds-check.yml` `task=cup-corner-coverage`) prints, without fitting or scoring anything:
football-data's HC/AC coverage per main and extra file and season; per cup and season,
the finished matches and how many summaries carry both corner counts; the cup clubs mapped
to a corner league, to a file without corners, or to nothing; and, per cup, how many
2026/27 league-phase clubs have domestic corner data. The scoring run (`task=cup-corners`)
comes after that count is written here.

**Also printed (estimate, 0 credits):** the live corner-snapshot cost per month for each
cup on ESPN's 2026/27 calendar (a look 18–30 h and a close ≤30 min before kickoff, one
`/events/{id}/odds` call each with `bookmakers=pinnacle,draftkings` and one market: 1
credit; `corners_live.estimate`), and the DraftKings h2h cost for the Europa and Conference
League (`cups.live_estimate`), since today's corner fetch takes event ids from each
league's cached DraftKings body.

**Code.** `src/soccer_stats/cup_corners.py` (the model with `corners_live.add_model`'s card
shape `corners = {model, home: {mean, cdf}, away: {mean, cdf}}`, the walk-forward and the
report); CLI `soccer-stats cup-corners` (`--coverage-only`); `odds-check.yml`
`task=cup-corner-coverage` and `task=cup-corners` (no key, never pushes, cache
`cup-corners-*` for the ESPN corner counts).

### Cup corners: coverage check (counts only; recorded before the scoring run)

Runs: `odds-check.yml` `task=cup-corner-coverage` from `lead/cup-corners`, no key, 0
credits: **39387711656** (07:37 UTC, commit 7c628bc; 4,046 ESPN summaries fetched, none
failed, all cached for good in `cup-corners-*`) and **39388646723** (07:46 UTC, commit
b4747c4; every summary from the cache, plus the club-name check). Neither run fits or
scores anything.

**football-data corner counts.** Every main division carries HC/AC for 2022/23–2026/27
(99–100% of played matches; Turkey 2022/23 313 of 342) except the National League (EC),
which has them only from 2026/27. **None of the nine European extra files** (Austria,
Switzerland, Denmark, Norway, Sweden, Poland, Romania, Finland, Ireland) has HC/AC, as
expected. So 22 leagues can rate clubs domestically: B1, D1, D2, E0–E3, EC, F1, F2, G1,
I1, I2, N1, P1, SC0–SC3, SP1, SP2, T1.

**ESPN corner counts (both teams' `wonCorners`), finished matches, main + qualifying:**

| Cup | 2022/23 | 2023/24 | 2024/25 (scored) | 2025/26 (scored) | 2026/27 (not scored) |
| --- | --- | --- | --- | --- | --- |
| UCL | 146 of 213 | 175 of 214 | 216 of 280 | 207 of 281 | 126 of 126 |
| UEL | 147 of 175 | 151 of 175 | 218 of 269 | 189 of 271 | 116 of 116 |
| UECL | 140 of 414 | 142 of 418 | 153 of 409 | 409 of 409 | 276 of 276 |

ESPN's older summaries miss corner counts mostly in the qualifying rounds (the Conference
League's 2022/23–2024/25 qualifiers almost entirely; its main competition is complete).
Those matches are dropped, as pre-registered.

**Clubs.** Per season, of the clubs in each cup (main + qualifying), those in a corner
league / in a file without corners / on no football-data file: UCL 32–36 / 11–12 / 34–36
of 78–82; UEL 27–28 / 9–19 / 20–33 of 57–77; UECL 15–26 / 27–32 / 118–123 of 164–179. So
(i) and (j) can only cover matches between clubs from the 22 corner leagues; everything
else rests on (k) or gets no chance.

**2026/27 league phase, clubs with domestic corner data:** UCL **29 of 36** (no corners:
Bodo/Glimt, LASK, Viking; not on football-data: Sabah, Shakhtar, Slavia Prague, Slovan
Bratislava); UEL **21 of 36**; UECL **13 of 36**.

**Name check (before scoring).** The first run left Heart of Midlothian (SC0 "Hearts") and
Sint-Truidense (B1 "St Truiden") unmapped; the second run's list of unmapped clubs with a
near name in a corner league held only genuinely different clubs (Sparta Prague, Lincoln
Red Imps, Inter d'Escaldes, Santa Coloma, ...), and of the eleven loose matches one was
wrong: Arsenal Tivat (Montenegro) had matched Arsenal. Fixed in `cup_corners.CORNER_ALIASES`
and `CORNER_DENY` (local: `cups.ALIASES`, which the live Champions League model reads, is
unchanged). These are data fixes made from names only, before any score.

**One clarification of the scored window (before scoring).** The pre-registration says
"2024/25 and 2025/26 (qualifying included)" and "kickoffs from 1 June 2024 to 30 June
2026". Qualifying for the next season starts in late June, so late-June 2026 matches are
2026/27 qualifiers, which the same text says are never scored. The scoring run therefore
takes kickoffs in that window **and** in seasons 2024/25 or 2025/26 (a season starts in
June, `cup_corners.season_of`); June 2024's preliminary round counts as 2024/25.

**Cost of the live follow-up (estimate, 0 credits; ESPN's 2026/27 calendar, main
competition from August; qualifying is over).** Corner snapshots, a look 18–30 h and a close
≤30 min before kickoff, one `/events/{id}/odds` call each (`bookmakers=pinnacle,draftkings`,
one market = 1 credit):
- UCL 288 a season (Sep 36, Oct 72, Nov 72, Dec 36, Jan 72; the knockouts' fixtures aren't
  on ESPN yet, so the season figure is the league phase), UEL 288 (same months), UECL 216
  (Oct, Nov, Dec 72 each). **About 216 a month for all three in October and November.**
- Event ids: today's corner fetch reads them from each league's cached DraftKings body.
  The Champions League already has its DraftKings fetch. The Europa and Conference League
  would need either their DraftKings h2h (matchday rule, 1 credit a refresh: UEL 221 a
  season, about 48–52 a month; UECL 164, about 56 a month; this run's estimate) or the
  free `/events` list.

### Cup corners: results and verdict (the one scoring run, 20 Oct)

Run: `odds-check.yml` `task=cup-corners`, **39389328073** (07:51 UTC, commit 642be3e, after
the coverage record above), no key, **0 credits**. Weekly walk-forward on 2024/25 and
2025/26 (qualifying included), every fit on earlier matches only. 1,392 matches with both
corner counts: 486 in set D (both clubs rated domestically), 593 in set X (at least one
club rated from cup matches only), 313 with no chance (a club with neither, mostly
Conference League qualifiers). Gain = per-match mean log-loss gain over the cup average
across the six team lines; ranges at 99.583% (12 tests); slope band 0.80–1.25; at least
120 matches to be judged.

| Candidate (set) | Group | Matches | Gain (99.583% range) | Slopes | Pass |
| --- | --- | --- | --- | --- | --- |
| (i) cross-league (f), no offsets (D) | UCL | 280 | −0.0116 (−0.0372 to +0.0127) | 0.02–0.46 | no |
| | UEL | 170 | −0.0431 (−0.0809 to −0.0077) | −0.49–0.12 | no |
| | UECL | 36 | +0.0238 (−0.0961 to +0.1508) | −0.40–0.84 | not judged |
| | all | 486 | −0.0200 (−0.0416 to +0.0010) | −0.10–0.34 | no |
| (j) (i) + league offsets (D) | UCL | 280 | +0.0190 (−0.0083 to +0.0460) | 0.45–1.18 | no |
| | UEL | 170 | −0.0026 (−0.0389 to +0.0335) | 0.15–0.77 | no |
| | UECL | 36 | +0.0320 (−0.1005 to +0.1592) | −0.25–1.15 | not judged |
| | all | 486 | +0.0124 (−0.0105 to +0.0347) | 0.44–0.94 | no |
| (k) (j) + cup-only ratings (X) | UCL | 133 | +0.1023 (+0.0547 to +0.1529) | 1.11–1.96 | no (slopes) |
| | UEL | 212 | +0.0258 (−0.0080 to +0.0598) | 0.56–1.14 | no |
| | UECL | 248 | +0.0268 (−0.0302 to +0.0782) | 0.27–0.60 | no |
| | all | 593 | +0.0434 (+0.0143 to +0.0711) | 0.56–0.82 | no (slopes) |

**What it means, in plain English.**
- **Domestic corner ratings don't carry into Europe on their own.** (i), which takes each
  club's league corner ratios at face value, is worse than simply guessing the cup average
  (pooled −0.020; the Europa League's range is below 0), and its chances barely track what
  happens (slopes near 0): a club that wins many corners against its own league's weaker
  sides doesn't win as many against European opposition.
- **Adjusting for league strength helps but isn't enough.** (j)'s league offsets turn the
  loss into a small gain (pooled +0.012), but the range includes 0 in every cup and pooled,
  and pooled its chances are too spread out on four of the six lines (home 4.5 and 5.5,
  away 3.5 and 4.5: slopes 0.44–0.60).
- **Rating clubs from their own cup matches carries some information** (pooled (k) +0.043,
  range above 0; Champions League +0.102), but the chances are mis-scaled: too timid in the
  Champions League (slopes 1.1–2.0) and too bold in the Conference League (0.27–0.60). It
  fails the slope band everywhere.

**Verdict, per cup (the pre-registered reading):**
- **Champions League: no corner model.** Neither (i) nor (j) passes (judged on 280 matches);
  (k) fails on calibration.
- **Europa League: no corner model.** Neither passes on 170 matches; (j) is no better than
  the cup average.
- **Conference League: no corner model.** Only 36 matches have two domestically rated clubs,
  so it follows the pooled result, which fails.
- **Pooled: nothing passes.** So no cup club gets a corner model chance under the rule as
  written, cup-only clubs stay unrated, and no corner trades follow.

**2026/27 league-phase clubs that a fit at 20 Oct would rate** (descriptive, since nothing
passed): UCL 29 of 36 domestically plus 7 from cup matches only (Bodo/Glimt, LASK, Sabah,
Shakhtar, Slavia Prague, Slovan Bratislava, Viking), none unrated; UEL 21 plus 14, one
unrated (Torreense); UECL 13 plus 23, none unrated. With no candidate passing, **none of
them gets a model chance** today.

**What this changes.** Nothing live: the cups' cards carry no `corners` block and no corner
trades open there. A live Pinnacle cup-corner paper test (about 216 credits a month for the
three cups in October and November, plus 48–56 a month each for the Europa and Conference
League's DraftKings h2h or the free events list for event ids) would have no model to trade
on; it could only log prices. The closest candidate is (j) pooled, which is over-confident
in the middle of the range; a per-cup recalibration (as round 12 tried domestically) or
fewer, larger-sample offsets would be a new pre-registered idea, judged on a 2026/27
forward window (cup corner counts from July 2026 were not scored here), and is for the
lead and owner to decide.

## Corners: Task 1 read (corners team, 8 Nov 2026; read-only, 0 credits)

The live record from data-log at 2026-11-08 07:18 UTC (`paper_trades/*_corners_2627.jsonl`,
open plus update events; `odds_log/*_corners_2026-1*.jsonl`). Ranges are 95%, resampling
matches (2,000 draws). CLV = entry odds × Pinnacle's Shin-fair close − 1. "Luck" = P/L minus
the P/L the CLV implies (stake × CLV). Descriptive throughout; the under-60% filter's judged
read stays the 8 Dec review.

| Track | Trades | Settled (W–L) | P/L | ROI | CLV vs Pinnacle's close | Beat close | P/L the CLV implies | Luck |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pinnacle, all (from 10 Oct) | 193 | 186 (96–90) | −$37.50 | −2.0% (−16.6 to +12.5) | −5.8% (−6.2 to −5.4) | 2% | −$108 | +$71 |
| DraftKings, all (from 20 Oct) | 71 | 64 (41–23) | +$139.00 | +21.7% (−1.7 to +43.2) | −6.6% (−7.5 to −5.7) | 3% | −$41 | +$162 |
| Pinnacle under 60%, since 23 Oct | 45 | 43 (14–29) | −$138.90 | −32.3% (−61.5 to −1.3) | −6.1% (−6.8 to −5.2) | 2% | −$26 | −$113 |
| DraftKings under 60%, since 23 Oct | 21 | 19 (12–7) | +$58.60 | +30.8% (−13.6 to +74.7) | −7.0% (−8.8 to −4.9) | 6% | −$13 | +$60 |

- **Every league's CLV range is below 0 at both books:** −5.1% (E1) to −7.0% (E2) at
  Pinnacle, −5.6% (E0) to −7.1% (SP1) at DraftKings.
- **P/L by league at Pinnacle:** E0 +$51.5, F1 +$60.9, D1 +$35.2, I1 +$12.6, SP1 −$31.4,
  E1 −$72.0, E2 −$81.7 (1–9) and E3 −$12.6.
- **P/L by league at DraftKings:** E0 +$60.9 (9–2), SP1 +$33.6, D1 +$24.3, I1 +$11.1 and
  F1 +$9.1.
- **The DraftKings profit is the matches', not the book's.**
  - 58 of DraftKings' 64 settled trades are the same team, line and side as a Pinnacle
    trade, with the same result every time.
  - On those 58, DraftKings made +$121.3 and the Pinnacle twins +$125.9. DraftKings' price
    was 1.3 cents worse on average.
  - The Pinnacle track trails only because it also bets E1–E3 (−$166) and started ten days
    earlier.
- **CLV = margin + movement.** Against Pinnacle's fair price at entry, the bets start at
  −6.2% (Pinnacle's overround is about 6.5%) or −6.8% (DraftKings' is about 8.2%). By
  kickoff Pinnacle's price has moved our way:
  - by +0.37% (−0.00% to +0.75%) on Pinnacle trades; 31% moved our way and 17% against;
  - by +0.2% (−0.6% to +1.0%) on DraftKings trades.
  This was seen on the trades before "Corner price moves" (below) was written, so that test
  is not blind to it.
- **DraftKings never beats Pinnacle's fair price.** On 535 lines both books quote:
  - DraftKings' better side beats Pinnacle's fair chance on 0.9% of lines, and never by 2%;
  - its over is worse than Pinnacle's 84% of the time, and its under 57%;
  - no DraftKings line in the log is one-sided.
- **Splits** (every range crosses 0):
  - unders 169 trades, overs 81;
  - home sides +$167, away −$67;
  - look snapshot +$146, close −$44;
  - no pattern by odds or model-chance band;
  - CLV is flat at −5% to −7% in every cut.
- **Volume:**
  - about 45 Pinnacle and 20 DraftKings trades a week;
  - 182 settled team-match outcomes in 148 matches (DraftKings: 51 matches);
  - 634 corner calls, 581 credits in 29 days.
  A +5% ROI would need about 1,500 bets to show.
- **Not used for development:** these figures read E0/I1/F1 2026/27 paper results, which
  are already in the app. Bake-off 2's test is frozen, so they change nothing there, and no
  model or filter is tuned on them before 3 Feb 2027.

**For the owner.** The DraftKings corner profit is real on paper, but it isn't coming from
DraftKings or from the model: the Pinnacle track placed the same bets and won the same amount
on them. Every corner bet starts about 6% behind because of the margin, and the model's picks
win back only about 0.4% of that before kickoff. A real edge needs a bookmaker that pays more
than Pinnacle's fair price.

## Corner-market discovery (corners team; lead's cap 20 credits, 8 Nov; written before any call)

**Question.** Which books on The Odds API quote corner markets, at what margins, and how often
does a book's better side beat Pinnacle's Shin-fair price at the same line at the same
moment? Markets: team corners, match total corners, corner handicaps and first-half corners.
This is the only route past the margin above. Prices only; no result is read.

**Design** (`edge/corner_markets.py`; `odds-check.yml` `task=corner-markets`, `cap`; run from
the default branch):
- **Discovery.** For each corner league (E0, SP1, D1, I1, F1, E1, E2, E3): the free events
  list, then one markets-discovery call on the soonest upcoming match (regions us, uk, eu, au;
  1 credit each; 9 Oct's probe billed 1).
- **Priced calls.** In the first three leagues whose discovery lists a corner key, one odds
  call on that match:
  - every corner key, in this order: team, match total, handicap, then the first-half ones;
    trimmed to an even share of the credits left;
  - at Pinnacle, then exchanges, then the books listing most of those keys, ten books in
    all, so the call bills one region: 1 credit per market.
- **Stops.** Everything stops if a discovery call bills more than 1 credit or an odds call
  more than its number of markets. The cap and the 3,000 reserve are kept
  (`CappedBudget`).
- **Output.** Per market and book: lines, two-sided lines and the margin (median and
  minimum). On the lines Pinnacle also quotes two-sided: the better side's value
  (odds × Pinnacle's fair chance − 1), its median and maximum, and the shares above 0 and
  above 2%. Also each quote's age.
- **Reading.** A book worth logging beside Pinnacle beats Pinnacle's fair price by 2% or more
  on a meaningful share of lines. One snapshot can only shortlist such a book; testing one
  would mean logging it like DraftKings, which is a new decision for the lead and the owner.

## Corner price moves (corners team, 8 Nov 2026; pre-registered before the read)

**Question.** Does model (f)'s side predict which way Pinnacle's team-corner price moves
between the look (18–30 h before kickoff) and the close (≤ 30 min)? Prices only. The model's
chance is the one logged beside each quote when it was logged (`p_model_over`), so nothing is
looked ahead and no corner count or result is read. E0, I1 and F1 are included: this reads no
2026/27 corner outcome.

**Sample.** The live log's team-corner quotes (`odds_log/<code>_corners_*.jsonl`, all eight
leagues) with kickoffs before 2026-11-08 00:00 UTC:
- per book, event, team and half line, the newest two-sided "look" and the newest two-sided
  "close" quote;
- whole lines are left out (their push makes the model's over chance and the fair over
  different things).

**Measure.**
- r = model − Pinnacle's Shin-fair over chance at the look;
- m = fair over at the close − fair over at the look;
- the primary measure is the mean of sign(r) × m on Pinnacle's lines: the move toward the
  model's side, in chance points;
- its 95% range resamples matches (2,000 draws, seed 0).

**Pass (a signal exists):** the range is above 0. Otherwise no signal is shown.

**Descriptive** (not judged):
- the slope of m on r;
- the shares moving toward and away from the model's side (|m| > 0.5 points);
- the main line per team (fair over nearest 50%);
- the lines where the 12% rule would bet at the look;
- per league, and DraftKings' lines.

**What it would mean.** A pass says the model knows a little that Pinnacle's look price
doesn't yet, which the close then shows. It isn't bettable on its own: the margin (about 6%)
is far larger. It would matter only beside a book paying above Pinnacle's look price (see the
discovery above), or as a signal to wait for the close or bet the look. Nothing live changes.

**Disclosure.** Task 1 (above) already saw the move on the 248 settled trades' lines
(+0.37%), which overlap this sample. The primary measure is on every logged half line, not
only the trades.

**Code.** `edge/corner_moves.py`; `odds-check.yml` `task=corner-moves` (no key; data-log's
corner price logs). Log line `CORNER_MOVES_JSON`.

### Corner-market discovery: results (8 Nov 2026 08:13 UTC; run 42461964987, default branch, 20 of 20 credits)

**Credits.**
- 20 of the cap of 20; the balance went from 4,959,619 to 4,959,599.
- Events lists free; discovery 1 credit per league in all eight; odds 4 credits (one per
  market) in each of E0, SP1 and D1.
- Nothing stopped (no call billed more than planned).
- Bodies are in the run artifact only (7 days). Nothing goes to live logging from them.

**Matches.**
- E0: Ipswich v Bournemouth. SP1: Elche v Betis. D1: Köln v Leverkusen (all priced).
- I1: Napoli v Lazio. F1: Rennes v Lille (discovery only).
- E1, E2 and E3: discovery listed **no corner market** at any book. Their soonest matches
  were 6–13 days away; the live log prices E1–E3 corners at Pinnacle closer to kickoff.

**Which books list which corner market** (top five leagues; E0 adds Bovada, Fanatics,
Caesars and MyBookie):

| Market (key) | Books listing it | Pinnacle? | Exchanges? |
| --- | --- | --- | --- |
| Team corners (`alternate_team_totals_corners`) | 6–9: Pinnacle, DraftKings, FanDuel (E0, SP1, I1), BetMGM, BetRivers, Unibet, TABtouch | yes | no |
| Match total corners (`alternate_totals_corners`) | 9–17: the above plus LeoVegas, Paddy Power, Sportsbet, Betfair (UK, AU) | yes | Betfair back and lay |
| Corner handicaps (`alternate_spreads_corners`) | DraftKings and Pinnacle only (Bovada in E0) | yes | no |
| First-half corner totals (`alternate_totals_corners_h1`) | 4–7 soft books (DraftKings, FanDuel, BetRivers, Unibet, TABtouch) | **no** | no |
| Most corners, 1X2 (`corners_1x2`) | 6–8 soft books | **no** | no |

The share of credits left after team and match totals didn't reach handicaps or first-half
corners, so those two were listed but not priced. First-half and 1X2 corners have no
Pinnacle price to judge against.

**Margins and value against Pinnacle's fair price at the same moment** (one snapshot,
priced in E0, SP1 and D1). Pinnacle quotes one or two lines per team and per match, so
"vs Pinnacle" covers about 2 lines per book and league: 88 lines in all.

| Book | Team corners margin | Match total margin | Better side vs Pinnacle's fair price (median, best) |
| --- | --- | --- | --- |
| Pinnacle | 6.1–6.7% | 5.2–5.8% | – |
| FanDuel | 7.0% (min 5.4%) | 7.0% (min 3.4%) | team −1.9% to −0.5%, best +5.5% (SP1, one line); totals −4.4% to +0.9%, best +1.9% |
| Betfair exchange (UK, AU) | not listed | 4.6–5.9% before about 5% commission | −4.2% to −4.9% (one line a league) |
| Bovada (E0) | 6.9% | 6.8% | −5.6% / −5.5% |
| DraftKings | 7.9–8.5% | 8.0–8.2% | −5.3% to −7.0% |
| BetMGM, Unibet, BetRivers, LeoVegas, TABtouch | 8–11% | 7.7–10.2% | mostly −2% to −8%; in SP1 one team line at +0.3% to +1.9% |

**Reading.**
- No book beats Pinnacle's fair price consistently.
- FanDuel is the only one that comes close: it is about 1–2% behind Pinnacle's fair price
  rather than DraftKings' 5–7%, and above it on 2 of 8 lines, once by 5.5%. In SP1 several
  books were above Pinnacle's fair price on the same team line, which looks like Pinnacle
  being the outlier at that moment.
- Betfair's corner totals are thin and cost a commission.
- One snapshot can't make a rule. The cheap next step is to add FanDuel, BetMGM, BetRivers
  and Bovada to the live corner call, which already asks for Pinnacle and DraftKings. Up to
  ten books bill as one region, so that is 0 extra credits. It would build the forward log
  a corner line-shop rule would need (pre-registered like Moneyline's line shop). That is
  the lead's and the owner's decision.

### Corner price moves: result (run 42461462462, team/corners at 54bf45c, 8 Nov; no key)

**VERDICT: pass, but tiny.** On 433 Pinnacle half lines in 236 matches, Pinnacle's price
moved toward model (f)'s side by **+0.18 chance points (+0.02 to +0.35)**.

| Lines | Lines (matches) | Toward the model, pts | Slope of the move on r | Toward / away |
| --- | --- | --- | --- | --- |
| Pinnacle, all half lines (judged) | 433 (236) | +0.18 (+0.02 to +0.35) | +0.024 (+0.000 to +0.044) | 39% / 28% |
| Pinnacle, where the 12% rule bets | 97 (86) | +0.32 (−0.08 to +0.67) | +0.027 (−0.005 to +0.056) | 45% / 22% |
| DraftKings, all half lines | 229 (126) | +0.15 (−0.15 to +0.44) | +0.017 (−0.022 to +0.051) | 41% / 37% |

- **Size.** The mean |model − look price| is 6.5 points and the mean |move| 1.3 points.
- **By league.** Every range crosses 0 except E3, at +0.55 (+0.14 to +1.02) on 24 lines. The
  rest run from E0 +0.42 and SP1 +0.47 down to F1 −0.11 and E2 −0.16.
- **Main line per team.** Identical to the judged measure: the log holds one line per team.

**Reading.**
- Model (f) knows a little that Pinnacle's look price doesn't. That is worth about +0.35%
  in price terms, against a margin of about 6%, so it is not bettable on its own. This
  matches the +0.37% seen on the trades in the Task 1 read.
- It would matter only beside a book paying at or above Pinnacle's fair price (FanDuel is
  the nearest, above). Nothing live changes.
## Corner line shop vs Pinnacle: pre-registration (corners team, 8 Nov 2026; no new-book price, outcome or close read)

**Status.** These are the rules, written before any FanDuel, BetMGM, BetRivers or Bovada
corner price is logged; the commit that adds this section fixes them. The lead approved
logging the extra books, which costs 0 extra credits (`corners_live.SHOP_BOOKS`). The paper
track isn't built: the lead shows the owner first. Changing a rule after this needs a new
pre-registration.

**The idea.** On team corners, bet the best of the four books the owner can use (DraftKings,
FanDuel, BetMGM, BetRivers) when its price beats Pinnacle's Shin-fair price for the same team,
line and side by at least T, at the same moment. Pinnacle is the reference and is never bet.
No model. This is Moneyline's line shop ("Line shop vs Pinnacle", `docs/lab.md`) carried over
to corners.

**The rule.**
- *Moment:* the **look** snapshot only (18–30 h before kickoff), the one corner call that
  asks every book. The close snapshot (≤ 30 min) is the judged reference, so an entry there
  would be measured against itself.
- *Lines:* each team half line that Pinnacle quotes two-sided in that same call. Whole lines
  are left out (their push).
- *Gap:* for each side (over, under), the book's price × Pinnacle's Shin-fair chance − 1.
- *Books that can be bet:* DraftKings, FanDuel, BetMGM and BetRivers, ties in that order.
  Bovada is logged for description only and is never bet.
- *Fresh quotes:* the book's and Pinnacle's quotes in the same call, each updated
  (`last_update`) within 3 hours before download. This is the corner tracks' gate.
- *Entry:* every side whose best gap at the look is ≥ T, at that logged price. At most one bet
  per team per match: the larger gap, then the home team's line if two tie.
- *Stake:* $10 at the book named.
- *T = 2%,* judged. **T = 1% is a descriptive shadow** (no bets, never judged), as for
  Moneyline.

**How it is judged.**
- *Measure:* CLV per bet = entry price × Pinnacle's Shin-fair chance for that side at the close
  snapshot, same team and line, − 1.
  - A bet with no two-sided Pinnacle close at its line has no CLV and is counted as missing.
  - The book's own close (`clv_book`) is descriptive.
- *Pass:* the 95% range of mean CLV is above 0 (matches resampled, 2,000 draws, seed 0).
  - It is read once, at 300 bets counted from the first look snapshot logged with the extra
    books, or on 31 May 2027 if that comes first.
  - Fewer than 300 bets by then is "inconclusive".
- *Not judged:* ROI. Counts per book and per league are also reported.
- *No backcast:* the extra books weren't logged before this change, so there is nothing to
  backcast. This is a documented exception to the 14 Oct convention, as for Moneyline's line
  shop.

**Expected volume (a rough prior, from one snapshot).** The discovery found FanDuel above
Pinnacle's fair price on 2 of 8 lines and other books on 1 of about 30, in three matches. That
is too little for a rate. After the first week of logging, the counts of qualifying entries
(prices at the look only, no close or result) go to the lead with a time-to-300 estimate.

**What a pass would mean.** At least one US book prices team corners above Pinnacle's fair
price often enough, and by enough, to beat the close. That would be the first corner bet with
an edge that doesn't depend on model (f). Model (f)'s small lean toward the close ("Corner
price moves") could later be tried as a filter, but only with its own pre-registration.

**Code.** The logging is `corners_live.SHOP_BOOKS` / `LOG_BOOKS` (one region, 1 credit). The
extra books are dropped for the month if a call with them bills more (`shop_off`). The rule
itself is not built yet.

## Corner dispersion: candidate f-oos (corners team, 8 Nov 2026; lead's go at low priority; pre-registered before any 2025/26 read)

**Why.** Model evaluation's stage 1 (run 42461482443, `docs/lab.md`) found model (f)'s NB2 too
narrow out of sample: dispersion under the fitted NB2 is 1.07–1.12 in every league, with every
range above 1. (f)'s α is moment-matched on the same matches its team ratings were fitted on,
so it leaves out the ratings' own error. Lines far from a team's mean are priced too
confidently.

**The candidate** (`edge/corner_alpha.CandidateFOos`, named "f-oos"):
- (f)'s means exactly.
- α per side = the moment-matched α of out-of-sample residuals over the last 365 days before
  the fit. Each 28-day block there is predicted by a (f) fit on matches before it.
- Earlier kickoffs only. With fewer than 200 predicted matches, the in-sample α is kept
  (`alpha_source`).
- It has the same interface as `TeamCornersF`, so `lab.model_assumptions.corner_walk(...,
  model=CandidateFOos)` scores it on the same rows.

**Development** (2017/18–2023/24 only; Model evaluation and tuning scores it beside (f)):
- NB2 dispersion;
- PIT and 50%/90% interval coverage;
- log loss at team half lines.
It is descriptive and not judged. If development shows no improvement, the candidate stops
there.

**The judged read: 2025/26, once** (the lead's rule of 8 Nov for model settings).
- **Sample.**
  - Every 2025/26 match with football-data corner counts in the eight corner leagues.
  - Both models are refitted every 28 days on earlier matches (730-day window), on identical
    rows.
  - 2024/25 stays locked; 2026/27 stays bake-off 2's.
- **Primary measure.** For each match, the summed binary log loss of over/under at the team
  half lines 2.5, 3.5, …, 8.5, both teams (14 outcomes per match). Then the paired
  difference f-oos − (f), pooled over the eight leagues, with its 95% range resampling
  matches (2,000 draws, seed 0).
- **Pass:** the range is below 0 (f-oos better).
- **Descriptive:** per league; NB2 dispersion; 50%/90% coverage.
- **When:** read once, after the development scoring is recorded, with a logged `reason`.
- **Disclosure:** 2025/26 corner counts were already read once for round 12's recalibration
  (10 Oct). That read was model (f)-free, so it can't have tuned f-oos, but the season isn't
  untouched.

**What a pass would mean.** f-oos becomes the candidate replacement for (f)'s α in
`corners_live`. It would change only the chances on lines far from the mean. The swap is the
owner's call after the 8 Dec review. It doesn't touch bake-off 2's frozen 3 Feb test, which
scores (f) as frozen. It doesn't change the margin problem: the Task 1 read and the discovery
still apply.

### f-oos development result (Model evaluation and tuning, 8 Nov; descriptive)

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

### f-oos judged read on 2025/26: fail (Model evaluation and tuning, 8 Nov; read once)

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

## Corner Blend Lean: pre-registration (Research lab, 12 Nov 2026; owner's brief of 11 Oct via the lead; FROZEN before any fit or outcome read)

**Question.** Does a Blend Lean on team corners (Pinnacle's price sharpened by model (f), as
the 1X2 Lean does for match odds) pick lines whose price beats Pinnacle's close? This answers
the corner half of the owner's 12 Nov question ("should Blend Lean extend to team corners and
team goals?"). The team-goals half is closed: the team-totals test failed on 12 Nov ("Team
totals: development result").

**What to expect, plainly.** Probably a fail. The corner tracks' CLV is below 0 in every
league at both books (Pinnacle −5.8%, DraftKings −6.6%; "Corners: Task 1 read"), and almost
all of that is Pinnacle's ~6.7% margin (median at the look). The one signal found is tiny:
Pinnacle's price moves +0.18 points toward (f)'s side from look to close ("Corner price
moves"), about +0.35% of value. A z ≥ 1 rule needs the blend to clear the raw price, margin
included, by one σ, so most picks will come from the price weight b sharpening Pinnacle's own
price rather than from (f). The 1X2 Lean is like that, and its CLV is −3.1%. This test exists
so the question is answered on data, not assumed.

**Data.** data-log `odds_log/<code>_corners_<YYYY-MM>.jsonl`, `market` "team_corners", all
eight corner leagues, logged since 11 Oct. On 12 Nov, before this was written (counts only, no
result read): Pinnacle has 474 team half lines with both a look and a close on 258 kicked-off
matches (about 1.8 lines a match, 130–160 lines a week lately), and DraftKings has 272 lines in
five leagues. Every Pinnacle line logged is a half line.

**1. Unit and inputs.**
- One row = one Pinnacle team line (match × team × line) at its **look** snapshot, the first
  logged `look` row, with `fair_over` (Shin) and `p_model_over` as logged at that moment.
- Outcome: over won = the team's corners > line (football-data HC/AC, else ESPN's count, as
  the tracks settle).
- Whole lines never enter: none are logged at Pinnacle, and a push has no binary outcome.

**2. The blend.**
- logit p_bet = a + b·logit(Pinnacle's fair over at the look) + c·logit(`p_model_over`),
  a logistic fit on settled rows.
- σ = the sd of (p_bet − fair_over) on the fit rows.
- **Walk-forward:** refit every 28 days, from 14 Oct, on rows whose match kicked off before
  the refit, pooled across leagues.
- **Minimum:** 300 settled lines from at least 150 matches. Lines within a match are
  correlated, so the match count guards the fit. No fit, no picks.
- **Leagues in the fit:** SP1, D1, E1, E2 and E3 only, until bake-off 2's locked test is read
  (3 Feb 2027, `corners2.EARLIEST_OPEN`). E0, I1 and F1's 2026/27 corner outcomes are that test's
  data, and a fit on them would read it early. From the first refit after the locked read, their
  rows join the fit.
- **Picks:** made in all eight leagues. Applying a fit reads no outcome.
- On 12 Nov the unlocked leagues held 261 settled lines on 143 matches, so the first fit is
  about one weekend away.

**3. The rule (live, paper, $10).**
- **Entry:** at the look snapshot, Pinnacle's quote no more than 3 hours old and before
  kickoff (the corner tracks' freshness gate).
- **z per side:** z_over = (p_bet − 1/over price)/σ and z_under = ((1 − p_bet) − 1/under
  price)/σ, on Pinnacle's raw prices, as the 1X2 Lean uses DraftKings' raw price.
- **Bet:** the side with the larger z if z ≥ 1; "strong" at z ≥ 2.
- **Volume:** one bet per match × team, the line with the largest z; so at most two a match.
- **Driver:** every pick also records z_market, the same z with c = 0, and is labelled
  market-driven (z_market ≥ 1) or model-driven, as the 1X2 Lean does.
- **DraftKings line (descriptive, the owner bets there):** the same p_bet and σ against
  DraftKings' raw price at the same line in the same look call, one-sided lines included when
  the bet side is quoted. It is never judged.
- **Closes:** CLV = entry price × Pinnacle's Shin-fair close at the same line − 1 (the newest
  close-snapshot quote before kickoff). DraftKings' line also records its own close.

**4. Development gate (once, before the track is built).**
- One development read on the unlocked leagues' settled rows from 14 Oct to the build date.
- **c's 95% range**, resampling matches, 2,000 draws, on a single fit to all those rows.
- The same walk-forward replayed over those rows, giving the picks' count, driver mix and CLV
  (descriptive only).
- **If c's range is above 0:** the Corners team builds the track as specified.
- **If c's range includes or sits below 0:** the rule is a pure market-sharpening rule. The
  lead and owner decide whether to build it anyway, knowing that. Nothing changes this
  pre-registration either way.

**5. The judged read (once).**
- **When:** the first **300 Pinnacle bets** opened from `defined_at` (the first paper run
  after the build merges; backcast bets from 14 Oct are descriptive and never counted), each
  with a final close. If 300 haven't arrived by **31 May 2027**, the read is taken then, on
  whatever is there.
- **Measure:** mean CLV vs Pinnacle's close.
- **Pass:** the CLV's 95% range, resampling matches (2,000 draws, seed 0), lies above 0, on at
  least 300 bets.
- **Other outcomes:** fewer than 300 bets on 31 May is **inconclusive**; otherwise it is a
  **fail**.
- **Never judged:** ROI, the DraftKings line and the strong tier are descriptive.
- **What a pass leads to:** it would go to the owner as a proposal; nothing changes
  automatically.

**6. Build (Corners team, then UI Design).**
- A side-by-side paper track beside the two corner tracks, with its own ledger and its own
  `defined_at`.
- Backcast from 14 Oct on the logged look rows: descriptive, as every new track. Before the
  first fit has 300 lines, the backcast simply has no picks.
- Its fits are stored with their dates, and every bet records its fit's date, a, b, c and σ.
- The track counts its bets toward 300 in its section, as the line shop does.

**Amendment 1 (12 Nov 2026, 15:14 UTC; the lead's review of PR #249; written before any fit or
outcome read).** Two timing rules replace the wording in §2 where they differ; nothing else
changes.
- **(a) When fits happen.** §2's "refit every 28 days, from 14 Oct" read literally gives fit
  dates of 11 Nov and 9 Dec, and the minimum was not met on 11 Nov, so the first fit would be
  9 Dec, not "about one weekend away". What is meant instead: the **first fit** is made at the
  first paper run (live) or the first look snapshot (backcast) at which the minimum (300
  settled lines from at least 150 matches, unlocked leagues) is met; **then every 28 days from
  that fit's date**. The backcast applies the same rule on dates, so it and the live track fit
  on the same days.
- **(b) Which rows a fit may use.** A row enters a fit only if its result was known before the
  fit. Live: the match settled (its corner result recorded by the corner tracks' settlement)
  before the fit is made. Backcast: kickoff + 1 day before the fit, as a stand-in for
  settlement. The backcast therefore never uses a result the live track would not have had.
  The minimum in (a) counts only rows that pass this rule.
- **Separate test.** Entering above Pinnacle's fair price without a model is a different
  question: the corner line shop vs Pinnacle (pre-registered 8 Nov, "Corner line shop vs
  Pinnacle") tests it. This test is about whether model (f) adds anything to Pinnacle's price.

**Development gate: code (12 Nov 2026, before any fit or outcome read).** `lab/corner_lean.py`,
`odds-check.yml` `task=corner-lean-gate`, implements §2 with Amendment 1. Results come from
football-data's HC/AC only: a match without a football-data count yet is unsettled and enters
nothing (ESPN's counts are not fetched; that only delays rows, never changes one). The replay's
picks are made in the unlocked leagues only, as the gate is a development read on them. It will
run once, on the default branch, on or after 16 Nov, if the minimum is met (`design=counts`
checks that first, without a fit).

## Corner closes: no quote at the trade's line (corners team, 23 Nov 2026; lead-approved)

Moneyline's 20–22 Nov round report found corner trades whose "close" was their own entry
quote: when the close snapshot held no quote at the trade's team line (the line had moved),
`paper._quote_at` fell back to the newest earlier quote at that line, which was the look
itself, about 29 h out. Such a trade's CLV compares the entry with itself (about minus the
margin), so it isn't a CLV. On data-log by 23 Nov: **30 of 336 settled corner trades** (Pinnacle
21, DraftKings 9) have `close_snapshot: "look"`.

- **From now (future trades only, no ledger rewrite):** a corner trade's close must be a quote
  from the close snapshot, or one logged after the trade's entry (`paper._is_close`).
  Otherwise the close fields stay empty and the trade records `close_missing: "no quote at
  line"`, cleared when a real close arrives. An entry taken at the close snapshot is its own
  close, as before.
- **Counting:** a trade without a close has no CLV, so the summaries leave it out as they leave
  out any null CLV. `clv_difference` now also counts won or lost trades without a value as
  `no_value`, beside `left_out` (voids).
- **The 8 Dec review:** trades with `close_snapshot == "look"` count as "no close at line".
  They are left out of the CLV means and reported apart, as voids are. The shadow filter's
  judged read is reported both ways, with and without them, saying that a look isn't a close,
  so the corrected figure is the one that measures what the pre-registration meant. Trades
  are also split at `close_minutes_before` ≤ 20 (the 7–16 Nov early closes in the five
  goalscorer leagues).

### Corner Blend Lean: development gate result (24 Nov 2026; read once, §4 with Amendment 1)

Counts run 45390998977, then the gate once, run 45391131059 (0 credits). 16 Nov's count (run
43864931801) was 270 lines on 135 matches, short of the minimum after the international break.
- **Eligible rows:** 396 Pinnacle half lines on 198 matches in SP1, D1, E1, E2 and E3 (SP1 86,
  D1 78, E1 112, E2 56, E3 64). E0, I1 and F1 never entered.
- **Fit on all of them:** a +0.006, b 0.393, **c −0.178 (−0.866 to +0.499)**, σ 0.0392.
- **Verdict: c's range includes 0.** Model (f) adds nothing measurable beside Pinnacle's fair
  price at the look. With b well under 1, the blend also pulls Pinnacle's price toward 50%
  rather than sharpening it. So by §4 any picks would come from that flattening, not from (f),
  and the lead and owner decide whether to build the track anyway.
- **Walk-forward replay (descriptive):** the minimum was first met only in the last few days,
  so there was one fit and one pick (SP1, over, odds 2.20, z 1.05, model-driven), with no
  final close yet. The replay says nothing about CLV.
- **Built anyway (owner, 24 Nov), knowing c is not above 0: a market-flattening rule (b 0.39).**

### Corner Blend Lean: the paper track (corners team, 24 Nov 2026; built as §2–§6 with Amendment 1)

`paper_corner_lean.py`. Nothing in the rule changed after the gate. The live track and the gate
share one implementation (`lab/corner_lean.py`: `look_rows`, `eligible`, `fit`, the Amendment 1a
schedule `fit_at_times` / `next_due`, the §3 choice `side_pick`).
- **Fits:** pooled over SP1, D1, E1, E2 and E3 only. E0, I1 and F1's corner counts are never
  attached to a row (`look_frame`), so they can't enter a fit. They stay out after 3 Feb too, until
  a code change made once bake-off 2's locked test has been read.
  - Fits are stored once in data-log `paper_trades/corner_lean_fits.json` and never refitted.
  - The backcast's fits are made at the look times before `defined_at`, in one pass on the first
    run. Those use results with kickoff + 1 day before the fit, as Amendment 1b's stand-in.
  - The live fits are made at paper runs, at the first run once each 28-day date from the first
    fit has passed. Rows need kickoff + 1 day before the run and a known count (football-data,
    else ESPN).
- **Picks:** all eight corner leagues, at Pinnacle's first two-sided look quote per team half line
  (quote ≤ 3 h old, before kickoff).
  - Each line is priced by the latest fit made at or before its look. No fit, no pick.
  - z per side on Pinnacle's raw price, z ≥ 1 ("strong" at 2).
  - One bet per match × team, the line with the largest z. $10.
  - Driver: "market" when z with c = 0 also reaches 1.
  - Each trade records `fit_at`, `fit_a`, `fit_b`, `fit_c`, `sigma`, `fit_lines`, `fit_matches`,
    `p_bet`, `p_model`, `p_fair`, `z`, `z_market`, `tier` and `driver`.
  - A live look opens only while its kickoff is ahead.
- **DraftKings line (`corner_lean_dk`, descriptive):** the same p_bet and σ against DraftKings'
  price at the same line in the same look call (one-sided lines when the side is quoted).
  - It picks its own largest z per match × team.
  - Its CLV is against DraftKings' own close (`clv_dk`) and Pinnacle's at the same line
    (`clv_pinnacle`). It is never judged.
- **Closes** follow PR #258: a real close at the trade's line, or `close_missing`. Settlement is
  the corner tracks' (`paper.corner_close_update` and `paper.corner_settle_update`, now shared).
- **Judged read (§5):** the first 300 Pinnacle bets opened from `defined_at` (data-log
  `paper_trades/corner_lean_defined.json`; backcast bets never count), once each has a final close.
  - If 300 haven't arrived by 31 May 2027, the read is taken then, on the bets with a final close
    (under 300: inconclusive).
  - It is read once and stored in `paper_trades/corner_lean_verdict.json`.
- **Kelly** ($1,000, ¼, $50 cap) sizes on the blend's chance of the bet side (`p_source`
  `corner_blend`, stored as `model_p` = `p_bet`).
- **Ledger:** `paper_trades/<code>_cornerlean_<season>.jsonl`, outside the corner tracks' record
  and totals. The app shows it in Team corners (UI Design).

### Corner line shop vs Pinnacle: the paper track (corners team, 25 Nov 2026; the owner's decision of 24 Nov)

`paper_corner_shop.py` builds the rule exactly as pre-registered on 8 Nov ("Corner line shop vs
Pinnacle: pre-registration"); nothing in the rule changed.
- **Moment and lines:** the look only, on each team half line Pinnacle prices two-sided.
- **Gap:** the book's price × Pinnacle's Shin-fair chance for that side − 1.
- **Quotes:** both from the same call (same `downloaded_at`), each updated within 3 h before it.
- **Books:** DraftKings, FanDuel, BetMGM and BetRivers can be bet; ties go in that order. Bovada's
  gaps are recorded on each trade (`gaps`) and counted in the section (`seen_books`), never bet.
- **Entry:** one per match × team, the line with the largest gap (ties: the lower line), $10 at
  the book named. The 2% line is judged; the 1% line is a shadow with its own entries,
  descriptive only.
- **Closes:** CLV = entry × Pinnacle's Shin-fair close at the same line − 1. The close must be a
  real close (PR #258); without one the trade keeps `close_missing` and counts as missing. The
  book's own close gives `clv_book`, descriptive.
- **Judged read:** once, on the first 300 bets with a final close, or on 31 May 2027 (under 300:
  inconclusive). It uses `paper_corner_lean.judged` and is stored in
  `paper_trades/corner_shop_verdict.json`.
- **Kelly** sizes on Pinnacle's fair chance.
- **Ledger:** `paper_trades/<code>_cornershop_<season>.jsonl`, outside the corner tracks' record.

**Note (25 Nov 2026, lead-approved 24 Nov): the count starts on 8 Nov, as pre-registered.**
- The rule was frozen before any of these books' corner prices were logged, and it fits nothing.
  Applying it to the log from the first look call with the extra books (8 Nov, 11:05 UTC) is
  therefore out of sample.
- The only reads before the build were prices only, on 20 and 22 Nov: counts of qualifying
  entries. No close, CLV or result was read.
- So the entries the first run opens from looks logged before the build carry `from_log: true`
  and count toward the 300. This is not a backcast.
- `defined_at` (data-log `paper_trades/corner_shop_defined.json`) records the build date, for
  display only. This replaces the lead's earlier "backcast from 8 Nov" wording.

**Volume (prices only, 25 Nov):** from 8 to 24 Nov the log holds 216 look lines with a two-sided
Pinnacle quote, 96 of them with another book in the same call.
- The rule opens 8 bets at 2% (FanDuel 6, BetRivers 2; E0 3, SP1 3, D1 1, I1 1) and 13 at 1%.
- That is about one bet every two days, so roughly 100 bets by 31 May 2027. Unless volume rises,
  the read is likely to be **inconclusive**.
