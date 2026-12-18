# CLAUDE.md

Soccer betting model and phone app. The match model is Dixon-Coles plus xG (goals-only where
Understat has no xG); team corners use model (f); player markets use a factor model. The
web app (PWA) "Soccer Model" is published at https://phat-d0.github.io/Soccer_Stats/. The
owner is Phat (GitHub phat-d0); he works from an iPhone and from Cursor on a laptop.

This file is the single technical map and the current state. Past rounds, old run ids and
superseded results are in `docs/history.md`; research write-ups are in `docs/lab.md`,
`docs/totals.md`, `docs/leagues.md`, `docs/edge.md`, `docs/player_props.md` and
`docs/team_news.md`. The work plan is the Docs artifact "Soccer Stats App: Backtest and
Portfolio Scope" (https://claude.ai/code/artifact/ff86c3e7-f90b-47a9-8474-28c7c7266e1d),
section "Status and next steps".

## Current state (8 Nov 2026)

Every team reads this first, from `origin/claude/soccer-stats-scaffold` (see "Before every
task" under Agent team). If something here looks wrong, tell the lead.

**Match model ratings ridge** (owner-approved 8 Nov; `leagues.MATCH_RIDGE`): the live fit,
the Lean blends and the match backtests use a per-league ridge on team ratings (D1 3, F1 1,
E1 10, E2 3, E3 10; E0, SP1, I1 0; UCL keeps the cup model's own), from Model evaluation and
tuning's judged read on 2025/26 (passed, run 42467772606; `docs/lab.md` "Model settings: the
judged read on 2025/26"). Live trades use it from the first publish after the merge, and
`model_ref` records each league's own fit (`xg_weight`, `ridge`, `matches_fit`, `league`).
Trades before it recorded the Premier League's `xg_weight` and `matches_fit` for every league.

**Live leagues** (`leagues.py`, `live=True`): E0 Premier League, SP1 La Liga, D1 Bundesliga,
I1 Serie A, F1 Ligue 1, E1 Championship, E2 League One, E3 League Two, UCL Champions League.
E1, E2 and E3 are goals-only (no Understat). UCL runs on the cross-league model
(`cup_model.py`); clubs no football-data league covers get odds only. The Europa League
(UEL) and Conference League (UECL) are registered off: never fetched, built or listed.

**Match strategies (Moneyline portfolio), both paper, $10, one trade per match each:**
- **Blend Lean (1σ+)**: `p_bet` from each league's fit in data-log `backtest/match_blends.json`
  (every live league, UCL included: σ 0.0475 on 302 rows; refit 26 Oct, backfill run 40294857542,
  to add `sigma_dnb`: same rows as the 13 Oct fits, coefficients within 0.0002, UCL's within 0.0024). Trades when
  z = (p_bet − 1/DraftKings' price)/σ ≥ 1; "strong" at z ≥ 2. Most Lean picks come from the
  blend's price weight b > 1 sharpening the price, not from the model; each pick's `driver`
  ("market"/"model") says which (`docs/history.md`, round 14 "Blend Lean beside the 12% test").
  Blend Lean trades only 1.50–3.00 since 24 Oct (owner; `trades.LEAN_ODDS_RANGE`, lo < odds ≤
  hi, no fallback to another side), backcast from Lean's start as "Blend Lean (new rule)";
  the old rule is tracked as a shadow ("Blend Lean, all odds (old rule)"; `docs/leagues.md`
  "Blend Lean odds range").
- **Model 12%**: `trades.PAPER_RULE = "fixed_raw"`, the raw model's chance at a 12% edge
  against DraftKings' quoted price. The owner's live test. Archived in the app (owner, 26 Oct):
  CLV is below 0 in every league's backtest. It still opens paper trades and logs everything
  (ledgers unchanged), with its draw no bet track; both sit in Portfolio → Moneyline's Archive.
- **Draw no bet tracks** (owner, 26 Oct; `paper_dnb.py`, `docs/leagues.md` "Draw no bet tracks"):
  `lean_dnb` beside Blend Lean and `edge12_dnb` beside Model 12%, descriptive. The 1X2 trades
  stay the record. Price = DraftKings' h2h, side × (1 − 1/draw) (0 credits); chance = the parent's
  without the draw; Lean's needs `sigma_dnb` in `match_blends.json` and keeps the 1.50–3.00 range
  on the DNB price. A draw refunds the stake. The tracks have their own ledger
  (`<code>_dnb_<season>.jsonl`), outside the record and Moneyline's totals. Backcast from 14 Oct
  on the odds log (owner, 28 Oct; `backcast: true`, never judged; Lean's at the 26 Oct refit's
  `sigma_dnb`).
- **Line shop vs Pinnacle** (owner-approved 5 Nov; pre-registered in `docs/lab.md` "Line shop
  vs Pinnacle"; `paper_lineshop.py`): paper, no model, $10, one per match. At each moment the
  every-book log records, before kickoff, the best price among DraftKings, FanDuel, BetMGM and
  BetRivers × Pinnacle's Shin-fair chance at that moment − 1; both quotes under 15 min old;
  enters at the first moment the gap reaches 2%, at the book named. T = 1% runs as a
  descriptive shadow (`lineshop_1pct`, its own entries). Judged once at 300 bets from
  `defined_at` on CLV vs the log's last Pinnacle quote before kickoff (95% range above 0).
  `defined_at` = the first paper run after the merge (data-log `paper_trades/lineshop_defined.json`);
  backcast from 28 Oct (the every-book log's start, the documented exception to 14 Oct). Own
  ledger `<code>_lineshop_<season>.jsonl`, outside Moneyline's record and totals. On the live
  week's log the code finds Research's counts exactly (138 matches: 19 at 2%, 14 of them
  BetRivers; 32 at 1%). Close timing (lead, 9 Dec): until the close-run h2h refresh, 89 of
  the 130 live 2% trades to 9 Dec (98 of 158 with the backcast; 1%: 136 of 227) had their
  Pinnacle close taken over 20 min before kickoff (median 24 min; UCL's 14); the judged read's
  notes record it. A download just after kickoff can supply a close Pinnacle stamped seconds
  before it (E1's 19:45 matches on 9 Dec: 0.2 min); by the frozen definition it is kept (lead).
- The Matches tab shows Lean only. Portfolio → Moneyline lists Blend Lean and its draw no bet
  track; Model 12%, its track and Lean's old rule sit in the Archive.
- Kelly sizing tracked as an alternative; flat $10 is the record (owner, 24 Oct; `sizing.py`,
  `docs/leagues.md` "Kelly sizing"): $1,000 paper bankroll per strategy, quarter Kelly capped
  at $50 a bet (5% of the $1,000 start, a fixed amount since 8 Nov, owner; before, 5% of the
  current bankroll), on the blend's chance (Lean, Model 12%) or model (f)'s (corners); no new bets.
  Backtests: Kelly loses more than flat for Lean and mostly declines Model 12%'s picks; Kelly on
  the raw model goes broke (`docs/leagues.md` "Kelly sizing"). Each live strategy has a Kelly
  bet log in the app (owner, 5 Nov): how every stake was sized, with the flat $10 result beside it.

**Team corners (portfolio "Team corners", testing), two paper tracks, model (f), 12%, $10:**
- Model (f) 12% vs Pinnacle, in E0, SP1, D1, I1, F1, E1, and from 24 Oct E2 and E3 (Pinnacle only:
  `corners_live.PINNACLE_ONLY`; listed in the 24 Oct discovery, run 40088231180; priced since:
  the log held 88 E2 and 72 E3 quote rows and 19 settled Pinnacle trades by 8 Nov; there, a
  snapshot kind pauses 7 days after six empty calls over two or more runs).
- Task 1 read (corners team, 8 Nov; `docs/totals.md` "Corners: Task 1 read"): CLV below 0 in
  every league at both books (Pinnacle −5.8%, DraftKings −6.6%), almost all of it the margin;
  DraftKings' profit is on the same bets as Pinnacle's twins (+$121 vs +$126), so it is the
  matches', not the book's. Corner-market discovery (8 Nov, run 42461964987, 20 credits): no book beats Pinnacle's fair price consistently; FanDuel is nearest (about 1–2% behind it; DraftKings 5–7%); first-half and 1X2 corners have no Pinnacle price; handicaps only at DraftKings and Pinnacle. "Corner price moves" (pre-registered; run 42461462462): pass but tiny, Pinnacle moves +0.18 pts (+0.02 to +0.35) toward (f)'s side, about +0.35% against a 6% margin. No live change.
- Corner dispersion f-oos (α from out-of-sample residuals; pre-registered in `docs/totals.md`):
  development 2017/18–2023/24 better (−0.0025, −0.0041 to −0.0009; run 42477403136), but the
  single 2025/26 judged read **fails**: half-line log loss −0.0027 (−0.0069 to +0.0011), 3,408
  matches (run 42478718647). (f) keeps its α; no live change.
- Model (f) 12% vs DraftKings, from 20 Oct (DraftKings lists no team corners in E1).
- Logged only (lead, 8 Nov; `corners_live.SHOP_BOOKS`): FanDuel, BetMGM, BetRivers and Bovada
  in the same corner call (`bookmakers=` six books, one region, still 1 credit; not in E2/E3),
  rows on data-log's corner log with `book`. No paper track reads them; they are dropped for
  the month if a call with them bills more than 1 (`shop_off`). For the pre-registered "Corner
  line shop vs Pinnacle" (`docs/totals.md`: look snapshot, 2% judged / 1% shadow, CLV vs
  Pinnacle's close, read once at 300 bets or 31 May 2027); the track is built (owner, 24 Nov; `paper_corner_shop.py`; below).
- One call per match snapshot asks both books (`bookmakers=pinnacle,draftkings`, 1 credit; plus the
  four logged-only books since 8 Nov);
  corner cap 20,000 credits a month since 28 Oct (750 before, 550 until 24 Oct; estimate 676 a month with E2/E3,
  `backfill.yml` run 40089304166).
- Shadow filter "below 60%" (owner, 23 Oct; pre-registered in `docs/totals.md` "Shadow filter:
  below 60%", commit e0b0bcd): each track's trades with model chance given no push < 0.60, shown
  beside the track (`pinnacle_below60`, `draftkings_below60`). No bets of its own. Judged only on
  trades opened from 23 Oct 08:39 UTC (`trades.SHADOW_DEFINED_AT`), on the matched CLV difference
  vs Pinnacle's close, at the 8 Dec review; no live change unless the owner decides then.
  **Read once on 8 Dec: not a pass on either book.** Pinnacle −0.20 pts (−0.65 to +0.28; 92 of
  275 trades kept), DraftKings +0.39 pts (−0.52 to +1.34; 43 of 140).
- 8 Dec live review (lead; `docs/totals.md` "Live review, 8 Dec 2026"; data-log f09dfc5b):
  - Pinnacle track: 361 trades, −$240.70, ROI −6.8% (−16.8 to +3.8), CLV −5.96% (−6.25 to −5.67).
  - DraftKings track: 164 trades, +$165.80, ROI +10.1% (−4.7 to +25.3), CLV vs Pinnacle −6.47%
    (−7.06 to −5.88).
  - CLV is below 0 in every league on both books, and under 3% of trades beat the close.
  - E0/I1/F1 are no better than SP1/D1/E1. E2/E3 are the worst: ROI −39.8% (−61.6 to −17.3),
    CLV −6.85%.
  - Corner credits: 428 in Oct, 583 in Nov.
  - No live change; the owner decides.
- In the app (v60, owner, 25 Oct) the two under-60% lines are the main corner strategies and the
  plain 12% tracks sit in the Archive; every ledger is unchanged. Since v71 (owner, 5 Nov: he bets
  at DraftKings) DraftKings' line leads, in the list and the Archive, and its under-60% line is the
  portfolio's headline; Pinnacle runs beside it and its close stays the judged CLV.
- Corner Blend Lean (pre-registered 12 Nov in `docs/totals.md`, Amendment 1; `lab/corner_lean.py`):
  the §4 development gate (24 Nov, run 45391131059; one fit on 396 Pinnacle half lines, 198
  matches, SP1, D1, E1, E2, E3) gives model (f)'s weight c −0.178 (−0.866 to +0.499) beside
  Pinnacle's fair price at the look, with b 0.39 (the blend flattens Pinnacle's price): **c not
  above 0**. Research recommended not building it; the owner had it built anyway (24 Nov),
  with the corner line shop, under their frozen pre-registrations (Corners team), knowing it is
  a market-flattening rule: a third corner paper track, `paper_corner_lean.py`, exactly as
  pre-registered (§2–§6, Amendment 1; `docs/totals.md` "Corner Blend Lean: the paper track").
  Fits pool SP1, D1, E1, E2 and E3 only (E0, I1, F1 never; stored once in data-log
  `paper_trades/corner_lean_fits.json`, then every 28 days). Picks are made in all eight leagues
  at Pinnacle's look, z ≥ 1, one per match × team, $10, with a descriptive DraftKings line
  beside it. Backcast from 14 Oct; judged once at 300 Pinnacle bets from `defined_at` or on 31 May
  2027. Its own ledger `<code>_cornerlean_<season>.jsonl`, outside the corner tracks' record.
- Corner line shop vs Pinnacle (owner, 24 Nov; pre-registered 8 Nov; `paper_corner_shop.py`,
  `docs/totals.md` "Corner line shop vs Pinnacle: the paper track"): a paper track in Team
  corners, no model. At the look, the best of DraftKings, FanDuel, BetMGM and BetRivers (Bovada
  recorded, never bet) against Pinnacle's Shin-fair price in the same call, both quotes ≤ 3 h old.
  2% judged, 1% shadow; one per match × team; $10. CLV is against Pinnacle's real close at the
  line. Read once at 300 bets or 31 May 2027. The count starts 8 Nov, as pre-registered (lead,
  24 Nov): entries from the log before the build carry `from_log` and count; there is no backcast.
  On 8–24 Nov prices it makes 8 bets at 2%, so the read is likely inconclusive. Own ledger
  `<code>_cornershop_<season>.jsonl`.
- No corners in the cups: the cup corner model failed its pre-registered test (PR #69;
  `docs/totals.md` "Cup corners model").

**Team totals:** logged for data only (FanDuel team totals plus the match total at FanDuel,
Bovada and Pinnacle; cap 20,000 a month since 28 Oct, 800 before). The round-13 test's single
development read (12 Nov, run 43243468899; `docs/totals.md` "Team totals: development result")
**fails**: no candidate passes at 99.58%. The model's 199 bets at 2% had CLV −4.7% (−6.1% to
−3.3%) against FanDuel's close and blend weight −0.13 (−0.94 to +0.78); the FanDuel- and
Pinnacle-anchored prices made 1 and 2 bets. No confirmation stage, no app change; logging
continues (lead), the only data for any later team-goals idea.

**Players:** Anytime goalscorer is testing. Its five-league forward check (2026/27 from 10 Oct)
was opened once on 1 Nov (lead's reason; runs 41325824036 and 41325826728) and **passes**,
pooled only (caveats: the tail rule fails in D1, SP1 and I1 alone; Understat had 179 of the 240
matches the odds logs count): 179 matches, 3,840 starters, B beats season goals by +0.297 (+0.249 to +0.348) and season xG
by +0.057 (+0.040 to +0.075) in log loss, tail rule ok; B-cal passes too, no log-loss
difference from B (−0.00007) but better calibrated at 30%+ (`docs/player_props.md` §14).
Model quality only, not a priced test; nothing live changes unless the owner decides.
A priced test of B against bookmakers' anytime-goalscorer prices is being set up: the step-0
probe (1 Nov, run 41339771090, 235 credits) found all five leagues priced live and in 2025/26–2026/27
history (DraftKings and FanDuel except in D1), no book with a "No" price, and 75–97% of names matching
Understat; the pre-registration is `docs/player_props.md` §16 (B primary; pass = c's range above 0 and,
on ≥300 bets, the range of the rule's best-to-best CLV minus a price-matched no-rule baseline above 0
(amended 1 Nov before any judged read: starter prices drift ~3% into kickoff); 600 matches or 31 Jan
2027, read once). T = 20% from the 2025/26 development (run 41346853368; descriptive there: c 0.49,
rule CLV +7.6% vs baseline +2.85%, ROI −3.8%). Development cost 35,688 credits; the window's history
since 10 Oct 3,101 (bought, not read); live logging runs in `publish.yml` (first week: 43 calls, 26
matches, 9 without a live entry); from 1 Nov, history buys only the snapshots the live log lacks
(`backfill` design `gaps`, cap 500; §16 note of 7 Nov), and each judged row records its source.
SP1/D1/I1/F1's Understat match files are in no cache (evicted before 1 Nov; Understat down since 2 Nov),
so B runs only in E0 until Understat returns. The 1 Nov scored rows (all five leagues through 1 Nov, and
2025/26 development) are kept on the release `paid-odds-archive` as `goalscorer-1nov-rescued.zip`
(sha256 in `archive/extra_assets.json`, checked by caches.yml's verify); the judged read uses them for
matches through 1 Nov (§16 note of 8 Nov).
Weekly `players.yml` runs include the window without a reason: the opening is committed in
`player_goals.FORWARD_OPENED` and each run's holdout log repeats it. Player shots are retired (parked). The §17 check of shots at the best of the books (26 Nov; `docs/player_props.md` §17, purchase run 45792135181, 15,200 credits; read run 45792603508) **closed at gate (a)**: the best US book's markup on E0 2025/26 starters' lines at 2.0 or shorter is +24.5% (+22.0% to +27.4%) for shots and +23.4% (+18.6% to +28.8%) on target, against a +8% stop; only DraftKings, BetMGM and BetOnline priced them. `PLAYER_PAPER_TRADES =
False`, so no player shot trades open.
**Goalscorer paper track** (owner-approved 9 Nov; `player_goal_paper.py`; descriptive, never
feeds §16's 1 Feb read): §16's frozen rule run live on what publish logs. Model B for each
starter ESPN confirmed by the entry snapshot, best Yes over the nine bookmakers at a 20% edge,
$10, one trade per player per match; a DraftKings-only line beside it (`goalscorer_dk`). Closes
on the close snapshot (CLV best-to-best and same-book), settles on ESPN's goal details (own
goals out; not in the XI = void). Backcast from 1 Nov (the live log's start), `defined_at` = the
first paper run after the merge. Since the §16 amendment (27 Nov) the track runs B-espn in E0, SP1, D1 and F1 on an ESPN
appearance cache (`espn_players.fill_cache`, seeded per league by `odds-check.yml`
`task=espn-seed`, cache `espn-seed-<league>-`, topped up by each paper run within its budget);
I1 stays on B and waits for Understat. A league is decided only on a seeded cache (every earlier season ≥ `SEEDED_MIN` 200 matches); the 161 SP1 trades decided at 19:49 on 27 Nov on a partial cache are voided by update events (`bug_sweep`, `voided_bug`) and decided again under "|r2" ids; the 1 Feb read needs `espn_players.judged_ready`. New trades record `model_source`/`feature_source`, older
ones are B and never rewritten, sections count `models` (§16 note of 27 Nov). For B in I1:
B needs the match files, and
E0's sit in publish's `raw-data-` cache (the `understat-E0-` shard missed on 9 Nov; publish now
restores it, restore only). While Understat is down, B's features stop at the last match file:
each trade records `features_through` and `features_stale`, and the sections count them
(`stale_features`); entries are never rewritten when Understat returns, but each settled trade
then gets a `result_check` against Understat's goals. B is fitted once per 28-day block
(cached in `data/raw/goalscorer_paper/`, carried by raw-data) and the model work has a 120 s
budget per paper run (lead, 9 Nov).
Shown under Portfolio → Anytime goalscorer once UI Design unhides it.
**§16 amendment (owner-approved 27 Nov, binding; PR #268):** the whole priced read on **B-espn**
(B's model on ESPN's player data, no Understat; level with B on E0's development rows), B beside
it as descriptive. The four-league check on the rescued 2025/26 rows (pass = B-espn minus B log
loss's range includes 0 or is below it) passed in SP1 (+0.0014), D1 (+0.0003) and F1 (+0.0007)
and **failed in I1** (+0.0022, +0.0003 to +0.0040, single rerun final), so I1 is read on B, or
left out if B can't score it by 31 Jan. Every row records `model_source` and `feature_source`;
the paper track may switch to B-espn (a separate PR; `docs/player_props.md` §16 "Amendment,
2026-11-26").

**Bet alerts** (owner, 5 Nov; `push/README.md`): a phone alert, once per trade, when Blend
Lean (rule_version 2) or Model (f) vs DraftKings corners under 60% opens a paper trade. Web
Push through the owner's Cloudflare Worker (`push/`); off until he sets it up (KV id in
`push/wrangler.jsonc`, Worker secrets, GitHub secrets `ALERT_URL` and `ALERT_TOKEN`).

**Understat outage** (since about 02:00 UTC 2 Nov 2026): every Understat URL answers 200 with a
"We will come back soon" page (probe run 42002616096). The fetcher cached that page over each
2026/27 league file and one bad file dropped every season's xG, so E0, SP1, D1, I1 and F1 ran
goals-only from 2 Nov (13 trades with `model_ref.xg_weight` 0). Fixed: bad answers are never
cached, each season loads alone, and the good 2026/27 files (through 1 Nov) come back from the
raw-data cache of 2 Nov 00:50 (`odds-check.yml` `task=understat-restore`, `restore_key`
41369190298; restored 5 Nov, rerun 10:20 after a publish's older cache won a race). Matches
since then use goals until Understat returns; the cache heals itself then. Since 5 Nov the
`xg-good-` cache keeps the last good copy of every league file (`xg.GOOD_DIR`), so a stale
raw-data cache can't lose the season again. Promoted clubs map: "Racing Santander" → Santander,
"Real Oviedo" → Oviedo (`tests/test_xg.py` lists every 2026/27 club per xG league). When
Understat returns: `odds-check.yml` `task=understat-backfill`, `seasons=2017-2025` (free), then
tell Research. The old seasons no cache held came back from the Wayback Machine on 7 Nov
(`xg_wayback.py`; lead): 32 of the 33 missing league-seasons (E0 2017–2021, SP1/D1/F1 2017–2023,
I1 2017–2021 and 2023) loaded into `xg-good-` (odds-check run 42422761677; each one complete,
played matches = football-data's; their values matched the files held on 1,446 matches, run
42422182409; goals matched football-data on every joined match, run 42423411824), each listed
with its capture URL and sha256 in `data/understat_good/sources.jsonl`. I1 2022/23 stays
goals-only: its only archived copies are mid-season (270 of 380). `xg-good-` is in the permanent
archive since 7 Nov (`cache_archive.ARCHIVED_FREE`; manifest 50 files after the load).

**Settlement:** football-data's result when it has one, else ESPN's (`espn_results.py`), a
few hours after full time. `closes.yml` plans close-snapshot runs before kickoffs and
settlement runs after them.

**Backtests** (data-log `backtest/`):
- `lean_backtest.json` and `edge12_backtest.json`: each strategy per league at Pinnacle's
  early price (domestic, `kind: "early"`), with UCL at DraftKings' bought close
  (`kind: "close"`, kept out of the pooled numbers).
- `E0_dk.json`: Model 12% at DraftKings' own prices, Premier League 2025/26 only.
- `lean_backtest_dk.json` and `edge12_backtest_dk.json`: both rules at DraftKings' own
  historical prices (the ten-book history bought 28 Oct, 160,180 credits), eight domestic
  leagues 2020/21–2024/25, CLV vs Pinnacle's close in the same snapshot (`dk_price_backtest`).
- `match_blends.json`: the live Lean fits.
- I1 2022/23 has no xG in any backtest (goals-only; see "Understat outage"), so I1 can't match the
  October files. Check runs of 7 Nov with the Wayback seasons (backfill 42423225697 and
  42423998519) reproduce October elsewhere (one bet apart in F1, E1, E0, E3; UCL two). I1: Lean
  at Pinnacle's early price 274 → 288 bets, ROI +5.4% → +8.5%, CLV −3.6% both; Model 12% 856 → 878,
  ROI −23.4% → −18.1%, CLV −4.8% → −4.7%; at DraftKings' prices Lean 76 → 74, Model 12% 427 → 428.

**Research verdicts to date** (nothing beats Pinnacle's close):
- 1X2 bake-offs (rounds 4, 5, 7), lineup surprises, free signals: `docs/lab.md`, `docs/edge.md`.
- Totals, corners bake-offs 1 and 2, team-corner recalibration, cup corners: `docs/totals.md`.
  Bake-off 2's finalist (f) in E0, I1 and F1 has one locked test left (3 Feb 2027).
- Model 12% filters (favourites only; no long shots): neither passes, pooled CLV −2.7% and
  −3.1% vs −4.6% for the plain rule (`docs/lab.md` "Model 12% filters").
- xG fallback without Understat (owner via the lead, 26 Nov; `docs/lab.md`, run 45783076386):
  goals-only costs the raw model +0.0060 log loss (+0.0036 to +0.0084) in the five Understat leagues,
  but the blend only +0.00005 (−0.0004 to +0.0005); Lean's CLV −2.44% with xG vs −2.54% without.
  A shots-on-target proxy recovers 12% of xG's gain (−54% to +48%) and doesn't help E1–E3:
  **no proposal**, nothing live changes.
- Market-move factor model (owner via the lead, 8 Nov; `docs/lab.md`, run 42538752719): Pinnacle's
  early-to-close move is partly predictable (out-of-sample R² +1.9% on football-data's early price,
  +2.8% at the ten-book 48 h look, ranges above 0; almost all from cross-book disagreement), but
  the T = 0.01 rule's CLV is −1.6% / −1.3% (ranges below 0): **fail**, 2024/25 not spent. The same
  picks at the best of the ten books: −0.7% (−1.3% to +0.0%), descriptive.
- Price-band edges: every band's best CLV is below 0, so the frozen rule bets nothing
  (`docs/lab.md` "Price-band edge rule").
- Model 12% per league at Pinnacle's early price: CLV below 0 in every league; pooled 8,910
  bets, ROI −5.7% (−9.7% to −1.6%), CLV −4.6% (`docs/leagues.md` "Backtests in every live league").
- Blend Lean backtest, pooled over the eight domestic leagues: data-log's 21 Oct file has 2,626
  bets, ROI −2.2% (−7.5% to +2.9%), CLV −3.1% (−3.4% to −2.8%); the branch run in
  `docs/leagues.md` had 2,629 bets, ROI −2.3%. UCL Lean: 0 bets (only one block reaches the
  300-row minimum).
- Both rules at DraftKings' own prices (lead, 28 Oct; `docs/leagues.md` "Backtests at
  DraftKings' prices: results", run 40747442368): neither passes. Model 12% 5,324 bets, CLV
  −7.4% (−7.7% to −7.1%) vs Pinnacle's close, ROI −8.4% (−13.3% to −3.8%); Lean all odds 881
  bets, CLV −5.8% (−6.4% to −5.2%); Lean live rule 443 bets, CLV −5.0% (−5.7% to −4.2%). Every
  league's CLV range is below 0. On the same matches at Pinnacle's early price, CLV is about
  2.7 points better (12% −4.7%, Lean −3.1%): DraftKings widens a loss that is already there.
  Coverage is 91–100% of matches in every season.
- Draw no bet (owner, 24 Oct; `docs/lab.md` "Draw no bet", run 40140494754): both rules as DNB
  beside their 1X2 versions on the same matches, eight leagues. Neither passes: DNB 12% 7,017 bets,
  CLV −6.2% (−6.5% to −5.8%) per stake not refunded, −4.8% per $ (1X2 12%: −4.6%), ROI −5.0%;
  DNB Lean 1,995 bets, CLV −4.2% (−4.8% to −3.7%), −3.2% per $ (1X2 Lean: −3.1%), ROI −4.2%. Hit
  rate 31% vs 27% (the rule still bets underdogs, average DNB odds 3.90); a third fewer bets
  needed to see a 5% edge. No live change.
- Favourites coming back from behind (owner, 24 Oct). Phase 1, free data: a gap against a fair
  time-scaled model with no game state (favourites behind at half-time win 19.7% vs 14.0%,
  2,166 matches; after conceding first 28.8% vs 24.5%; 5 of 18 tests above 0), about a third
  of it the second half's higher scoring rate. Phase 2, design B (owner-approved, 1,920
  credits; top five, 2024/25, pre-registered; fetch run 40144988040, analysis 40145295663):
  **fail**. $1 on the trailing favourite at DraftKings' in-play price: 198 bets, 55 won, ROI
  +7.3% (−19.2% to +34.3%); Betfair after 2% +14.9% (−13.7% to +45.5%); won 27.8% vs the
  market's 24.5% (+3.3 pts, −2.7 to +9.2); the phase-1 model adds nothing beyond the price
  (c 0.30, −0.58 to +1.19). Bands are descriptive only (45–55% +29.9%, −15.4% to +78.2%).
  Design C (owner-approved; eight leagues 2022/23–2024/25 minus B, pre-registered; fetch run
  40176031079, 6,070 credits, guard blocked E0, F1 and D1 2022/23 = 115 matches not priced;
  analysis 40176653428): **fail**, the in-play price over-prices the comeback. 732 bets, 123
  won, ROI −25.1% (−38.3% to −10.2%); Betfair after 2% −18.1% (−34.6% to −0.1%); won 17.0% vs
  the market's 21.3% (−4.3 pts, −6.9 to −1.6); c 0.54 (−0.05 to +1.23). C+B pooled
  (descriptive) 930 bets, −18.2% (−30.0% to −5.1%). **Closed: no edge at the half-time
  price.** A new idea (laying the favourite included) needs its own pre-registration on
  unused seasons and the owner's approval (`docs/lab.md` "Phase 2, step 3: result").
  ESPN goal timelines (owner, 25 Oct; exploratory, 0 credits; runs 40176002361, 40184239564;
  `docs/lab.md` "Goal timelines: results"): 15,838 favourites joined (98.3%); the underdog
  scores first in 31.4%; the favourite then wins 25.9% vs the score-blind model's 22.1% (+4.1
  pts, +2.8 to +5.4), a roughly flat +3 to +6 pts at every minute (the model's known
  shortfall, which the half-time market already covers). A priced trail-first test would cost
  about 18,820 credits (1,882 snapshots); recommended not to buy.
  The whole study is in the app as the closed portfolio "Comeback bets" (v61, PRs #115/#116).
- Heavy favourites (75%+) trailing at half-time, H ∪ H2 (lead, 28 Oct; `docs/lab.md` "Heavy
  favourites H ∪ H2: result", run 40764816980): **inconclusive**, 114 usable bets under the
  pre-registered 136. 47 won (41.2%); the gap to the price is +0.6 pts (−8.0 to +9.6); ROI
  −5.2% (−28.2% to +18.8%). H2 cost 680 credits (study total 9,070). Design HF's forward live
  sample is the only further data (read at 136 bets or 31 May 2030). App file
  `lab/heavy_favourites_research.json`.
- Cash-out test (owner, 28 Oct; design X, 150,910 credits; `docs/lab.md` "Cash-out test: result",
  rerun 40709968765 after a result-join fix): **fail**. Cash out a 4.0+ underdog at a 50% in-play
  chance with a 5% fee, 2% stakes: 570 decisions, growth vs holding +0.00020 a bet (−0.00022 to
  +0.00062). The in-play price overrates a leading underdog a little (55%+ at half-time: 65% won
  vs 72%), which a free cash-out uses and a 5% fee cancels. Holding lost −25.3% per $1, but the
  sample left out B/C/H's matches (underdogs leading at half-time), so the hold level is biased
  low; with B and C's put back −17.0%. App file `lab/cashout_research.json`.
- DraftKings vs Pinnacle's fair price, model-free (lead, 5 Nov; `docs/lab.md`): **withdrawn,
  untestable**. At the 48 h look DraftKings beats Pinnacle's fair price on about 15 matches a
  year (2023/24–2024/25), 2–3 by 1%. It is replaced by **Line shop vs Pinnacle** (owner-approved
  5 Nov, rules frozen; no outcome read): the best of DraftKings, FanDuel, BetMGM and BetRivers
  at ≥ 2% over Pinnacle's Shin-fair price at the first logged moment, $10, one bet per match;
  a 1% shadow; judged once at 300 bets on CLV against the every-book log's last Pinnacle quote
  before kickoff. About 2.3 bets a day in the live week, so around mid-March 2027. The paper
  track is live (`paper_lineshop.py`, see Match strategies above).
- The model overrates the side it likes in every price band, favourites included (favourites:
  model 63.1%, won 57.1%, price 58.7%), most of all on long shots: the side it likes wins a
  little less often than the price implies, so its win rate tracks the price, not the model
  (`docs/lab.md` "Price-band edge rule", step 1, and the "Model 12% filters" verdict).
- Model evaluation and tuning (8 Nov; `docs/lab.md` "Model tuning programme", "Model evaluation,
  stage 2"; development 2019/20–2023/24, 2024/25 still locked). **Closed** after one change:
  - Ratings ridge per league: **pass** on the single 2025/26 read (+0.00278 log loss, +0.00040
    to +0.00532; run 42467772606), live since 8 Nov (see "Match model ratings ridge"). ρ options
    (fixed 0, penalty): fail. Bias vs variance: variance dominates; window length doesn't matter.
  - Ceiling (Lean, all odds): knowing Pinnacle's close is worth about +12.9 points of CLV; a
    perfect post-match xG +1.2, best-of-books entry about +1.0, timing or the z cut ≤ 0.3. Further
    1X2 tuning can't plausibly move CLV; the one open lead is late team news (16 Nov check).
  - LASSO on the market residual (13 frozen factor groups, 16,935 matches; run 42470336372):
    **fail**, log loss −0.00010 (−0.00055 to +0.00037) vs the early price; rule CLV −3.6%.
    2024/25 not opened.
  - Scorecards (`lab/model_scorecard.json`, `lab/model_scorecard2.json`; descriptive): 1X2 log
    loss model 1.0225, blend 1.0062, Pinnacle early 1.0051, close 1.0020; AUC 0.662 / 0.679 /
    0.680 / 0.683 (`lab/auc_research.json`: within 5-point price bands the model's AUC is 0.499).
    Model 12%'s picks won 27.0% vs 27.7% at the fair price (over-confidence); Lean's 40.4% vs
    40.0%. O/U 2.5 model 0.6836 vs early 0.6765. Cup model 0.9535 vs Pinnacle's close 0.9449.
    Corners (f) beats a league-mean baseline in every league (RMSE 2.666 vs 2.745). Goalscorer B
    0.2913 vs 1/odds 0.2953 (margin included, so not an edge).
  - Corner dispersion f-oos: development better (−0.0025), the single 2025/26 read **fails**
    (−0.0027, −0.0069 to +0.0011; run 42478718647). (f) keeps its α.

**Live paper record** (publish of 5 Nov 11:43 UTC; changes daily, so read the publish log or
the app): Blend Lean (new rule) 11 trades (10 settled), all odds (old rule) 33 (29 settled), Lean
draw no bet 2 (1 settled), Model 12% 270 (235 settled), Model 12% draw no bet 197 (141 settled);
corners 223 (all settled; DraftKings under 60% 16, Pinnacle under 60% 63); Line shop vs Pinnacle
started 5 Nov 11:55 UTC (28 backcast trades at 2%, 47 at 1%, judged read 0 of 300). Owner's
P/L check of 4 Nov 18:02: Lean +$13.50 (CLV −3.6%), Model 12% −$463.30 (CLV −6.0%), corners vs
DraftKings +$133.60 but CLV −6.7% and 4% beat Pinnacle's close: the corner profit is luck.

**Credits:** the owner upgraded the plan to about 5M a month (28 Oct): 4,938,760 left at the
05:50 UTC publish that day; 4,589,590 after the 160,180-credit DraftKings history backfill
(28 Oct, runs listed in `docs/leagues.md` "The buy: results"). Caps are no longer the
constraint; the 3,000 reserve floor stays.
The half-time in-play snapshots (`inplay.yml`) add about 580 a month, and the odds-only
in-play competitions (lead-approved 28 Oct: domestic and UEFA cups, 24 extra leagues) about
1,100 more (estimate; the first month's real spend per competition goes in the weekly line).
Before the upgrade: 10,931 left on 25 Oct 17:38 UTC (publish log; plan resets on the 5th);
10,978 on 25 Oct 14:52 UTC (after the 1-credit live in-play probe, run
40204253352; the rest of the drop is live spend); 11,066 earlier on 25 Oct (after the 6,070-credit comeback design C fetch, run
40176031079, from 17,136); 17,163 earlier on 25 Oct (after the 1,920-credit design B fetch, run
40144988040, from 19,083); 19,104 on 24 Oct (after two 10-credit historical in-play probes, runs
40136522857 and 40136975819; 19,335 after the 4-credit League One/Two corner check, run 40088231180); about 19,800 on 20 Oct. Live spend about 3,630 a month: DraftKings h2h
~2,476 (with League One/Two and UCL ~86), team totals ~682, corners ~471 (up to ~676 with League One/Two). The key is shared with
the owner's baseball app, so the balance can drop without any run here.

**Scheduled checks** (one-shot scheduled tasks; the lead's fire into the lead session, moved there
on 4 Nov; trigger ids):
- 7 Nov 2026 (`trig_01HeboZFRkoZgkXr5Wu7tjCv`, Player props): the first live goalscorer calls
  (§16 step 2), sent to the lead.
- 8 Jan 2027 (`trig_012qPjnoHGYC5NAnSoY5Wwgg`): monthly Lean refit (`backfill.yml`
  `match_blends`, then `lean_backtest`) and Lean live tracking by driver. The 9 Dec check
  (backfill runs 48328342206, 48329191182; fit a870f7e1) left every league's fit as on 9 Nov: no
  training rows were added (each `fit_to` is Oct 2025–Jan 2026, since football-data's files lack
  Pinnacle closes after that). Lean backtest pooled 2,760 bets, ROI 0.0% (−5.3% to +5.0%), CLV
  −3.05% (−3.37% to −2.73%). Live record then (data-log ledgers, `paper.new_rule_trades` /
  `old_rule_trades`): Lean new rule 22 trades, 21 settled, −$14.90 (ROI −7.1%), CLV vs DraftKings
  −3.2%, vs Pinnacle −2.7%, 33% beat DraftKings' close; old rule 67, +$73.20, CLV −4.9%; Lean draw
  no bet 3 (2 refunded); Model 12% 530, −$344.90, CLV −8.2%; line shop 2% 158, −$301.70, CLV vs
  Pinnacle −1.8% (44% beat it), 1% 227, −$63.30, −1.1%. By driver (new rule): market 7, +$6.40,
  CLV −6.5%; model 15, −$21.30, −1.8%. Since 9 Nov Lean opened 10 trades, 1 won of 9 settled.
  Fill-in check (lead, 9 Dec; `docs/leagues.md` "Pinnacle's close: football-data's against our
  own", run 48340284501): our API Pinnacle close vs football-data's PSC on 9,846 matches **does
  not agree** under the frozen rule (pooled a_away −0.0015, −0.0027 to −0.0002; b, c, σ, picks
  91.7% common and CLV all agree): do not agree (a_away). The Lean fits stay as of 9 Nov; no
  mixing, no historical buy (12,920 credits estimated, `close_gap.py`); the options go to the owner.
- 12 Nov 2026 (`trig_01L39tjFC9YJxpmZabB9QfkR`, done): should Blend Lean extend to team corners
  and team goals? Team goals: the round-13 gate was reached (FanDuel anchor 71, Pinnacle anchor
  203 settled matches), so its single development run went (odds-check run 43243468899): **fail**,
  no candidate passes (model vs FanDuel −0.0126 log loss, its 2% rule CLV −4.7%, −6.1% to −3.3%;
  anchors level; the model's blend weight c −0.13, −0.94 to +0.78), so no Lean for team goals
  (Research writes it up in `docs/totals.md`). Corners: the log held 474 Pinnacle team lines with
  a look and a close (258 matches, eight leagues; DraftKings 272), so Research lab pre-registers a
  corners Lean (blend on Pinnacle's fair and model (f), σ, walk-forward, pooled; z ≥ 1; CLV vs
  Pinnacle's close) and the Corners team then builds it as a side-by-side paper track backcast
  from 14 Oct, then UI Design.
- 16 Nov 2026 (`trig_01NQ9nZxt3QWgmvdestPM8QG`, done): late team news. Research's step 1
  (counts only): 89 usable matches (quotes on both sides of `first_confirmed_at` by download
  time), and the log was too coarse: ESPN first saw XIs a median 29 min before kickoff, with
  one logged moment after them. So the lineup-window publish runs (PR #253; −75/−60/−45/−30)
  and the close-snapshot fix (PR #254) went in on 16 Nov. Research takes the counts again on
  30 Nov (its own scheduled task), then pre-registers (entry at the first moment after the XI,
  close at the −15 run; Model evaluation reviews it first); `docs/lab.md` "Late team news".
  30 Nov recount (`lab/late_news.py`, counts only, 20–29 Nov): 139 usable matches, XI seen a
  median 44 min out, one entry moment (about −24 min) before the close. DraftKings' price was
  never at or above Pinnacle's fair after the XI (max −0.5%, 417 sides), so the rule opens 0
  bets: no pre-registration (Research, Model evaluation agreed): untestable at a 15-min
  cadence and DraftKings' prices.
- 24 Nov 2026 (Research's own scheduled task, done): the corner Blend Lean's §4 development
  gate. 16 Nov's count was short (270 lines on 135 matches, run 43864931801); 24 Nov's met the
  minimum (396 lines on 198 matches, run 45390998977), so the gate ran once (run 45391131059):
  **c not above 0** (see Team corners). Built anyway (owner, 24 Nov) as a paper track;
  `docs/totals.md` "Corner Blend Lean: development gate result".
- 17 Nov 2026 (`trig_01RHiY3mRNQEGJu5wyNJKGfZ`, lead's follow-up): the corner Lean gate.
- 8 Dec 2026 (`trig_01QomAS25ieAih4kV7hus35o`): live team-corners review: per league, book and
  pooled trades, ROI and CLV with 95% ranges, E0/I1/F1 apart from the rest, the "below 60%"
  shadow filter's judged read, credit use vs the cap; record in `docs/totals.md`.
- 1 Feb 2027 (`trig_01JLhecHvNxnrXML9gbg8Vor`): the priced goalscorer test's single judged read
  (§16; Player props runs it, the lead checks the verdict).
- 3 Feb 2027 (`trig_018i9jHT5e1Y5U1yBH9DnFBR`): corners bake-off 2's locked test (E0, I1, F1,
  finalist (f)); `odds-check.yml` `task=corners2`, `finalists=f`, `cap=3`, a logged `reason`.

**Open decisions with the owner:**
- Logging Champions League corner prices only, without a model (offered; recommended no for now).

**Waiting on the owner:** the bet-alert set-up (`push/README.md`, seven steps: Cloudflare Worker,
KV id in `push/wrangler.jsonc`, four Worker secrets, `ALERT_URL`/`ALERT_TOKEN` repo secrets, then
"Turn on" in the home-screen app). Until then each publish logs "Bet alerts: off".

**Waiting on Understat** (down since 2 Nov; Moneyline checks daily, next 10 Nov 11:34 UTC): when it
returns, Moneyline runs `odds-check.yml` `task=understat-backfill` (`seasons=2017-2025`) on the
default branch, then reruns the three backtests (`backfill.yml` `lean_backtest`, `edge12_backtest`
(a run of its own: it is skipped when `lean_backtest` is set) and `dk_price_backtest`) for I1
2022/23's xG, and dispatches `task=goal-league` for E0, SP1, D1, I1 and F1 on the default branch so
Player props has goalscorer B's match files again (they fill the `understat-<league>-` shards;
E0's was seeded on 9 Nov from publish's raw-data, about the last three seasons only, so its
2021/22–2023/24 files need refilling too).
The residual map already covers all eight leagues (run 42424591226) and the owner's "Model vs
Market Map" (https://claude.ai/artifact/B731FfXCrdhqJuYEdtqYdV) shows them; only I1 2022/23
there is goals-only. The Wayback Machine can't rebuild the match files (14.7% of played matches
since 2021/22 have any capture, 25 the JSON the fetcher reads; run 42477795332).

## Branches and where things run

- `claude/soccer-stats-scaffold`: the default branch. All code is here.
- `data-log`: written only by workflows. Read it with
  `git fetch origin data-log && git show origin/data-log:<path>`. Holds:
  - paper ledgers: `paper_trades/<code>_<season>.jsonl` (match trades, both strategies) and
    `paper_trades/<code>_corners_<season>.jsonl` (corners; `paper.load_ledger` skips them),
    append-only "open" plus "update" events;
  - FPL team news (`fpl_news/`); ESPN team news `team_news/<code>_<YYYY-MM>.jsonl` (one row per
    match and team when its lineup or injuries change; `first_confirmed`/`first_confirmed_at`);
  - `odds_log/<code>_<YYYY-MM>.jsonl`: the live DraftKings h2h log;
  - `odds_log/<code>_team_totals_<YYYY-MM>.jsonl` and `odds_log/team_totals_calls_<YYYY-MM>.jsonl`
    (one row per event and snapshot; read before each build so nothing is fetched twice);
  - `odds_log/<code>_goalscorer_<YYYY-MM>.jsonl` and `odds_log/goalscorer_calls_<YYYY-MM>.jsonl`
    (§16 step 2: live anytime-goalscorer prices at the entry and close, ten books);
  - `odds_log/<code>_corners_<YYYY-MM>.jsonl` (`market: "team_corners"`, Pinnacle and DraftKings
    rows, `book` says which; rows without `book` are Pinnacle's) and
    `odds_log/corners_calls_<YYYY-MM>.jsonl` (one row per event, snapshot and market group);
  - `odds_history/UCL_closes.jsonl` and `UCL_close_calls.jsonl` (bought Champions League closes);
  - `backtest/`: `E0_dk.json`, `E0_dk_trades.csv`, `E0_players.json`, `E0_players_detail.json`,
    `E0_goals.json`, `E0_player_trades.csv`, `E0_player_lines.csv.gz`, `match_blends.json`,
    `lean_backtest.json`, `edge12_backtest.json`.
- GitHub Pages serves the app (source = GitHub Actions). The repo must stay public, or Pages 404s.
- Nothing runs locally in a cloud session: the sandbox can't reach Understat, FPL, The Odds
  API, ESPN or github.io. Every data job runs in GitHub Actions: trigger with the GitHub MCP
  `actions_run_trigger`, read logs with `get_job_logs`.

## Workflows (`.github/workflows`)

| File | What | Credits |
| --- | --- | --- |
| `publish.yml` | `soccer-stats publish` builds the site for every live league, then on `data-log` logs FPL news (`log-news`), DraftKings prices (`log-odds`), ESPN team news (`log-team-news`), team totals (`log-team-totals`), corners (`log-corners`) and paper trades (`paper`), and deploys Pages. Since 1 Nov it also logs live anytime-goalscorer prices (`log-goalscorer`, §16 step 2; `GOALSCORER_DIR`/`GOALSCORER_STATE`, default branch only). Since 5 Nov, right after `paper`, `bet-alerts --log-dir ../log --state $RUNNER_TEMP/alerts_sent.jsonl` sends the phone alerts (secrets `ALERT_URL`, `ALERT_TOKEN`; never fails the step), and the build gets `ALERT_URL` for `data.json` → `bet_alerts.worker`. Dispatch input `send_test_alert` ("Send a test alert", default branch only) runs `bet-alerts --test` first: one test alert, log "Bet alerts: test sent to N phones". Team totals and corners are fetched only on the default branch (`TEAM_TOTALS_DIR`, `CORNERS_DIR`), after copying data-log's call records and price files into `TEAM_TOTALS_STATE` / `CORNERS_STATE`. ESPN team news runs on every branch (free; ≤120 s or 3 failures a run). Restores `raw-data-*` and `cup-espn-*`; copies data-log's `match_blends.json` (`MATCH_BLENDS_FILE`) and `E0_dk.json` (`DK_BACKTEST_FILE`). Only the default branch publishes. Hourly cron plus every 15 min 10:00–22:00 UTC (GitHub throttles it; `closes.yml` fills the gaps); `cancel-in-progress: false`. | 1 per DraftKings h2h refresh per league (E0 hourly; matchday leagues only within 48 h of a kickoff, pausing below 3,000), 2 per team-total snapshot (cap 20,000 a month since 28 Oct), 1 per corner snapshot (cap 20,000 a month, eight leagues); the ten-book h2h call should still bill 1, plus live player lines near kickoff |
| `closes.yml` | Planner: reads the coming kickoffs from data-log's odds logs, dispatches `publish.yml` 15 min before each kickoff cluster (`close_runs.plan`, CLI `close-plan`) and a settlement run 2 h 15 min after each cluster's last kickoff (`SETTLE_AFTER`, merged into a close run starting within 20 min, `SETTLE_MERGE`); re-dispatches itself at every 5.5 h horizon (always since 9 Nov, for the heartbeat); cron every 3 h at :41 as a safety net. Publish heartbeat (lead, 9 Nov: cron skipped publish from 06:03 to 12:39 UTC on a Monday without kickoffs): while it sleeps it checks every 5 min (`close_runs.HEARTBEAT_POLL`) the newest publish.yml run on the default branch (the latest created_at among the 10 newest, not the list's first entry; lead, 17 Dec: on 16–17 Dec the list put a 13 Dec run first three times; `close_runs.newest_created`, CLI `newest-run --runs`; lead, 18 Dec: never older than the newest this planner has already seen or dispatched (`--also`), since on 17 Dec 17:38 GitHub returned a whole stale list; a freshly started planner has no memory, so its first read is the only exposure) and dispatches one when it was created 75 min or more ago (`HEARTBEAT`, `heartbeat_due`, CLI `publish-heartbeat --last`), log "Heartbeat: dispatched publish.yml …". Since 3 Dec (lead: on 2 Dec GitHub's runs list lagged about 80 min, so the heartbeat dispatched publish eight times and the watchdog re-sent two closes whose runs had started) the planner keeps its own record of its last publish.yml dispatch (any kind) and the heartbeat skips while that is under 75 min ago (`close_runs.heartbeat_check`, CLI `publish-heartbeat --own`), log "Heartbeat: skipped at … this planner dispatched publish.yml at …". Caches heartbeat (lead, 12 Nov: GitHub never started the 04:23 caches.yml cron that Thursday): about hourly (`CACHES_HEARTBEAT_POLL`) it reads the newest caches.yml run on the default branch that was not cancelled (the latest created_at among 30, `newest-run --skip-cancelled`, never older than the newest seen or dispatched) (any event) and dispatches caches.yml with its defaults when it was created 84 h or more ago (`CACHES_HEARTBEAT`, `caches_due`, CLI `publish-heartbeat --workflow caches --last`), log "Heartbeat: dispatched caches.yml (last run Nh ago)". Since 28 Oct also `inplay.yml` at each cluster's first kickoff + 58 and + 78 min (`close_runs.INPLAY`). Since 7 Nov (lead) also a goalscorer entry publish at kickoff − 25 min for each cluster (5-min span) of E0, SP1, D1, I1, F1 kickoffs (`close_runs.goalscorer_kickoffs` from those leagues' DraftKings logs, kind `goalscorer`), so `player_goal_live`'s entry lands 20–30 min before kickoff; a publish already planned from 5 min before to 2 min after takes it instead, and the −15 close run is never replaced (`GOALSCORER_LEAD`, `GOALSCORER_SPAN`, `GOALSCORER_MERGE`). Since 16 Nov (lead; the late-team-news test: ESPN first sees confirmed XIs a median of 29 min before kickoff) also lineup-window publish runs, kind `lineup`, at each cluster's first kickoff − 75, − 60, − 45 and − 30 min in every live league (`LINEUP_OFFSETS`, clusters of `LINEUP_SPAN` 5 min, `plan(..., lineup_ks=)`): one is dropped when a planned close, settle, goalscorer or earlier lineup run starts within `LINEUP_MERGE` 5 min either side (the −25 goalscorer run stands in for −30 in its leagues). closes.yml sends a lineup run only while no publish run on the branch is running or waiting (publish's concurrency group keeps only the newest pending run, so it could cancel a queued close or settle run), log "Lineup run skipped …: busy (N running or waiting)". An unreadable runs list is read again after 30 s (`LINEUP_RETRY`); still unreadable, the lineup run goes anyway when no close or settle dispatch is planned within `LINEUP_CLEAR` 10 min either side, else it is skipped (`close_runs.lineup_decision`, CLI `lineup-check --busy --at --plan`; lead, 25 Nov: on 24 Nov all four lineup runs for the 17:45 kickoffs were skipped on an unreadable list with no publish run going), logs "Lineup run: runs list unreadable after retry; … sent anyway" or "Lineup run skipped …: runs list unreadable after retry; a close or settle run is planned within 10 min". Every publish dispatch passes its kind as publish.yml's `run_kind` input (`PUBLISH_RUN_KIND`, log "Run kind: …"; cron, push, the heartbeat and manual runs are "scheduled"), and each close run also its cluster's last kickoff as `close_until` (`PUBLISH_CLOSE_UNTIL`; lead, 21 Nov: on 20 Nov the 19:15 and 19:30 close runs took the next clusters' F1 and SP1 closes 29 min out), so a close run takes closes only for its own cluster (and a cron run leaves a close more than 18 min out to it, lead 23 Nov) (without `close_until`, as in a watchdog re-send, within `team_totals.PLANNER_CLOSE_MINUTES` 28 min), and lineup and goalscorer runs take no team-total or corner close snapshot while more than `NO_CLOSE_UNTIL` 18 min remain, so a close is never lost (`team_totals.NO_CLOSE_KINDS`, `run_kind`, `due_snapshot(..., kind=)`; from 7 Nov until this fix the −25 goalscorer run took most closes in E0, SP1, D1, I1 and F1, median 24 min before kickoff instead of 14.5: the corner trades' `close_minutes_before` shows which). Close watchdog (lead, 16 Nov; `close_runs.watchdog_due`, CLI `close-watchdog`): about 4 min (`WATCH_AFTER`) after each close or settle dispatch, closes.yml lists publish.yml's runs; with none created since the dispatch (`WATCH_SKEW` 60 s) that is queued, running or completed without being cancelled (an unreadable list counts as none), it dispatches publish.yml once more with kind close, log "Close watchdog: re-dispatched publish.yml (no run started for the HH:MM close)"; a close only while its first kickoff is `WATCH_MIN_LEFT` 4 min or more away, a settle always. Before re-sending it reads the runs list once more about `WATCH_RETRY` 60 s later (`close_runs.watchdog_verdict`, CLI `close-watchdog --runs-again`; lead, 3 Dec): a run shown only on the second read is "found", log "Close watchdog: the run for the HH:MM close showed only on a second read of the runs list; nothing re-sent". About 70–180 lineup runs a week (26 Oct–15 Nov logs), at most about 90 extra DraftKings h2h credits a week, about 2 Actions minutes each. Default branch only; concurrency `closes`. | 0 extra for close and settle runs (the call records never fetch twice); a goalscorer entry run adds about 1 credit per match (the entry call it lets land) plus whatever refreshes that publish would make anyway; lineup runs only DraftKings h2h refreshes (≤ ~90 a week) |
| `inplay.yml` | Half-time in-play snapshots (lead brief 2, 28 Oct; `docs/leagues.md` "In-play snapshots"): dispatched by `closes.yml`; `soccer-stats log-inplay` reads data-log's DraftKings logs, the odds-only competitions' `<code>_events_*` files and `inplay_calls_*`, makes one live h2h call (ten books) per league with a kickoff 45–65 or 65–90 min ago not yet snapshotted, and appends `odds_log/<code>_inplay_<YYYY-MM>.jsonl` (prices per book with ESPN's score) and the call record to data-log. Key and data-log only on the default branch; concurrency `inplay`. | 1 per league per cluster per snapshot (~580 a month for the nine live competitions, ~1,100 more for the odds-only ones; guard `MONTHLY_CAP` 3,000; 3,000 reserve) |
| `backfill.yml` | Inputs: `estimate_month` (credit estimates per league, team-total and corner snapshots; no key), `league` + `books` (`ten` = the multi-league ten-book h2h backfill, no backtest; `draftkings` = the original E0 run then `backtest-dk`), `cups` (+ `cup_seasons`: `estimate-cups`), `match_blends` (`fit-match-blends` → `backtest/match_blends.json`), `lean_backtest` (`backtest-lean` → `lean_backtest.json`), `edge12_backtest` (`backtest-edge12` → `edge12_backtest.json`), `edge12_filters` (`backtest-edge12-filters`, research, prints), `dnb_backtest` (`backtest-dnb` → `dnb_backtest.json`, draw no bet research), `dk_price_backtest` (`backtest-dk-prices` → `lean_backtest_dk.json`, `edge12_backtest_dk.json`: both rules at DraftKings' historical prices, every league bought), `match_markets` (+ `markets_seasons`, research, prints), `print_only` (`backtest-dk` on cached odds), `cup_odds` (+ `cup_seasons`; `backfill-cup-odds`, cap = `max_credits`, `dry_run`/0 = plan only). Otherwise: historical DraftKings odds (`seasons`, `max_credits`, `keep_credits`, `dry_run`) then `backtest-dk` → `E0_dk.json`. Writes to data-log only from the default branch; elsewhere log + 7-day artifact. | 0 for every no-key input; `max_credits` 0 = download nothing; historical ~20 per snapshot; `cup_odds` ~10 per kickoff slot |
| `players.yml` | Player model stage 1, the priced shots backtest on cached FanDuel lines and goalscorer stage 1 → `backtest/E0_players*.json`, `E0_goals.json`. Weekly (Mon) plus dispatch. Inputs: `seasons` (default `2023-now`), `odds_seasons` (blank = download nothing), `max_credits`, `dry_run`, `goal_forward_reason` (opens the goalscorer forward window; blank uses the recorded 1 Nov opening, `player_goals.FORWARD_OPENED`). | 0 unless `odds_seasons` is set |
| `odds-check.yml` | Diagnostics and research; never pushes. `task`: coverage, props, match, shots, signals, lab, lab-holdout, lab-coverage, lab-edge, lineups, totals, corners, corners2, corner-markets, corner-moves, corner-coverage, corner-recal, cup-corner-coverage, cup-corners, corner-history, comebacks-fetch, comebacks, comeback-plan, comeback-fetch, comebacks2, comeback-research, cashout, heavy-favourites, timelines-fetch, timelines, inplay-probe, dk-history, markets, goalscorer, goalscorer-probe, goalscorer-backfill, goalscorer-paper, market-probe, assist-lab, espn-players, espn-b, espn-b-check, player-lab, goal-lab, goal-league, goal-leagues, team-totals, band-edges, strategy-search, dk-gap-counts, close-gap, close-check, residual-map, lasso-residual, market-moves, lasso-coverage, tuning-bias, model-assumptions, espn, understat, understat-restore, understat-backfill, understat-seed (copy raw-data-'s Understat match files into a league's shard, default branch only; `docs/caches.md`). Other inputs: `cap` (credit cap for coverage, props, corner-markets, goalscorer, goalscorer-probe, goalscorer-backfill, markets, corner-history, inplay-probe, comeback-fetch, dk-history; 0 = dry run; only these get the key), `league`, `leagues` (markets/espn: e.g. `E2,E3` or `UCL,UEL,UECL`, with free name checks), `reason` (opens a locked holdout or forward window once), `finalists`, `holdout_season`, `stack_base`, `after` (team-totals confirmation), `hist_dates`, `seasons`, `design` (comeback-fetch / comebacks2: B or C; goalscorer-backfill: dev, forward or gaps). | 0 except the capped tasks |
| `caches.yml` | Keep-alive and the paid-odds archive (owner, 28 Oct; `docs/caches.md`). Mondays and Thursdays 04:23 UTC (twice a week: a margin against the 7-day eviction) plus dispatch (`archive`, default on; `test_fallback`). `keepalive` (matrix): restores every cache with its exact key prefix and paths, logging hit or miss, files and size; warns when a paid cache missed. Packs each paid cache (`cache_archive.PAID`) as tar + zstd and, on the default branch, replaces its asset on the release `paid-odds-archive` only when `content_sha256` changed. `manifest` writes data-log `archive/manifest.json`; `verify` downloads every asset back and checks its sha256; `usage` lists every cache against the 10 GB limit and flags prefixes not kept alive; `fallback-test` forces a miss (dummy key) and rebuilds each paid cache from the archive. A push to a `team/` or `lead/` branch that edits it runs a dry run (no upload, no data-log write). | 0 (no key) |
| `goalscorer-test.yml` | Priced goalscorer test (§16), step 3: dispatch only (`design` dev). Matrix job per league (E0, SP1, D1, I1, F1): restores `raw-data-`, `understat-<league>-` and the paid `player-odds-history-` (with the archive fallback), runs `goalscorer-dev`; a pool job downloads the five artifacts and runs `goalscorer-dev-pool` (T by the volume rule, development-only description). No key, never pushes. | 0 |
| `tuning.yml` | Model tuning programme (Research lab 2, 8 Nov; `docs/lab.md`): dispatch with `phase` (`bias` = phase 1, `ceiling` = phase 2, `grid` = phase 3); a job per league (restores `raw-data-`, `xg-good-` with the archive fallback and `understat-<league>-`; `ceiling` also the paid `odds-history-`, restore only, with the archive fallback), then a pool job. No key, never pushes; results in the log and a 7-day artifact. | 0 |
| `ci.yml` | Every push and PR. Job `test`: `uv sync --frozen`, ruff format check, ruff check, pytest, `node --check web/app.js`, and the bet-alert Worker's tests (`node --test push/test/*.test.mjs`, no Cloudflare account). Job `web` (pinned to `ubuntu-24.04`: Playwright 1.56.1 can't install Chromium on the Ubuntu 26.04 image `ubuntu-latest` has started handing out): Playwright Chromium (cached; install step limited to 5 min) runs `tests/web/smoke.mjs`; a skip fails; screenshots uploaded on failure. No secrets. | 0 |

- After `players.yml` or `backfill.yml` writes a backtest, dispatch `publish.yml` so the app picks it up.
- Caches: `raw-data-*` (Understat), `xg-good-*` (the last good Understat league files), `odds-history-*`, `player-odds-history-*`,
  `cup-odds-history-*`, `comeback-odds-*`, `inplay-probe-*` (paid odds), `cup-espn-*` (ESPN cup days),
  `understat-<league>-*` (the Understat match files: five shards on `data/raw/understat_matches`, restored together, each saved from the default branch only when a run added files, archived as `ARCHIVED_FREE`; `docs/caches.md`), `comebacks-<league>-*`, `espn-timelines-*`, `cup-corners-*`. Never
  delete the paid ones. `caches.yml` keeps every cache in use twice a week (a missed cron is covered by `closes.yml`'s
  caches heartbeat: a dispatch once its newest run that was not cancelled is 84 h old) and archives the paid ones,
  plus `xg-good-` (free, `cache_archive.ARCHIVED_FREE`, lead, 7 Nov),
  as release assets (`paid-odds-archive`, manifest on data-log `archive/manifest.json`); every
  step that restores a paid cache is followed by `.github/actions/paid-archive-restore`, which
  rebuilds a missed cache from the archive before anything can buy (`docs/caches.md`).
  A new cache needs a keep-alive matrix row (`tests/test_cache_archive.py` checks it). A cache
  saved in a job that can get `ODDS_API_KEY` must be in `cache_archive.PAID` or in
  `cache_archive.FREE` (with why it holds nothing bought). A paid cache restored there is saved by
  an explicit save step under `always()`. A paid run's workflow ends with an `archive` job that
  dispatches `caches.yml` (default branch only), so a purchase is archived within minutes. Paid
  fetches run from the default branch: caches saved on a work branch are invisible to `caches.yml`.
  The live FanDuel player lines are the one live dataset not on data-log (cache only;
  `docs/caches.md`).
  The first run (28 Oct) found `odds-history-` and `cup-odds-history-` already evicted. Their raw
  bodies are lost, but what was parsed from them is safe on data-log (`E0_dk.json`,
  `UCL_closes.jsonl`). The comeback (1.5 MB packed) and FanDuel (1.2 MB) caches are archived.

## The Odds API

- Repo secret `ODDS_API_KEY`, ~5M-credit plan since 28 Oct (was 100K), **shared with the owner's baseball app**.
  Read the balance from the publish log ("credits left") or a backfill log. Never print the
  key or write it into logs, data, the ledger or commits. Only the lead sets credit caps;
  the default cap is 0.
- Billing: one credit per market per region per call; up to ten books in one call count as
  one region. Historical event odds cost about 10 per region per market; empty snapshots less.
- **Match odds: h2h at ten books in one call** (owner, 28 Oct; `odds_feed.BOOKMAKERS`:
  draftkings, pinnacle, fanduel, betmgm, williamhill_us (Caesars), betrivers, fanatics, espnbet,
  bovada, betonlineag). Up to ten books bill as one region, so it should still be 1 credit a
  refresh; publish prints each league's `x-requests-last` ("Odds call cost …"). DraftKings
  stays the book trades open at; the others feed the every-book log, Pinnacle's live close and
  the best US price. DraftKings lists no main soccer `totals`. The budget still counts 2 a
  call (`BUDGET_COST`).
- **In-play h2h** (lead brief 2, 28 Oct; `inplay_log.py`, `inplay.yml`): the same live `/odds`
  call with the same ten books, made at kickoff + 55 and + 75 minutes for each kickoff
  cluster. That is 1 credit per league per cluster per snapshot, about 580 a month for the
  nine live competitions plus about 1,100 for the odds-only ones (`inplay_events`), with a
  guard of 3,000 a month. Their kickoffs come from the free `/events` list (0 credits,
  checked on every call).
- **Team totals:** `/events/{id}/odds`, `bookmakers=fanduel,bovada,pinnacle`,
  `markets=team_totals,totals`, 2 credits a call, E0, SP1, D1, I1, F1 (`team_totals.py`).
  Pinnacle quotes no goal team totals on this API.
- **Team corners:** `alternate_team_totals_corners`, `bookmakers=pinnacle,draftkings`, 1 credit
  a call, E0, SP1, D1, I1, F1, E1 (`corners_live.py`). DraftKings doesn't list it in E1.
- **Player shots: FanDuel**, over sides only, whole numbers meaning "at least X"; an over wins
  at `count >= ceil(line)`; implied chance = 1/odds (margin included). Cached FanDuel
  history covers 2023/24 (sparse), 2024/25 and 2025/26. DraftKings has no EPL player props here.
- Every paid path keeps 3,000 credits in reserve on the freshest balance and counts cost from
  `x-requests-last`.

## Code map (`src/soccer_stats`)

**Leagues, match model and odds**
- `leagues.py`: the registry `LEAGUES` (football-data code, name, Understat name or None,
  Odds API sport key, `live`, `odds_policy`, `cup`). E0 policy `always`; every other live
  league `matchday`. `live_codes()` lists live leagues, E0 first. UEL/UECL are off (test
  `test_off_leagues_stay_out_of_every_live_list_and_data_json`). How to switch one on and
  what it costs: `docs/leagues.md`.
- `data.py`: football-data loaders; `pinnacle_closes`/`pinnacle_only` and `pinnacle_prices`
  return Pinnacle's own prices (no average/Bet365 fallback). `_fetch(..., validate=)`: a body
  failing `validate` is never written, the good cached copy is kept (named in `data.STALE`), and
  a cached file failing it counts as missing (`BadResponse` when there's no good copy).
  `xg.py`: Understat xG merged onto football-data (`TEAM_NAMES`). `fetch_season` validates with
  `check_league_json` (JSON with a `dates` list, not HTML; `player_data.fetch_match` uses
  `check_match_json`), `stale_ok`. `with_xg` loads each league-season on its own: a missing
  season costs only its matches (goals there) and the error names it and any stale file.
  `GOOD_DIR` (`data/understat_good`, cache `xg-good-` in publish.yml, saved under a key of the
  files' hash, under `always()`): `fetch_season` puts its copy over the cached file when
  the copy is better (`restore_good`) and mirrors every better good file into it
  (`keep_good`); better = the other is missing or bad, or more played results, or as many
  and a newer modification time (`_better`). Only files passing `check_league_json` are ever
  written there, and an empty match list is refused while a kept file has results. Every
  workflow that loads Understat restores it (publish, players, goalscorer-test, backfill,
  odds-check); only publish and `task=understat-backfill` save it. A backfill and a publish
  saving it at the same moment can drop the other's additions: acceptable, since publish
  re-mirrors from raw-data on its next run and the backfill can be rerun. Used for the default raw folder only. Each
  publish restores it, adds and saves the union, so it keeps every season ever loaded
  (keep-alive row in caches.yml). `backfill(leagues, years)` (CLI `understat-backfill
  --leagues --seasons`, `odds-check.yml` `task=understat-backfill` with `seasons`/`leagues`;
  saves `xg-good-` on the default branch only) loads old seasons into it: Research needs
  SP1/D1/I1/F1 2017/18–2023/24 and E0 2019–2021, which no cache holds since the
  `understat-<league>-` caches were evicted. Run it once Understat is back.
  `probe` (CLI `understat-probe`, `odds-check.yml` `task=understat`, also lists the raw-data
  caches held) and `repair_from` (CLI `understat-repair`, `task=understat-restore` with
  `restore_key` = an older raw-data cache's run id: good league files copied over bad ones,
  saved as the newest `raw-data-` on the default branch only). `publish.xg_status`/`xg_line`
  print one line per Understat league ("xG La Liga: 81% of fit matches, this season 0%"), with
  "WARNING: no xG, goals-only model" or "WARNING: xG missing for this season's matches".
  `xg_wayback.py` (lead, 7 Nov; CLI `understat-wayback --leagues --out --minutes`, `odds-check.yml`
  `task=understat-wayback`; free, no key, counts only): for each missing season (`WANTED`: E0
  2017–2021, SP1/D1/I1/F1 2017–2023) the Wayback Machine's CDX captures (status 200) of the JSON
  endpoint (`xg.URL`) and of the league page (`PAGE`, whose HTML embedded `datesData`/`teamsData`/
  `playersData` as `JSON.parse('\xHH…')`); the latest capture after 1 July of the season's end
  first, at most four downloads (`id_` raw bytes), `parse` into the fetcher's {dates, teams,
  players}, `check_league_json`; one `WAYBACK_PROBE` row per league-season (captures, status,
  kind, captured, after_season, matches, played, teams, players, sha256, `source: "wayback"`,
  football-data's `fd_matches`, `complete`) and a table. `--out` keeps the decoded files (the
  artifact), never `xg-good-`. `PAUSE` 1.5 s between requests, retries on 429/5xx.
  `best_capture` keeps the most complete good copy (stops at one with every football-data
  match played, else the most played, `MAX_DOWNLOADS` 10). `--mode compare` (`design=compare`,
  step 1, lead 7 Nov): each held season in `COMPARE` (E0 2022–2023, SP1 2024, D1 2024) against
  its copy, match by match on id, teams, datetime, goals and xG (`compare`: differ, fields,
  `max_xg_diff`, `XG_TOL` 1e-6). `--mode load` (`design=load`, default branch only, step 2):
  every wanted season's best copy, loaded only when `complete` through `xg.keep_good` (never
  over a better file), each logged in `data/understat_good/sources.jsonl` (`SOURCES`: league,
  season, source "wayback", url, captured, played, fd_matches, file, sha256, loaded_at); the
  run saves `xg-good-` and dispatches `caches.yml`.
  `--mode goals` (`design=goals`, lead 7 Nov; read-only): every season in `sources.jsonl` joined
  to football-data as `xg.attach_xg` joins them (home, away, date ±2 days; `goals_check`):
  football-data and Understat matches, joined, goals disagreeing (with examples), Understat
  teams that never joined. Log lines `WAYBACK_GOALS`.
  `players.py`: FPL availability → team adjustments (E0).
  `MATCH_RIDGE` / `match_ridge(code)` in `leagues.py` (8 Nov; `tests/test_leagues.py` pins
  them) and `dashboard.match_model(league, xg_weight)`: the live match model, used by
  `dashboard.fit_model(..., league=)` (publish's live fits and E0's replay), `fit-match-blends`
  and `cli._early_preds` (backtest-lean, backtest-edge12, backtest-dk-prices, backtest-dnb).
  Research and lab paths (edge12_filters, band edges, match-markets, goalscorer, tuning) keep
  their own settings.
  `markets.py`: score matrix → market chances. `odds.py`: odds conversion, margin removal.
- `models/dixon_coles.py`: the match model; `ridge` and `neutral` options for the cup model,
  off by default. `rho_option` (research only, Model evaluation and tuning, 8 Nov): None =
  today's free ρ in [−0.3, 0.3]; `{"fixed": v}` holds ρ at v (`{"fixed": 0.0}` = no low-score
  correction); `{"penalty": k}` adds k·ρ² to the loss; `tests/test_dixon_coles.py` pins the
  default fit.
- `backtest.py`: `walk_forward` (weekly refits on earlier matches; the final partial week is
  predicted too), the DraftKings backtest (`dk_trades`, `dk_strategies` raw/blend sweeps with
  bootstrap ranges, `dk_log_loss`) and `dk_tiers` (Lean replayed on it; `E0_dk.json` → `tiers`).
- `match_calibration.py`: blend `score_k = a_k + b·log(price_k) + c·log(model_k)` (1X2; logistic
  for two outcomes), fitted on Pinnacle's close beside walk-forward model chances, refitted
  every 28 days on earlier matches. `sigma(coef, market, model)` = sd of (blend − price) on
  the fit rows; `league_fit(rows, fit_date)` = one league's live h2h fit (`coef`, `sigma`,
  `matches`, `fit_from`, `fit_to`, `fit_date`, `refit`, `walk_forward` check);
  `without_model` = the blend with c = 0; `training_rows`, `MIN_ROWS` 300. `E0_dk.json` →
  `blend.live.{h2h,totals}.coef` is E0's older fit (its totals part is still used for `p_bet`).
  Row weights and extra signal columns exist for research (`RESEARCH_GROUPS`).
- `fit-match-blends` (CLI; `backfill.yml` `match_blends`): per live league `walk_forward` from
  2022-07-01 (burn-in 2, xG weight 0.7, 0 for goals-only leagues) beside Pinnacle's own close,
  then `league_fit` today; UCL via `cup_model.blend_entry`. Writes `match_blends.json` =
  `{generated_at, pool, from_season, leagues: {code: {coef, sigma, matches, fit_from, fit_to,
  fit_date, refit, xg_weight, coverage, walk_forward}}}` and a `MATCH_BLENDS_JSON` log line.
- `lean_backtest.py` (CLI `backtest-lean`): Blend Lean walk-forward per league at Pinnacle's
  early price (decision day = kickoff − `EARLY_LEAD` 4 days; fits every 28 days on matches
  before the block; σ per fit; bets via `trades.lean_pick`, $1, `driver` from the c = 0 blend,
  CLV vs Pinnacle's Shin-fair close). Seasons scored only when early and close coverage are
  both ≥ 90% (2019/20–2024/25). `lean_backtest.json` = `{generated_at, kind, title, note, rule,
  leagues: {code: {name, kind, coverage, seasons_included, seasons_excluded, training_matches,
  fits, first_fit, sigma, candidates, xg_weight, lean, strong, by_season} or {error}}, all: {lean,
  strong, by_season, by_league}, draftkings_replay, bet_fields, bets_total, bets}` (bets newest
  first, ≤ 6,000; metrics `bets, wins, win_rate, breakeven, roi, roi_ci95, profit, avg_odds, avg_z,
  z_realized, clv, clv_ci95, clv_bets, beat_close, by_market`, plus `by_driver`). `app_section`
  trims to the newest 200 bets or returns `{available: false, note}`.
- `edge12_backtest.py` (CLI `backtest-edge12`): Model 12% replayed the same way (`best_pick` at
  12% on the raw model, $1); metrics add `model_p`, `avg_edge`. `edge12_backtest.json` has the
  same shape with `edge12` in place of `lean`/`strong` and `all.leagues`; `draftkings_replay`
  names `E0_dk.json`. Log line `EDGE12_BACKTEST_JSON`.
- `dk_price_backtest.py` (CLI `backtest-dk-prices [--leagues]`; lead, 28 Oct; method in
  `docs/leagues.md` "Backtests at DraftKings' prices: method", written before the run): both
  live rules at DraftKings' own historical prices, from the ten-book bodies of every league
  bought (`bought_leagues`).
  - `load_books`, `quote`: the latest snapshot at or before a time, the quote ≤ 6 h old.
  - `unmatched_names`: feed names that don't land on football-data's (a `TEAM_NAMES` gap);
    each league entry carries them, and the log prints them.
  - `candidates`: DraftKings' 1X2 at kickoff − 48 h (entry, Shin-fair `mkt_` for the blend),
    Pinnacle's close (judged CLV) and DraftKings' close (`clv_dk`) from the close snapshot, in
    the seasons the Pinnacle backtests score.
  - `league_reports`: Model 12% = `edge12_filters.bets` baseline (+ `p_blend`); Lean =
    `lean_backtest.walk_forward` + `bets`. Each report is in the Pinnacle reports' shape,
    `kind: "draftkings"`, coverage rows (`early_share` = DraftKings at the look,
    `close_share` = Pinnacle's close in the body), `clv_dk`, and `pinnacle_same_matches`
    (the same rules on the same matches at Pinnacle's early price).
  - `build_files`: `lean_backtest.build` / `edge12_backtest.build` relabelled, plus `book`,
    `verdict` (pooled CLV range above 0; Lean `live_rule` and `all_odds`) and
    `coverage_note` (`coverage_note(leagues)`: the fixed text plus each scored season
    under `PARTIAL_BELOW` 90%, by name, from `partial_coverage`: DraftKings priced under 90%
    of matches, or Pinnacle's close on under 90% of those; also saved as
    `partial_coverage` [{league, name, season, priced, pinnacle}]). A partial season counts
    only the matches priced: nothing drops a season for low coverage.
  - Output: data-log `backtest/lean_backtest_dk.json`, `edge12_backtest_dk.json`, via
    `backfill.yml` `dk_price_backtest`, published as
    `portfolio.strategy_backtests.lean_dk` / `.edge12_dk` (`paper._dk_section`). Log line
    `DK_PRICE_BACKTEST_JSON`.
- `dnb_backtest.py` (CLI `backtest-dnb`; owner, 24 Oct; `docs/lab.md` "Draw no bet"): both match
  rules as draw no bet beside their 1X2 versions on the same scored matches (the eight domestic
  leagues, `lean_backtest`'s seasons). DNB price = side × (1 − 1/draw) from Pinnacle's early 1X2
  (`dnb_odds`), fair = Shin 1X2 without the draw (`fair_dnb`); chances = the model's and the
  Lean backtest's blend without the draw; σ_DNB per fit (`sigma_dnb`); rules `dnb12`, `dnb_lean`,
  baselines `x12`, `x_lean`; a draw refunds. Metrics add won/drawn/lost, `hit_rate`, `clv` per
  stake not refunded and `clv_staked`, `profit_sd`, `bets_for_5pct`; `ah0` = the real Pinnacle AH 0
  check; `verdict` = pooled CLV 97.5% range above 0. Log line `DNB_BACKTEST_JSON`. Not in the app.
- `backcast.py` (owner, 28 Oct): the shared backcast for any new strategy or track.
  `START` 14 Oct; `observations(log, until, start)` yields (now = `logged_at`, card slice, download
  time) per logged DraftKings h2h row, oldest first; `mark(t, **extra)` sets `backcast: true`,
  `backcast_from: "odds_log"`; `block(trades, defined_at, note=, started=, **extra)` = a section's
  `backcast` block `{applied, started, until (= defined_at), defined_at, trades, settled (won, lost
  or a refunded push), from, to, note, descriptive: true, ...}` over the trades opened before
  `defined_at`. Used by `paper_dnb.backcast` and `paper.lean_backcast` (which adds `lean_started`).
- `paper_lineshop.py` (owner-approved 5 Nov; `docs/lab.md` "Line shop vs Pinnacle"): the line
  shop track. `SHOP_BOOKS` (draftkings, fanduel, betmgm, betrivers; also the tie order),
  `THRESHOLDS` {lineshop 0.02, lineshop_1pct 0.01}, `FRESH_MINUTES` 15, `BACKCAST_START` 28 Oct.
  - `evaluate(state, moment)`: per outcome the best fresh shop price × Pinnacle's Shin fair − 1,
    the largest gap (ties home, draw, away); None when Pinnacle is missing or stale.
  - `first_entries(books, thresholds, until)`: per match (home, away, kickoff) its moments
    (each `logged_at` before kickoff), each book's quote = its latest row logged at or before
    the moment (the log keeps changed quotes only), the first moment per track; nothing later
    is read.
  - `new_trade`: `trades.new_trade`'s shape with id + `|lineshop` / `|lineshop1`, `bet_type`
    "lineshop", `portfolio` moneyline, `strategy`, `book`, `book_name`, `gap` (= `edge`),
    `pinnacle_fair` (= `model_p`, Kelly's chance), `pinnacle_fair_prices`,
    `pinnacle_entry_prices`, `pinnacle_fetched_at`, `pinnacle_age_min`, `entry_prices` (the
    book's 1X2), `price_age_min` (logged_at − the book's last_update), `logged_at`; the 1%
    line adds `variant_of`, `descriptive: true` (never `shadow`, which the app reads as Lean's
    "no trade opened"); a moment before `defined_at` is marked backcast (`backcast_from`
    "books_log").
  - `update_ledger(ledger, books, results, now, league, defined, espn, fixtures)`: opens, closes
    (`close_*`, `clv_pinnacle`, `beat_close_pinnacle` from Pinnacle's last logged quote;
    `book_close_*`, `clv_book` from the entry book's), settles as the match trades
    (football-data, else ESPN; moved or 14 days without a result voids; `result_check`).
  - `defined_at(log_dir, now)` writes or reads `paper_trades/lineshop_defined.json`.
  - `sections(trades, defined, now)`: `paper.strategy_section` for each track (rule
    `clv_field` "clv_pinnacle", `p_source` "pinnacle_fair") plus `defined_at`, `note`,
    `age_note`, `books` (trades per book), `lineshop_trades`, `backcast` (`backcast.block`
    from 28 Oct with `exception`); the main line adds `judged` (`judged(trades, defined, now,
    log_dir)`: `{since, target 300, bets, final, verdict}`; the first 300 bets from `defined_at`
    (not backcast, no voids) are read only once every one has a final close (`_final`: settled,
    or kickoff over `FINAL_AFTER` 1 h ago), then stored in data-log
    `paper_trades/lineshop_verdict.json` with their ids and never recomputed: `frozen`,
    `read`, `read_at`, `clv`, `clv_ci95`, `missing`), the shadow `variant_of`
    "lineshop", `adds` "threshold", `compare` (descriptive). `paper._run_lineshop` runs it
    after the DNB tracks (a failure costs only the track); `portfolios_section(lineshop=)`
    puts both sections right after Blend Lean's and the trades in Moneyline's live
    `lineshop_trades`; `awaiting_results` includes them. Log line "Line shop vs Pinnacle: …".
- `paper_dnb.py` (owner, 26 Oct; `docs/leagues.md` "Draw no bet tracks"): the live DNB tracks
  beside the match strategies. `trades.py` holds the maths and rules (`dnb_odds`, `dnb_prices`,
  `fair_dnb`, `without_draw`, `dnb_pick_12`, `dnb_pick_lean`, `settle_dnb`, which pushes on a draw,
  `dnb_clv` giving (CLV, CLV per $), `dnb_rule(parent, track)`, `DNB_TRACKS`, `DNB_LABELS`,
  `DNB_FROM`, `DNB_SUFFIX` "|dnb"); `dnb_backtest` uses the same functions.
  - `update_ledger(ledger, cards, odds_source, results, now, league, rules, ref, odds_log=,
    espn=)`: the parent's gates; ids are the parent id plus "|dnb"; `bet_type: "dnb"`,
    `strategy` = the track, `variant_of`, `entry_prices`, `p_model`, `p_blend` (Kelly), and for
    Lean `z`, `sigma`, `p_bet`, `odds_range`.
  - The close comes from the odds log (`clv_dk`, `clv_dk_staked`); settlement gives
    `clv_pinnacle` and `clv_pinnacle_staked`, plus `_fd_check` for ESPN settlements.
  - `section` = `strategy_section` plus `variant_of`, `adds: "dnb"`, `filter` None, `defined_at`,
    `note`, `dnb_trades` and `compare` (`{since, descriptive, track, parent, clv_per_dollar:
    {clv_dk, clv_pinnacle: {track, parent}}, note}`).
  - `backcast(ledger, odds_log, league, rules, ref)` (owner, 28 Oct): both tracks replayed from
    `backcast.START` (14 Oct) to `DNB_FROM` through the shared open step (`_open`) on each logged
    h2h row at its `logged_at`, with the live gates and rules (Lean at today's `sigma_dnb`,
    `sigma_from` "26 Oct refit"); entries get `backcast: true`, `backcast_from: "odds_log"`, are
    opened once (a match with a live trade is left alone), then close and settle as live.
    `section` adds `backcast` (`backcast.block`).
  - `paper.run` → `_run_dnb` (a failure costs only the tracks; it runs `backcast` before
    `update_ledger`); `portfolios_section` puts each
    track after its parent's sections and adds `live.dnb_trades`; `awaiting_results` includes
    the tracks.
  - `match_calibration.sigma_dnb` gives `league_fit`'s `sigma_dnb`; `publish.LEAN_CARD_KEYS`
    and `trades.lean_rule` carry it.
- Calibration in both files (owner, 22 Oct): each league report and `all` carry `calibration =
  {all_outcomes: {model, blend (Lean file only), price}, bets, note}`. `all_outcomes` scores every
  outcome (home/draw/away) of every scored match (Lean: matches with a blend fit; Model 12%: every
  candidate) on the same rows: the model's raw walk-forward chance, the blend `pb`, and the
  margin-free price (Pinnacle's early; DraftKings' close for UCL), the price given as the others'
  `implied`. `bets` = the strategy's own picks (`p_bet` for Lean, `model_p` for 12%, `predicted_from`
  names it) vs 1/odds vs won. Each is a `calibration.reliability` dict. The outcome rows ride in
  each report under `lb.OUTCOMES` for the pooled view and are never saved (`lb.saved`). Log lines
  `LEAN_CALIBRATION_JSON` / `EDGE12_CALIBRATION_JSON` (n, slope and range, Brier, log loss per
  series; the bets' predicted, implied, won).
- Bands in both files (owner via the Research lab, 23 Oct; `bands.py`): every league entry
  (UCL included, not `{error}` ones) and `all` carry `by_odds_band` (`ODDS_BANDS` ≤1.50,
  1.50–2.00, 2.00–3.00, 3.00–5.00, >5.00, lo < odds ≤ hi; empty bands kept as `bets: 0`;
  `{lo, hi, bets, share, wins, win_rate, breakeven, roi, roi_ci95, clv, clv_ci95}`),
  `by_edge_band` (five bands of the claimed edge, `claimed` = chance × odds − 1: `model_p` for
  Model 12%, `p_bet` for Lean, which adds the mean `z`; the band dict adds `claimed`) and
  `by_clv_band` (five CLV bands with their ROI). Edge and CLV cuts are the pooled domestic bets'
  quintiles, computed once in `build` and applied to every league; the file's top-level `bands`
  = `{odds_bands, edge_cuts, clv_cuts, edge_from, note}`. Every bet counts (not the trimmed
  rows); ranges resample matches (`boot_mean`, 2,000 draws). Log lines `LEAN_BANDS_JSON` /
  `EDGE12_BANDS_JSON` (pooled and UCL). `app_section` passes them through.
- Sizing in both files (owner, 24 Oct): every league entry (not `{error}`) and `all` carry
  `sizing` (`sizing.backtest_sizing`, every bet in time order, one bankroll for the pooled
  domestic bets): `{flat, kelly}` on `p_bet` in the Lean file; `{flat, kelly, kelly_raw}` in the
  Model 12% file, Kelly on `p_blend` (`edge12_backtest.with_blend`: the Lean backtest's own
  per-block blend for the bet's side, NaN before a league's first fit, so no stake) and
  `kelly_raw` on `model_p`. Log lines `LEAN_SIZING_JSON` / `EDGE12_SIZING_JSON` (no curves). Per-bet stakes (owner via the lead, 7 Nov; display only, for the app's Flat/¼ Kelly
  switch): each compact bet row ends with `sizing.KELLY_BET_FIELDS` = `kelly_stake`,
  `kelly_profit`, `bankroll_before`, `kelly_from` (`sizing.with_kelly_bets`: the same
  `simulate(..., log=True)` on the same rows, order and chance as the `kelly` block, so the
  stakes add up to its profit). The early-price leagues come from the pooled simulation
  (`kelly_from` "pooled" = `all.sizing.kelly`), a `kind: "close"` league (UCL) from its own
  (`kelly_from` = its code, decided at the close); `lean_backtest.kelly_rows` builds them for
  both files and the DraftKings ones (`build_files` reuses the builders). Model 12%'s are Kelly
  on `p_blend` (stake 0 before a league's first fit); `app_section` passes them through.
- `sizing.py` (owner, 24 Oct; display only): Kelly sizing tracked beside flat $10 over the same
  trades or backtest bets. `KELLY_FRACTION` 0.25, `KELLY_CAP` 0.05, `BANKROLL_START` 1,000,
  `KELLY_CAP_USD` 50 (= 5% of the start; owner, 8 Nov: a fixed $50, not 5% of the current
  bankroll), `FLAT_STAKE` 10; `kelly_f(p, d)` = (p·d − 1)/(d − 1), `kelly_stake(bankroll, p, d)`
  = min(¼ f*·bankroll, $50, bankroll) (0 when f ≤ 0, no p or no bankroll); the log's `capped` =
  the $50 bound and `fraction` = the stake's share of the bankroll at open; `simulate(bets, stake_fn)` (events in time order: a stake uses the
  bankroll from bets settled at or before its open, P/L at settlement, pushes/voids return the
  stake) → `{bankroll_start, bankroll_now, profit, staked, roi_on_staked, max_drawdown,
  max_drawdown_pct, growth_per_bet (log(end/start) per settled bet), bets, bets_settled,
  bets_staked, bets_zero_stake, median_stake, curve [{date, bankroll}] (≤ `MAX_CURVE` 200),
  stakes}`; `block` adds `fraction, cap, stake (flat), p_source, p_note, bets_no_chance, note`.
  `live_sizing(trades, rule)` = `{flat, kelly, kelly_raw (Model 12%: raw model_p, "over-confident"),
  blend_from (Model 12%: counts by p_blend_from)}`, only `kelly` keeps `stakes` {trade id: stake}
  and `log` (owner via the lead, 5 Nov; `kelly_log` on `simulate(..., log=True)`, which records
  each bet's bankroll at open and after settlement and leaves every other number unchanged): one
  row per trade, oldest first, `{id, opened_at, settled_at, league, match, pick, odds, chance,
  kelly (full f*), fraction (the stake ÷ the bankroll at open, 0 with no stake), capped?, bankroll_before, stake,
  status, push?, profit, bankroll_after, reason? ("no edge on the chance" / "no chance" / "no
  bankroll", only with no stake), flat_profit}` (flags and reason only when set);
  `chance`: Lean `p_bet`, Model 12% `p_blend`, corners model_p ÷ (1 − p_push), the line shop Pinnacle's fair chance (`p_source` "pinnacle_fair" sizes on `model_p`), the
  goalscorer track model B's (`p_source` "model_b", also `model_p`).
  `backtest_sizing(df, p_col, p_source, raw_col=, lead=)` (open = kickoff − `BACKTEST_LEAD` 4
  days, 0 at the close; no stakes kept).
- `calibration.py`: `reliability(pred, won, implied=None, edges=EDGES, min_n=20, groups=None,
  few_below=None)` = `{n, wins, predicted, implied?, realized, brier, log_loss, intercept,
  intercept_ci95, slope, slope_ci95, bins: [{lo, hi, n, wins, predicted, implied?, realized,
  realized_lo, realized_hi, few?}]}` (`few: true` when n < `few_below`).
  Bins on the predicted chance at 0–10, …, 60–70, 70–100%; empty bins dropped, a bin under 20 rows
  joins the next (the last joins the one before); Wilson 95% ranges. Recalibration logit(won) = a
  + b·logit(pred) by Newton, 95% ranges from standard errors, cluster-robust over `groups` (one
  id per match); slope < 1 = over-confident; None under 10 rows or one outcome. Binary log loss
  per row (not the 1X2 one). `outcome_rows` (wide `<prefix>_<outcome>` → one row per outcome,
  `group` = key|row) and `series_report`.
- `equations.py`: `section(data)` → `portfolio.models` = `{order, match, blend, corners_f}`, each
  `{key, name, equation (lines), terms, note, leagues: {code: {name, ...}}}` from data.json only:
  `match_model` (publish.`fit_info`: `kind` domestic/cross_league, `intercept`, `home_adv`, `rho`,
  `xi`, `half_life_days`, `xg_weight`, `ridge`, `matches`, `teams`, `fit_from`, `fit_to`; E0 from
  `build_data`, the others from `league_fixtures`/`cup_league_fixtures` via the odds source's
  `model_fit`, popped before `odds_sources`), `match_blends.leagues` (`coef` as {a_draw, a_away, b,
  c}, `sigma`, `matches`, `fit_from`, `fit_to`, `fit_date`; the blend card also carries
  `odds_range`, `odds_range_from`, `odds_range_note` and an equation line for the range) and `corners_model` (now with
  `alpha_home`/`alpha_away`).
- `cup_backtest.py`: the Champions League in both files (`leagues.UCL`, `kind: "close"`, out of
  `all`): `cup_model.history()` chances bet at DraftKings' bought close, CLV vs Pinnacle's
  close at the same moment (it mostly measures the gap between the books). Lean needs 300
  earlier rows, so it scores few blocks; `note` says how many. No closes file = `{kind, error}`.
- `match_markets.py`: research only. 1X2, O/U 2.5 and Asian handicap vs Pinnacle; `clean_prices`.
- `odds_feed.py`: live DraftKings odds and the credit budget. `policy_floor`: E0 every 1 h (15 min
  within 2 h of a kickoff); matchday leagues nothing without a kickoff within 48 h, then 3 h,
  1 h within 6 h, 15 min within 2 h (`KICKOFF_INTERVAL_HOURS` 0.25 since 28 Oct; 30 min
  before). `refresh_interval_hours` can split the budget, but since the ~5M plan (owner, 28 Oct)
  every league budgets with share 1, so refreshes follow the policy floor. A close run (publish
  `run_kind` "close") refreshes h2h inside the floor for a league with a kickoff in its own
  cluster (lead, 9 Dec; `close_refresh_due`: after now and at or before `close_until`, else within
  `CLOSE_REFRESH_MINUTES` 28; not within `CLOSE_REFRESH_GAP` 3 min of the last download; never
  while paused; `OddsStatus.close_refresh`), about 1 credit per league per cluster. Before it,
  the −25 goalscorer run's refresh made the −15 close run reuse its body (15-min floor), so the
  every-book log's last Pinnacle quote, the line shop's judged close and `clv_pinnacle_live`,
  sat ~24 min out wherever a goalscorer run preceded the close (E0, SP1, D1, I1, F1 and leagues
  sharing their clusters). Matchday leagues keep `MATCHDAY_RESERVE_CREDITS` 3,000 (on
  `latest_meta`), E0 `RESERVE_CREDITS` 20. `TEAM_NAMES` maps Odds API spellings to
  football-data's for every league (a missing one shows as a duplicate card;
  `tests/test_leagues.py` lists League One/Two's 48 clubs); `name_check` for free name checks;
  `estimate_credits` and `estimate_snapshot_credits` replay scheduled runs (CLI
  `estimate-credits`, `estimate-team-totals`); `TEAM_TOTAL_LEAGUES` = E0, SP1, D1, I1, F1.
  `BOOKMAKERS` (the ten), `SHARP_BOOK` pinnacle, `US_BOOKS`; `book_prices(ev)` = every book's
  h2h {home, draw, away, last_update}, `best_prices(books)` = {side: {odds, book}} among the US
  books; `parse_odds` adds a `books` column, `apply_odds` carries it, and cards get `books` and
  `best_us`.
- `odds_log.py`: the DraftKings log (`log-odds`, from the built `data.json`, no API calls): one
  row per fixture and market with prices, margin-free `fair`, `bookmaker`, `fetched_at`
  (`time_source`), `downloaded_at`, `logged_at`, the model's `p` and `p_bet`; deduplicated;
  quotes at or after kickoff skipped. `last_before(...)` = the live close. The every-book log
  (owner, 28 Oct): `book_rows_from_data` (one row per fixture and book from the card's
  `books`, field `book`), written to `odds_log/<code>_books_<YYYY-MM>.jsonl` (`append(...,
  kind=BOOKS)`, `load(..., kind=BOOKS)`; the DraftKings log never reads it);
  `last_before(..., book=)` picks one book. `log-odds` writes both ("Every-book log: …").
  `paper.pinnacle_live` gives every live h2h trade (and the DNB tracks) Pinnacle's live close
  from it (`pinnacle_live_close_prices`, `pinnacle_live_fetched_at`,
  `pinnacle_live_minutes_before`, `clv_pinnacle_live`; the summaries add `clv_pinnacle_live`),
  and new match trades record `best_us_odds` and `best_us_book` (`paper.best_us`).
- `odds_history.py`: historical match odds (cached). `backfill(..., books=, markets=,
  cost_per_snapshot=, guard_first=, max_call_cost=)`: the original E0 run asked DraftKings alone
  for h2h and totals (20 credits). The multi-league backfill (lead brief 2, 28 Oct; CLI
  `backfill-odds --books ten --guard 3 --looks 48`, `backfill.yml` `books=ten`, `league`) asks
  `TEN_BOOKS` for h2h (`TEN_BOOKS_COST` 10). It keeps every asked book (`compact_events(events,
  keep)`), stops a season whose first `GUARD_FIRST` 3 snapshots hold no DraftKings price
  (cached ones count), and stops on a call over 10. It reports `by_season` events,
  DraftKings and Pinnacle counts (`snapshot_counts`, `BACKFILL_ODDS_JSON`) and uses
  football-data's kickoffs (`data.season_kickoffs`). `docs/leagues.md` "DraftKings history".
- `dk_history.py` (lead brief 2, item 3, 28 Oct): DraftKings' historical pre-match odds.
  `probe(cap, leagues, seasons)` buys one bulk h2h snapshot per league and season at ten
  books (about 10 credits, `probe_time`: the first Saturday of November, 09:00 UTC), newest
  season first, a league stopping at its first season without DraftKings, within the cap
  and the 3,000 reserve (`CappedBudget`). Bodies go to `odds_history/<code>/` in the paid
  `odds-history-` cache, never bought twice; an error answer isn't cached. `estimate(kickoffs_by)`
  gives the distinct snapshots and credits per league and season (a 48 h look plus the close,
  kickoffs within 15 min sharing, 10 credits each). CLI `dk-history --cap N` (0 = estimate
  only); `odds-check.yml` `task=dk-history` (key only with a cap); log lines
  `DK_HISTORY_PROBE_JSON`, `DK_HISTORY_ESTIMATE_JSON`.
- `team_totals.py`: live team totals plus the match total. `due_snapshot`: "look" 18–30 h before
  kickoff, "close" within 30 min (75 min when no later scheduled run is left), no close in a run
  whose kind (`run_kind()`, env `PUBLISH_RUN_KIND`; blank = "scheduled") is in `NO_CLOSE_KINDS`
  (lineup, goalscorer; lead, 16 Nov) unless `NO_CLOSE_UNTIL` 18 min or less remain (no −15 run
  can follow); a "close" run (lead, 21 Nov) only for kickoffs up to its cluster's last
  (`close_until()`, env `PUBLISH_CLOSE_UNTIL`), else within `PLANNER_CLOSE_MINUTES` 28, never the
  last-chance close; a "scheduled" run (cron, heartbeat, manual; lead, 23 Nov: on 22 Nov the 11:05 cron took I1's 11:30 closes 24 min out) only with `NO_CLOSE_UNTIL` 18 min or less left, or as the last chance (no later scheduled publish run before kickoff, `_later_run`; also 30–75 min out); settle runs keep 30 min and the 75-min last chance; corners use the same function; both summaries record `run_kind`. Event ids from
  the cached DraftKings body; an (event, snapshot) in the call record is never fetched again.
  Before each call: balance − 2 ≥ 3,000 and month spend + 2 ≤ `MONTHLY_CAP` 20,000 (800
  until 28 Oct). An error
  part-way keeps the calls made and logs only the error type. Rows: per book, team (or `team`
  null and `side: "match"` for `market: "totals"`), line, both sides, Shin `fair_over/under`,
  `margin`, `fetched_at`, `minutes_before`, `p_model_over`; rows without `market` are team
  totals. `log` (CLI `log-team-totals`). `report`/`market_report` (CLI `team-totals-report`,
  `odds-check.yml task=team-totals`): the round-13 pre-registered test (anchors `fanduel_anchor`,
  `pinnacle_anchor`, the model, a 50/50 blend; counts only below the gate; `plumbing` never
  reads results). Log line "Team totals: N calls, C credits, R rows (T match totals); month M of
  20000 credits, credits left X".
- `corners_live.py`: live team corners. `TeamCornersF` = bake-off 2's model (f) (empirical-Bayes
  team for/against, NB2 per side), fitted on the 730 days before now, ≥ `MIN_TRAIN` 300, from
  football-data HC/AC. `add_model(cards)` sets card `corners = {model: "f", home/away: {mean,
  cdf}}` (P(corners ≤ k), k = 0..15) and returns `data.corners_model` per league (or `{error}`).
  `side_probs`, `pick(cdf, line, over, under, threshold)` (the better side if P(win) × odds +
  P(push) − 1 ≥ threshold; whole lines push). `run`: one call per (event, snapshot, group
  "team_corners") for `books_for(league, shop)`: `LOG_BOOKS` = `BOOKS` (pinnacle, draftkings; the
  tracks' books) + `SHOP_BOOKS` (fanduel, betmgm, betrivers, bovada; logged only, ≤ `MAX_BOOKS`
  10 = one region), `BOOKS` alone when `shop_off(calls, now)` (a call with the extra books
  billed > 1 this month; summary `shop_books`, `shop_note`), or Pinnacle alone in
  `PINNACLE_ONLY` (E2, E3); cap `CORNERS_MONTHLY_CAP` 20,000 (750 until 28 Oct) and the reserve checked at
  `expected_cost` (dearest corner call this month, ≥ 1); `LEAGUES` = E0, SP1, D1, I1, F1, E1, E2,
  E3. `paused_leagues(calls, now)`: in a `PINNACLE_ONLY` league, a snapshot kind ("look"/"close",
  counted apart) whose last `EMPTY_PAUSE` 6 answered calls logged no rows, over ≥ 2 runs or
  kickoff days, makes no call for `EMPTY_PAUSE_DAYS` 7 after the last (summary `paused` =
  `{"E2 look": until}`); never in the other leagues (the Championship's looks are often empty
  while its closes are priced). Rows: Pinnacle's two-sided lines, then DraftKings' and each
  `SHOP_BOOKS` book's (`book` names it; one-sided lines kept with the missing side and `fair_*`/`margin` None). `newest_quotes(rows,
  book=)`, `add_quotes(cards, dirs, book=, rows=)` → card `corners.pinnacle` / `corners.draftkings`
  = `{book, fetched_at, home/away: [{line, over, under, fair_over, margin, snapshot,
  downloaded_at, p_over, p_under, p_push, pick}]}`. `log` (CLI `log-corners`), `corner_results`
  (HC/AC for settlement), `estimate` (CLI `estimate-corners`). Corner files and rows never mix
  into the team-total test (tests). Log lines "Corners (Pinnacle, DraftKings): N calls, C credits,
  R rows (P Pinnacle, D DraftKings); month M of 20000 corner credits, credits left X[; paused (no
  prices in the last 6 calls): E2 look until …]" and "Corners
  shown: …".
- `espn_news.py`: free ESPN team news for all live leagues (`SLUGS`: eng.1–eng.4, esp.1,
  ger.1, ita.1, fra.1, uefa.champions). `add(cards)`: scoreboard one date per call (cached 6 h),
  events matched by both names (`team_name`: `ESPN_NAMES`, then `odds_feed._team`) and kickoff
  ±3 h, never adding cards; summaries within 36 h of kickoff (every 3 h; every run within 90
  min until both XIs are in), ≤ `MAX_SUMMARIES` 90 a run, `RUN_SECONDS` 120, `MAX_FAILURES` 3.
  Card field `team_news` = `{source: "ESPN", event_id, fetched_at, updated, injuries: {home,
  away}, lineup: {confirmed, fetched_at, first_confirmed_at?, home?/away?: {starters, subs}}}`
  (ESPN carries no injuries today). `log` (CLI `log-team-news`); `probe` (CLI `espn-probe`).
- `espn_results.py`: ESPN scoreboard results for domestic settlement, from 1 h 45 min after
  kickoff, only for days with a trade waiting. `final` = completed, not postponed/abandoned,
  90-minute score known. Settles only on one event with both names exact, home/away right,
  kickoff ±3 h; corner counts from the summary's `wonCorners`. `Budget`: 60 s, 3 failures, 80
  requests. Rows carry `result_source: "espn"`. Log "ESPN results: N of M matches final …".
- `inplay_log.py` (lead brief 2, 28 Oct): the half-time in-play snapshots (`inplay.yml`, CLI
  `log-inplay --log-dir --pending`). `KINDS` inplay55/inplay75, `WINDOWS` (45, 65) and (65, 90)
  minutes after kickoff; `kickoffs` (DraftKings logs, `DK_LOG`, plus the odds-only
  competitions' events files), `sport_of`, `due` (minus the call record's `done_keys`),
  `paused` (odds-only competitions only: `EMPTY_PAUSE` 6 answered calls with no rows over 2+
  kickoff days pause that league-kind for `EMPTY_PAUSE_DAYS` 7), `rows_from` (one row per
  started event and book with all three prices; feed names kept for the odds-only ones; ESPN
  via `lab.inplay_probe.espn_live` with `inplay_events.slug_of`/`match_espn`), `run` (free
  events call, reserve `RESERVE` 3,000, `MONTHLY_CAP` 3,000, one `/odds` call per due league,
  cost from `x-requests-last`; a parsing failure still records the call; summary adds
  `paused`), `append`, `summary_line`. Log lines "In-play snapshots: …" and `INPLAY_LOG_JSON`.
- `inplay_events.py` (lead, 28 Oct; Research's forward sample for the 75%+ idea): the
  odds-only in-play competitions. `COMPETITIONS` = `DOMESTIC_CUPS` (FAC, EFLC, CDR, DFBP, CI,
  CDF), `UEFA_CUPS` (UEL, UECL), `FD_EXTRA` (N1, P1, SC0, B1, T1, G1, D2, I2, SP2, F2) and
  `MORE_EXTRA` (heavy_more's 16 less Romania: The Odds API lists no `soccer_romania_liga_1`,
  `NOT_ON_THE_API`; less Russia, 2 Nov: only Pinnacle prices it in play, `DROPPED`), 32 in all,
  each {name, Odds API sport, ESPN slug} (`GROUPS`,
  `sport_of`, `slug_of`, `group_of`). No model, no trades, no cards, feed names. `fetch` (CLI
  `log-inplay-events --log-dir`, publish.yml's data-log step): the free sports list
  (`all=true`; a configured key it doesn't list is recorded "unknown", `res["unknown"]`, and
  warned about in the log line "WARNING sport keys The Odds API doesn't list: …"), then each
  in-season competition's free events list at most every `EVENTS_EVERY` 3 h; a list that bills
  stops the step. Appends `odds_log/<code>_events_<YYYY-MM>.jsonl` (by kickoff month: league,
  sport, event_id, home, away, kickoff, fetched_at; new (event, kickoff) pairs only, kickoffs
  more than 3 h back skipped) and `odds_log/inplay_events_calls_<YYYY-MM>.jsonl` (league,
  sport, fetched_at, status or "inactive", events, new, cost). `kickoffs`, `records`, `due`.
  Log line "In-play events lists: …".
- `close_runs.py`: the close, settlement and in-play planner behind `closes.yml` (`kickoffs`
  leaves out the `_events_` files; `inplay_kickoffs` gives them to `plan(..., inplay_ks=)`,
  which plans in-play runs and the hand-over from them but never a close or settle run;
  `plan`,
  `SETTLE_AFTER`, `SETTLE_MERGE`, `settle_pending`, `INPLAY`, `WORKFLOWS`, the publish heartbeat
  `heartbeat_due(last_created, now)`; the lineup-run check `lineup_decision(busy, at, planned)` (`LINEUP_RETRY` 30 s, `LINEUP_CLEAR` 10 min) (`HEARTBEAT` 75 min; none or unreadable = due), the caches
  heartbeat `caches_due(last_created, now)` (`CACHES_HEARTBEAT` 84 h, polled hourly); `newest_created(runs, skip_cancelled, also)` (the latest created_at in a runs list, whatever its order, and the times in `also`; `RUNS_READ` 10, both heartbeats); the close watchdog `watchdog_due(kind, dispatched_at, first_kickoff, runs, now)` and `watchdog_verdict` (a second read of the runs list, `WATCH_RETRY`), the heartbeat's own-dispatch check `heartbeat_check`; `to_json` names each
  dispatch's `workflow`).
- `cup_model.py`: the cross-league model for UCL. One goals-only Dixon-Coles fit (`XI` 0.0019,
  `RIDGE` 0.1, `WINDOW_DAYS` 730, matches before `as_of` only) over football-data's top and
  extra European leagues plus every UEFA cup result with a 90-minute score from ESPN
  (`european_events`, `team_map` via `cups.match_team`; unmatched clubs keep `UEFA:<id>`).
  `Named` (cards' ESPN names), `walk_forward` (Monday refits), `history()`, `load_closes`,
  `evaluate`, `blend_entry` (UCL's `match_blends.json` entry). Live: `Budget` (90 s, 3 failures),
  `upcoming` (14 days), `pair_odds`, `no_model_card` (`no_model`, `low_data`, `no_model_reason`),
  `cup_results` (90-minute scores for settlement).
- `cups.py`: UEFA calendars from ESPN (`season_calendar`, `parse_events` with `score90`,
  `neutral`, `extra_time`), cost estimates (CLI `estimate-cups`), `team_coverage`, `summary_corners`.
- `cup_odds.py`: the bought Champions League closes (CLI `backfill-cup-odds`, `log-cup-odds`):
  one historical h2h snapshot per kickoff slot, Pinnacle and DraftKings, through
  `player_goal_odds.CappedBudget`; never buys a slot already held; key redacted (`redact`).
- `cup_corners.py`: research only (cup corner model; failed, `docs/totals.md`).

**Trades and portfolio**
- `trades.py`: the trade rules; keep it free of network code.
  - Match bets: `best_pick`/`select_trades` (12% by default), $10, one per match. Every open
    step (match, Lean, its shadow, DNB, corners) checks `holds(ledger, id)`, which compares
    `match_key(id)`: both team names through `odds_feed.TEAM_NAMES` and case folded (lead,
    9 Nov). ESPN renamed a Champions League club only in case between builds ("VIKING FK",
    then "Viking FK", 18 Oct), and DraftKings' "Racing Santander" became "Santander" on 5
    Nov; each had opened a second trade. `duplicate_twins(ledger)` lists every later twin
    (the first opened trade that isn't void stands) and `paper.duplicate_sweep` voids it
    once (`status` void, `profit` 0, `void_reason` `DUPLICATE_REASON`, `duplicate_of` the
    id kept) before each paper run's match, Lean shadow and DNB updates; the 9 Nov run voided
    the DNB twin "SP1|2627|Santander|Real Madrid|dnb" (run 42602397494). Log line
    "Duplicate sweep: N voided (ids)", only when N > 0. `publish.duplicate_fixtures` also
    compares names without case. Domestic cards take football-data's names and can't split.
    Closes and results match names without case too (lead, 5 Nov; `odds_log.name_key`,
    `same_teams`): `odds_log.last_before` (DraftKings and every-book closes), the entry
    quote, the corner closes (`paper._quote_at`), `paper._result`, `_espn_result`,
    `_corner_result`, `espn_results.match_events` and the moved-match check in `paper`
    and `paper_dnb`, so a case-only rename after a trade opens neither loses its close
    nor voids it.
  - `PAPER_RULE = "fixed_raw"` (`PAPER_RULES` also has `"learned"`; reverting is one line).
    `paper_threshold(dk, league)` under `fixed_raw` = `{threshold: 0.12, source: "owner_fixed",
    note: OWNER_FIXED_NOTE, rule: "fixed_raw", p_source: "model"}` in every league; the trade uses
    the card's raw `p`, edge = `p` × DraftKings' decimal − 1. Under `learned` the threshold is
    `edge_threshold.min_edge` from `<code>_dk.json` or `lab/min_edge.json` (null = no new trades)
    with `p_source: "blend"`. `paper_rule_line()` prints the rule.
  - Blend Lean: every match trade has `strategy` `"lean"` or `"edge12"` (`strategy_of`: missing =
    `edge12`); `STRATEGY_ORDER = ["lean", "edge12"]`, `STRATEGY_LABELS`. `side_z`, `lean_pick(p_bet,
    odds, sigma, min_z=LEAN_Z, z_market=None)` → `{market, odds, p_bet, model_p, edge, z, tier
    ("strong" at `STRONG_Z` 2), sigma, z_market?, driver?}`; `market_side_z(coef, odds, sigma)`
    (c = 0); `lean_driver` ("market" at z_market ≥ 1, else "model"); `DRIVER_NOTE`;
    `lean_rule(match_blends, league)` = `{key, rule: "lean_1sigma", min_z, strong_z, p_source:
    "blend", stake, sigma, matches, coef, source, note, fit_made_at, odds_range,
    odds_range_from, odds_range_note, rule_version}` (no fit = σ None, no picks). Odds range (owner, 24 Oct):
    `LEAN_ODDS_RANGE` (1.50, 3.00), `in_lean_range(odds)` (lo < odds ≤ hi), `LEAN_RANGE_FROM`
    (the commit adding it, 2026-10-24T07:32Z), `LEAN_RULE_VERSION` 2, `LEAN_RANGE_NOTE`,
    `SHADOW_SUFFIX` "|shadow". `lean_pick` itself is unchanged (the backtest replays it).
  - Corners: `corners_rule(book="pinnacle")` = `{threshold: 0.12 (CORNERS_EDGE), source:
    "owner_fixed", note, rule: "fixed_raw", p_source: "model_f", book, stake: 10}`;
    `CORNER_STRATEGY_ORDER = ["pinnacle", "draftkings"]`, `CORNER_STRATEGY_LABELS`,
    `corner_strategy_of(t)` (`strategy`, else `bookmaker`, else Pinnacle). Shadow variants:
    `SHADOW_DEFINED_AT`, `chance_no_push(t)` (model_p / (1 − p_push) on corners), `FILTER_FIELDS`
    / `filter_value` / `passes_filter(t, {field, min?, max?, note})` (min ≤ value < max; missing =
    out), `CORNER_VARIANTS` (`{parent: [{key, label, filter, defined_at}]}`: `<book>_below60`,
    max 0.60, `BELOW60_NOTE`), `variant_rule`. `new_corner_trade(...,
    book=)` (DraftKings ids end `|dk`, `CORNER_ID_SUFFIX`); `settle_corner` (over wins at count >
    line; exact whole line = push, `status: "void"`, `push: true`).
  - Players: `player_picks` (best line per player and market, ≤ 4 a match); `PLAYER_PAPER_TRADES
    = False` (published as `players_status.paper_trades`).
  - Portfolios: `PORTFOLIOS` registry (`id`, `name`, `status` live/testing/retired/closed,
    `note`, `backtest` stem): `moneyline` (live, `dk`), `goalscorer` (testing), `corners`
    (testing), `player_shots` (retired), `comebacks` ("In-play research" since 28 Oct,
    "Comeback bets" before; closed: research studies, never traded; no ledger, its section
    stays empty). `portfolio_of(trade)`.
  - `summarize` (adds `close_early`: closes taken over 60 min before kickoff), settlement, `clv`.
- `paper.py`: the live ledgers and `data.json` → `portfolio`.
  - Leagues in play (`leagues_in_play`): E0, every league with fixtures this build, and every
    registry league with a ledger on data-log (`ledger_leagues`), so a league between matchdays
    still closes and settles.
  - `update_ledger(..., rule=, lean=, espn=)`: gates = before kickoff, DraftKings odds ≤
    `FRESH_HOURS` 3 old, not `low_data`, priced. Model 12% opens on raw `p`; Lean opens on
    `p_bet` (id `<code>|<season>|<home>|<away>|lean`; records `z`, `tier`, `sigma`, `p_bet`,
    `p_model`, `z_market`, `driver`, `rule: "lean_1sigma"`, `p_source: "blend"`,
    `model_ref.probs: "blend"`; `LEAN_ENTRY_FIELDS`), plus `odds_range` and `rule_version: 2`
    since 24 Oct. A Lean pick outside `LEAN_ODDS_RANGE` opens no trade (no other side is
    tried); with `shadow=` (the league's shadow ledger) it becomes a shadow entry (`shadow:
    true`, `excluded_by: "odds_range"`, id + `|shadow`) when the match has no Lean trade or
    shadow yet. Shadows live in `paper_trades/<code>_lean_shadow_<season>.jsonl`
    (`load_lean_shadow`; `load_ledger` skips them, `append_events` routes them by id) and
    close and settle by `update_ledger` run on the shadow ledger (no threshold, no lean);
    `awaiting_results` includes them. Every new trade records `threshold`,
    `rule`, `p_source` and `strategy` (`ENTRY_FIELDS`; the 4 E0 trades of 5 Oct predate them).
    Lean trades opened before drivers existed got `z_market`, `driver` and `driver_from:
    "odds_log"` once as an update (`_lean_driver_update`). Entry fields never change; closes
    (from the odds log's last quote before kickoff: `close_odds`, `close_prices`,
    `close_fetched_at`, `close_minutes_before`, `clv_dk`, `beat_close_dk`) and settlement are
    update events (`UPDATE_FIELDS`).
  - Settlement: football-data's result when it has one, else ESPN's; every settle records
    `result_source`. When football-data later arrives for an ESPN-settled trade, one update adds
    `result_check` ("ok"/"mismatch"), `check_score` and (match trades) `clv_pinnacle`; a mismatch
    prints "Result check"/"Corner check". `awaiting_results(...)` lists trades waiting;
    `cli.espn_settlement` fetches them before `paper.run`.
  - Corners: `update_corner_ledger(..., espn=)` per corner league: each book's newest quote ≤ 3 h
    old and before kickoff, `corners_live.pick` on the card's cdf; one trade per match, team, line
    and book ever (id `<code>|<season>|<home>|<away>|corners|<home/away>|<line>`, `|dk` for
    DraftKings). `new_corner_trade` = `new_trade`'s shape with `market: "team_corners"`,
    `bet_type: "corners"`, `portfolio: "corners"`, `strategy`, `team`, `team_side`, `line`, `side`
    (over/under), `odds`, `model_p` (P(win)), `p_push`, `edge`, `threshold`, `rule`, `p_source`,
    `look` (the quote's snapshot), `bookmaker`, `model_mean` (`CORNER_ENTRY_FIELDS`). Close = the
    newest quote at its line before kickoff (`close_odds`, `close_prices {over, under}`,
    `close_fetched_at`, `close_minutes_before`, `close_snapshot`; CLV = entry odds × Shin-fair
    close − 1; since 23 Nov the close must be a quote from the close snapshot or logged after
    the entry (`_is_close`), else the close fields stay empty and `close_missing` = `NO_CLOSE_AT_LINE`
    "no quote at line": a look entry whose line moved used to keep its own price as the close).
    A moved match or no result in 14 days: void. Closing and settling are `corner_close_update`
    and `corner_settle_update` (24 Nov; shared with the corner Blend Lean). Ledger
    `paper_trades/<code>_corners_<season>.jsonl` (`load_corner_ledger`, `append_corner_events`).
    Pinnacle trades close on Pinnacle's quotes (`clv_pinnacle`,
    `beat_close_pinnacle`); DraftKings trades on DraftKings' (`_dk_close`: `clv_dk`, null on a
    one-sided close) plus Pinnacle's at the same line (`_pinnacle_ref`: `pinnacle_close_prices`,
    `clv_pinnacle`). `CORNER_UPDATE_FIELDS` (with `void_reason`, `duplicate_of`). `_run_corners` runs
    `duplicate_sweep` on each corner ledger before `update_corner_ledger` (9 Nov: a later twin under a
    club's old name is voided; the first opened stands). A corner failure costs only the corners section.
  - `run(...)` → `portfolio`: `rules[code]` (the 12% dict plus `sigma` and `lean`), `rule` (E0's),
    `strategy_order`, `portfolios` (`portfolios_section`: per portfolio `id, name, status, note,
    live, backtest`). Moneyline `live.strategies` (`match_strategies`) = `[{key, label, rule,
    summary, breakdowns, by_league, by_driver (Lean), trade_ids}]`, Lean first, beside the combined
    `trades`/`summary`; Lean has `driver_note`. Lean's section is "Blend Lean (new rule)"
    (`LEAN_NEW_LABEL`) over `new_rule_trades` (real Lean trades inside the range: the new rule
    backcast from Lean's start) with `backcast` (`lean_backcast`: `{applied, until, trades,
    settled, from, to, lean_started, note, new_rule, old_rule, cut, descriptive}`, the last
    three pre-rule summaries); the combined `trades`/`summary` keep every Lean
    trade. Right after Lean: `lean_shadow_section` (key
    `lean_all_odds`, "Blend Lean, all odds (old rule)") over `old_rule_trades` (every shadow
    plus every real Lean trade on a match without one), with `variant_of: "lean"`, `adds:
    "shadow"`, `filter: None`, `defined_at` = `LEAN_RANGE_FROM`, `note`, `shadow_trades`
    (count) and `since_defined` = `{defined_at, parent (real Lean, rule_version 2), variant (old
    rule: shadows + rule_version 2 trades), old_code, clv_diff: {clv_dk, clv_pinnacle}}` (each
    `clv_difference` with kept = in range, plus `kept_is`) and `before_defined` (the same
    shape for trades opened before the rule, `descriptive: true`). Moneyline's live section also has
    `shadow_trades` (the entries, newest first), never in its `trades` or summary. Corners `live.strategies` (`corner_strategies`),
    Pinnacle first, each followed by its shadow variants (`with_variants(sections, trades,
    variants, of)`, generic for any strategy list; `variant_section`): a variant is the parent's
    trades passing `filter`, no ledger rows of its own, with the usual section fields plus
    `variant_of`, `filter`, `defined_at`, `rule` (the parent's plus `variant_of`, `filter`,
    `defined_at`) and `since_defined` (`variant_since`: `{defined_at, parent: {trades, summary},
    variant: {trades, summary}, clv_diff: {clv_pinnacle, clv_dk}}` on trades opened at or after
    `defined_at`; `clv_difference` = mean of the kept minus mean of all, on the summaries' CLV
    trades (won or lost with a value; pushes and voids counted as `left_out`, won or lost
    trades without a value as `no_value`), 95% range
    resampling matches, 2,000 draws, seed 0, `{field, trades, left_out, kept, matches, mean_all,
    mean_kept, diff, ci95, draws}`). A failing variant is `{key, label, variant_of,
    filter, defined_at, error}`. `by_league` per section when trades span 2+ leagues. Corners' backtest =
    `corners_research()` (`kind: "research"`, from `lab/markets_research.json`).
    `strategy_backtests.lean` / `.edge12` = the backtest files via `app_section`; `.lean_dk` / `.edge12_dk` = the same rules at DraftKings' prices (`lean_backtest_dk.json`, `edge12_backtest_dk.json`; `DK_MISSING_NOTE` until run). Every
    `strategy_section` (both Moneyline and both corner strategies) has `calibration` =
    `trade_calibration`: settled won/lost trades' `model_p` (a corner's given no push, ÷ (1 −
    `p_push`)) vs 1/odds vs won, `pushes`, `voids`, `by_league`, `note`; live bins (owner, 24 Oct)
    merge only under `LIVE_MIN_BIN` 3 trades and carry `few: true` under `LIVE_FEW` 10 (the
    backtests keep 20). Every `strategy_section`, variants included, also has `by_odds_band`
    (`live_odds_bands`: `bands.ODDS_BANDS`, every band kept, `{lo, hi, bets, share, settled, wins,
    win_rate, breakeven, roi, roi_ci95, clv_trades, clv, clv_ci95}`; `bets` = every trade, win
    rate and ROI per $1 on settled won/lost, CLV on trades whose close is final (`_close_final`:
    settled, or open with its kickoff at or before the build's `now`; voids out), ranges
    resampling matches), `odds_bands` = `{clv_field, note}` (`live_clv_field`: `clv_pinnacle` on
    both corner tracks, `clv_dk` on Moneyline) and `by_league[code].by_odds_band` when the
    trades span 2+ leagues. `now` threads from `run` through `portfolios_section`,
    `corner_strategies`, `with_variants` and `variant_section`. Every `strategy_section`
    (variants included) also has `sizing` (`sizing.live_sizing` on the section's own trades and
    rule; `{error}` on failure). Model 12% trades record `p_blend` (the card's blend `p_bet` for
    their side) and `p_blend_from: "open"` since 24 Oct; older ones get it once as an update
    (`_blend_update`: the logged entry quote's `p_bet` = "odds_log", else the league's current
    coefficients on its `fair` and `p` = "recomputed" when that fit was made before the trade
    opened (`lean_rule`'s `fit_made_at`), else "approx_current_fit" (look-ahead, flagged and
    counted in `sizing.blend_from`); a totals trade "not_h2h"; no quote = no chance, stake 0). Corners' live
    section has `quote_calibration` (`corners_live.quote_calibration`: per book the newest pre-kickoff quote
    of every logged team line, `p_model_over` and `fair_over` vs over won, from HC/AC or ESPN
    counts; half lines only, whole lines and pushes counted; `quotes`, `settled`, `unsettled`,
    `whole_lines`, `pushes`, `matches`, `model`, `price`; `{error}` on failure). `models` =
    `equations.section(data)`. The legacy `portfolio.live`/`backtest` keys were dropped (28 Oct);
    `player_model` stays (Player shots → Backtest reads it). The CLI's "Paper trades" line reads
    Moneyline's `live`.
  - Paper CLI lines: "Paper rule: …", "Match strategy <label>: N trades, M open, S settled",
    "Corner paper trades: …", "Corner strategy <label>: …".

**Player bets** (shots and the live player lines: Premier League; goalscorer research: five leagues, E0, SP1, D1, I1, F1; details and results in `docs/player_props.md`)
- `player_data.py` (Understat shots, name matching, season stats, FPL active players), `factors.py`
  (features from earlier matches), `models/player_counts.py` (NB2 shots/on target, start/sub
  mixture, `prob_over`).
- `player_backtest.py`: stage-1 walk-forward and `priced_trades` (`STRATEGIES`, `MAIN_STRATEGY =
  "blend_lineup"`); compact 12% rows in `E0_players.json` → `priced.strategies.<name>.trades`
  (`priced.trade_fields`); `score_by_season`. CLI `backtest-players --seasons 2023-now`.
- `player_calibration.py`: logit blend of implied and model, refitted every 28 days;
  coefficients in `E0_players.json` → `priced.calibration.{look,close}.coef`.
- `player_odds.py` (FanDuel live and historical, 3,000 reserve), `player_live.py` (live lines:
  candidates from the last 5 matches, transfers via FPL; `players_status` with
  `teams_without_history`, `moved_in/out`, `unmatched_odds`, `unmatched_names`, `blend_note`; `p`
  = blend, `p_model` = raw; no coefficients = no picks).
- `models/player_goals.py`, `player_goals.py`: anytime goalscorer (`GOAL_FACTORS`, walk-forward on
  `lab.harness`, benchmarks season goals and xG), saved as `E0_goals.json`. `lock_forward` drops
  appearances from `FORWARD_START` (2026-10-10) unless opened with a reason or recorded as opened
  in `FORWARD_OPENED` (start, `opened_at`, reason, run ids; written 1 Nov 2026, so the window
  stays open; another window with no record stays locked); the file carries `forward_window`
  (with `opened` when recorded, and the opening line in `log`) and `holdout_log`.
- `player_goal_lab.py`: goalscorer research (candidates A–H, multi-league `goal-league`/`goal-pool`,
  B-cal recalibration, `forward_report` with the pooled gate at ≥150 matches). B is the primary.
- `player_goal_probe.py` (lead-approved 1 Nov, cap 250; CLI `goalscorer-probe --cap`, `odds-check.yml`
  `task=goalscorer-probe`): step 0 of the priced goalscorer test. Per league (E0, SP1, D1, I1,
  F1) one live match at all five regions (stops at the first priced), then one Saturday match in
  2025/26 and 2026/27 (`PROBE_DAY`) at kickoff − 50 and − 2 min (`SNAPSHOTS`) with one ten-book
  list (`books_for`: found live, then `EPL_BOOKS`); `book_summary` per snapshot and Understat
  name matches (`rosters_from` the league-season player lists, `name_match`). Bodies in
  `data/raw/player_odds_history/goalscorer_probe/` (paid `player-odds-history-` cache, never
  bought twice); no result read. Log lines per league and `GOALSCORER_PROBE_JSON`.
- `player_goal_backfill.py` (lead sign-off 1 Nov, §16 steps 3 and 1; CLI `goalscorer-backfill
  --design dev|forward|gaps --cap --minutes [--live-calls DIR]`, `odds-check.yml`
  `task=goalscorer-backfill` with `design`): historical anytime-goalscorer prices for the priced
  test. `dev` = 2025/26, `forward` = 2026/27 from 10 Oct (kicked off ≥ 3 h ago), `gaps` (lead, 7
  Nov; §16 note of that date) = from `LIVE_FROM` 1 Nov, only the (event, kind) snapshots with no
  2xx call in data-log's live record (`live_index`, `gap_kinds`); a day's events list only when
  the live record holds fewer events than football-data has matches (`lists_from_live`); summary
  lists each `gap`; the CLI refuses an empty live record. Per league and UTC match day (football-data kickoffs) one
  events list 3 h before the first kickoff (1 credit), then each event at kickoff − 50 and − 2 min
  (`SNAPSHOTS`) with §16's ten books (`BOOKS`; `JUDGED_BOOKS` = the nine bookmakers), 10 credits a
  snapshot. A dry run prints the cost after the cache (`net_estimate`: bodies not already held
  nor answered before) beside the gross `estimate` (lead, 11 Nov: the net cost is what counts
  against a cap). `CappedBudget` with the 3,000 reserve, a call over `MAX_CALL_COST` 10 or a
  network/401/429/5xx error stops, a 404/422 for one event is recorded and skipped (`KEEP_GOING`);
  `calls.jsonl` and every body in `data/raw/player_odds_history/goalscorer_test/` (paid cache,
  never bought twice); cap 0 = dry run; resumable within `--minutes`. Log line
  `GOALSCORER_BACKFILL_JSON`; no result read.
- `player_goal_priced.py` (§16): prices joined to B's chances, shared by the development and the
  judged read; no API calls. `price_rows` (cached bodies → event, kind, book, player, Yes; "No
  Scorer" dropped), `best` (best Yes over `JUDGED_BOOKS`, the exchange never judged), `link`
  (event → match: both names via `odds_feed._team`, kickoff ±3 h), `join` (starters from
  `player_goal_lab.scored_rows`, which now also carries `player_id`, `player`, `team`, `home`;
  names by `match_in_fixture` within the two clubs; `entry_odds`, `entry_book`, `close_best`,
  `close_same`, `entry_source`, `close_source`), `live_price_rows` (the live log's rows, `source`
  "live"; history rows carry "history") and `combine` (per event and kind, live where held, else
  history), `t_volume` (bets per match at `T_CANDIDATES`; T = the largest with ≥ 0.3, else
  5%), `blend_c` (c with a 2,000-draw match bootstrap), `describe` (development only: gap, c,
  baseline and rule CLV best-to-best, same-book CLV, hit rate, ROI, and with `edges` the
  matched excess). The judged measure (amended 1 Nov): `T_JUDGED` 0.20, `PRICE_BAND_EDGES`
  (five entry-price bands, lo < odds ≤ hi, the development rule bets' odds quintiles),
  `band_edges`, `band_of`, `matched_excess` (rule CLV minus the no-rule baseline reweighted to
  the rule's band mix, one shared match bootstrap, 2,000 draws, seed 0; also the unweighted
  baseline and excess and `by_band`) and `verdict` (pass / inconclusive / fail, ≥ 300 bets).
  Reproducible (lead, 1 Nov): `edge_of`/`bets_at` round B's chance to `P_DECIMALS` 6 before the
  threshold, and the goalscorer pipeline fits with `models.player_goals.FIT_OPTIONS` (L-BFGS-B
  ftol 0, gtol 1e-8): `GoalscorerModel` passes it to `NBRegression(options=)`, and
  `cli._goal_league_feats` to `DixonColes(options=)` (both default None = scipy's defaults, so
  the live app is unchanged); `tests/test_goal_reproducible.py` checks two runs give identical bets.
  CLI `goalscorer-dev --league` (2025/26 rows from 2025-07-01, `--out judged_<league>.csv.gz`)
  and `goalscorer-dev-pool --dir` (prints the band edges; `GOALSCORER_DEV_JSON`), run by
  `goalscorer-test.yml`.
- `player_goal_live.py` (§16 step 2, lead-approved 1 Nov): the live anytime-goalscorer log.
  `publish.run` calls `run` after ESPN's team news when `GOALSCORER_DIR` is set (default branch
  only; `GOALSCORER_STATE` holds data-log's call record). `due_snapshot`: entry at 20–75 min
  before kickoff once ESPN shows both lineups (`lineups_confirmed`), or at 20–30 min regardless;
  close at 0–20 min. One live event-odds call per (event, snapshot), §16's ten books, 1 credit
  (event ids via `team_totals.event_index`/`match_event`); never twice once answered 2xx
  (`done_keys`; a non-2xx is retried by the next run in the window, at most `MAX_ATTEMPTS` 3, every
  attempt recorded with its cost; lead, 7 Nov; `load_calls` keeps each attempt), reserve
  3,000, `MONTHLY_CAP` 3,000, stops after `LIVE_UNTIL` (2027-02-01). Rows per event, snapshot,
  book and player (Yes/No, `minutes_before`, `lineup_confirmed`, `first_confirmed_at`); `log`
  (CLI `log-goalscorer`) appends data-log `odds_log/<code>_goalscorer_<YYYY-MM>.jsonl` and
  `goalscorer_calls_<YYYY-MM>.jsonl`; `load_rows`. Log line "Goalscorer prices: …".
- `player_goal_paper.py` (owner-approved 9 Nov; §16's rule as a live paper track,
  descriptive): `KEY` "goalscorer" (best of `JUDGED_BOOKS`) and `DK_KEY` "goalscorer_dk"
  (DraftKings only, `variant_of`), T = `T_JUDGED`, $10, ids `<code>|<season>|<home>|<away>|goal|
  <player_id>` (+ "|dk"), `bet_type` "goalscorer", `portfolio` "goalscorer", `p_source`
  "model_b" (sizing on `model_p`).
  - `snapshots(rows, league, kind)`: the live log's first answered entry/close per event;
    `best_prices`; `lineup_at(news, …, at=)`: ESPN's confirmed XI from data-log `team_news/`
    fetched by the entry.
  - B as the judged read: `b_block` (28-day blocks from `FORWARD_START`), `mm_window` (the
    match model's weekly grid from 2022-07-01), `match_model` (= `backtest.walk_forward`'s
    team xG and game state for one fixture; a test checks equality), `history_info`
    (walk_forward from the window 760 days before the block), `starter_chances` (placeholder
    rows after each starter's history, `goal_features(build_features(…))`, `GoalscorerModel`
    on the block's 730 days, `MIN_PREV_APPS`; a test checks later matches change nothing).
    `BSource` loads Understat appearances from 2021/22 one season at a time (`max_new=0`;
    `seasons_missing`), football-data and xG once per run, only when a match needs deciding;
    no current-season files = the match waits (`no_data`). `BSource.chances` fits B once per
    block and keeps it in `CACHE_DIR` (`data/raw/goalscorer_paper/<code>_<block>.pkl`, inside
    publish's raw-data), keyed by block, first kickoff (`block_first`, from the live log's
    kickoffs), and the appearances and football-data matches before the block, so new match
    files refit it; only a refit runs the walk-forward. `TIME_BUDGET` 120 s: matches left
    over wait for the next run (`over_budget`). `features_stale` = the features end before
    the league's last match (`last_kickoff`: football-data dates and the live log).
  - B-espn (§16 amendment, 27 Nov): `ESPN_LEAGUES` (E0, SP1, D1, F1; I1 stays on `BSource`),
    `source_for`, `EspnSource` (`espn_players.load_cache` after a top-up of at most
    `ESPN_TOPUP_SECONDS` 45 within the deadline; the match model at `match_xg_weight`;
    `fit_block_espn` / `predict_espn` per block, pickled as `<league>_espn_<block>.pkl`),
    `target_features(..., extra=goal_rate_features)`, `MODEL_B`, `model_of`, `result_check`
    (`espn_check` against the cached ESPN summary for B-espn, `understat_check` for B), and
    sections' `models` (trades per model).
  - `decide`: names → Understat ids through each club's earlier appearances
    (`match_in_fixture`), the rule, one record per match in data-log
    `paper_trades/goalscorer_checked.jsonl` (bets or not; never decided twice).
    `update_league`/`run` decide, close (`close_fields`: `close_best`, `close_book`,
    `close_same`, `clv_best`, `clv_same`) and settle (`espn_match` on espn_results'
    scoreboard, `goal_events`, `settle_fields`; goals must add up to the score; 14 days
    without a result = void); `understat_check` adds `result_check` ("ok"/"mismatch") and
    `understat_goals` once Understat's file for the match is held. Entries before `defined_at` (`goalscorer_defined.json`) or
    decided after kickoff are backcast (`backcast_from` "goalscorer_log").
  - `sections`: `paper.strategy_section` per line plus `defined_at`, `note`, `features_note`,
    `descriptive`, `clv`, `stale_features` {stale, of, note}, `backcast` (from 1 Nov) and the
    DraftKings line's `compare`.
    `paper.run` calls `run` after the line shop (a failure costs only this track) and
    `portfolios_section(goalscorer=)` gives Anytime goalscorer's live section its
    `strategies`. Ledger `paper_trades/<code>_goalscorer_<season>.jsonl` (out of
    `paper.load_ledger`). Log line "Goalscorer paper track: …". CLI `goalscorer-paper
    --log-dir` (`odds-check.yml` `task=goalscorer-paper`: a dry run on a copy of data-log).
- `player_market_probe.py` (lead, 26 Nov; scoping, cap 60; CLI `market-probe --cap`, `odds-check.yml`
  `task=market-probe`): who prices shots, shots on target, assists, cards and any goal-or-assist
  key. Per league (E0, SP1, D1, I1, F1) an event's `/markets` list (1 credit; `market_keys`,
  `wanted_markets` in `WANTED` order plus keys holding `EXTRA_WORDS`, `books_listing`), that
  match's odds at up to ten listing books (one region), then E0's first match on `HISTORY_DAY`
  (2025-11-01) at kickoff − 50 min for as many found markets as the cap leaves (10 each), then
  uk/eu/au in E0 only when no US book priced a market on both sides. The follow-up (lead, 26 Nov, cap 30;
  `--shots-alternates`, `task=market-probe` `design=shots-alt`): `run(..., markets=ALT_MARKETS,
  books=ALT_BOOKS)` asks the first upcoming match for `player_shots_alternate` and
  `player_shots_on_target_alternate` at six books with no market list, plus E0's history;
  `line_report` (per line and book, and "best" over every book with FanDuel: Over price, share at
  2.0 or shorter, Over-sum per event, markup against `shot_rates`, players per match over the line
  from E0's Understat 2023/24–2025/26; whole lines read as "at least k") and `vs_fanduel` (each
  book's implied chance over FanDuel's on the same player and line, FanDuel at 2.0 or shorter). `rows`/`summary`: per
  market and book players, lines, two-sided lines and their margin, mean Over/Yes odds and, one
  side only, the Yes chances' sum per event. Bodies in
  `data/raw/player_odds_history/market_probe/` (paid cache); log line `MARKET_PROBE_JSON`.
- `espn_players.py` (lead, 26 Nov; scoping, free, no key; CLI `espn-players`, `odds-check.yml`
  `task=espn-players`): ESPN's match summaries as an Understat fallback. `fields`: `PER_SEASON` 6
  matches per league (E0, SP1, D1, I1, F1) and season 2021/22–2026/27 (`sample`, football-data's
  kickoffs), found on ESPN's scoreboard (`find_event`), summary read once (`read_summary`: players,
  starter and substitution flags, substitution events, stat names, `WANT` coverage, whether
  player goals add up to the score). Run 45778000789: 167 of 180 found; every season and league
  has starter/sub flags, goals, assists, shots, shots on target and cards per player
  (`totalGoals`, `goalAssists`, `totalShots`, `shotsOnTarget`, `yellowCards`, `redCards`,
  `subIns`), substitution minutes in the key events; no xG, xA or minutes field.
  The full pull (owner, 26 Nov; CLI `espn-b --league`, `task=espn-b`): `pull` (every
  football-data match from the scoreboard and summary; Understat's match id when its league file
  has the match, else "fd:…"), `appearances` (Understat apps' columns, minutes from the
  substitution events, `DEFAULT_START_OFF` 70 / `DEFAULT_SUB_ON` 20 when unknown), `map_to_understat`
  (names within the two clubs). E0 (run 45779183561): 1,857 of 1,900 matches, B-espn level with B
  on 15,209 development starter rows (+0.0001, −0.0012 to +0.0013). **B-espn, frozen** by §16's
  amendment of 26 Nov (draft, `docs/player_props.md`): `b_espn_predict` (B's mixture on goals,
  `B_ESPN_FACTORS`, `goal_rate_features` in place of xG, FIT_OPTIONS; rows tagged `model_source`
  "B-espn", `feature_source` "espn"; `tests/test_espn_b_reproducible.py`). The amendment's
  four-league check: `check_rows` (the rescued 2025/26 `judged_<L>.csv.gz` rows joined by Understat
  match id and name), `check_verdict` (B-espn minus B log loss, match bootstrap; pass = range
  includes 0 or below; under half joined = not checked); CLI `espn-b-check --league --judged`,
  `task=espn-b-check` (downloads `goalscorer-1nov-rescued.zip` from the release and checks both
  sha256s against `archive/extra_assets.json`; nothing from 2026/27 pulled or scored).
  `player_goal_lab.scored_rows` rows carry `model_source` "B" and `feature_source` "understat".
- `espn_players` appearance cache (27 Nov; the paper track's B-espn): `fill_cache(league,
  seasons, raw_dir, get, seconds, now)` (each settled football-data match once into
  `data/raw/espn_players/<league>/<season>/<date>_<home>_<away>.json`, match ids
  "fd:home|away|date"; a match ESPN doesn't list is retried `RETRY_TRIES` 3 times within 14
  days; its marker keeps that day's `board_names`; `refetch=` clubs fetch their old markers
  again, "*" every one; a held file at the wrong kickoff is corrected in place, `_rekick`),
  `fd_matches` (kickoffs joined to each match's own file row, `with_kickoffs`, 27 Nov: the
  positional pairing swapped same-day times, F1's misses), `diagnose` (CLI `espn-diagnose`,
  `task=espn-diagnose`: each marker's scoreboard events within ±3 days and the summary's player
  rows; free, reads only), `load_cache`, `cached_match`, `not_found_clubs`, `unmapped_board_names`; CLI
  `espn-seed --league --minutes --refetch --seed-dir`, `odds-check.yml` `task=espn-seed`
  (`finalists` = the clubs to refetch). Since 27 Nov each league's seed shard is
  `espn-seed-<league>-` on `data/espn_seed/<league>` (that league's folder only), saved from the
  default branch when a file changed (a digest, so an in-place refetch counts); `merge_dirs`
  (`_rank`: found beats not found, then the later fetch, then more tries; CLI `espn-merge`)
  folds it in and out file by file. Publish restores the four seed shards and merges them into
  raw-data's copy (the old `espn-players-<league>-` shards each held every league's folder, so the
  last one restored overwrote newer copies: the 27 Nov D1/F1 refetch was lost that way; their
  restores and keep-alive rows were removed on 28 Nov after 24 h of merges copying nothing new,
  so GitHub evicts them). Keep-alive rows in caches.yml,
  `cache_archive.FREE`.
- `player_assist_lab.py` (lead, 26 Nov; free development look, CLI `assist-lab --league`,
  `odds-check.yml` `task=assist-lab`): B's NB2 mixture (`CountCandidate`) on assists
  (`ASSIST_FACTORS`: shrunk xA and key passes per 90, assists per xA) and on goals + assists
  (`GA_FACTORS`, "score or assist"), walk-forward (28 days, 730-day lookback, 3+ earlier
  appearances), starters, against season-to-date baselines; `report` (development 2023/24–2024/25,
  2025/26 apart as seen, 2026/27 never), `base_rates` (assisters, scorers-or-assisters and booked
  players per match). `player_data.parse_match` now also keeps Understat's roster `assists`,
  `xa`, `key_passes`, `yellow`, `red`. Log line `ASSIST_LAB_JSON`.
- `player_shots_espn.py` (§17, pre-registered 26 Nov): the frozen shots model on ESPN features,
  `shots_espn_model()` = `PlayerShotModel(SHOTS_ESPN_FACTORS, l2 2.0, thin, FIT_OPTIONS)` (every shots
  factor but `pen_share`; `PlayerShotModel` now takes `options`, None = unchanged). §17: E0 2025/26
  shots alternates at seven books, gate (a) best-book markup at 2.0 or shorter (stop when its range's
  lower end > +8%), gate (b) §16's shape; cap 16,000; nothing bought until it merges.
- `player_shots_priced.py` (§17 gate (a), 26 Nov; CLI `shots-gate-a`, `odds-check.yml`
  `task=shots-gate-a`, no key): the best of seven books' markup on E0 2025/26 starters' shot
  lines at entry, from `player_goal_backfill` design `shots17` (both shots alternate markets,
  20 credits a snapshot, cache `player_odds_history/shots_test/`, events lists reused from
  `goalscorer_test/`) and ESPN's appearances; log line `SHOTS_GATE_A_JSON`.
- `player_goal_odds.py` (goalscorer probe and pilot; `CappedBudget`), `player_lab.py` (shot lines on
  the lab harness, development only), `player_segments.py` (segment search).

**Research lab and edge research** (`lab/`, `edge/`; rules and results in `docs/lab.md`,
`docs/edge.md`, `docs/totals.md`)
- `lab/harness.py`: `walk_forward` (refit every 28 days on earlier rows), `nested`, `Holdout`
  (raises `HoldoutLocked` until `unlock(reason)`, which logs the time). `lab/metrics.py`: log loss,
  Brier, calibration, blend weight `c` with bootstrap ranges, the 12% rule's CLV and ROI, `passes`
  (blend-weight range > 0 and CLV range > 0). `lab/features.py`, `lab/models.py`, `lab/run.py`
  (1X2 bake-off, any league; `--holdout-season`, `--coverage-only`, `--edge-only`).
- `lab/thresholds.py`: the learned minimum edge (`edge_threshold(bets)` → `{min_edge, confidence,
  method, n_bets, seasons, note, by_bucket, development_scan, check}`; null with a `note` when no
  band passes). Written into `E0_dk.json` (`edge_threshold`, `strategies.<raw|blend>.edge_threshold`,
  `edge_threshold_pinnacle`) and `E0_players.json`; per-league levels in `lab/min_edge.json`
  (`league_levels()`). Every level is null today.
- `lab/edge12_filters.py` (CLI `backtest-edge12-filters`) and `lab/band_edges.py` (CLI
  `backtest-band-edges`): the Model 12% rule research; neither passed.
- `lab/comebacks.py` (owner, 24 Oct; `docs/lab.md` "Favourites coming back from behind"; 0 credits):
  phase 1 of the in-play comeback idea. Favourites from Pinnacle's closing 1X2 (bands 45–55,
  55–65, 65–75, 75%+); event A = the underdog scores first (Understat goal minutes, E0, SP1, D1,
  I1, F1; minute bands 0–30, 30–60, 60+), event B = behind at half-time (football-data, eight
  leagues); benchmark = Poisson means from Pinnacle's closing 1X2 and O/U 2.5, remaining goals
  scaled by minutes left / 90. 18 tests on the win residual (99.722%), 2017/18–2024/25, 2025/26
  dropped first. `odds-check.yml` `task=comebacks-fetch` with `league` (downloads and caches
  `comebacks-<league>-`, counts only) and `task=comebacks` (the analysis; its restore paths
  must match the fetch's save paths).
- `lab/inplay_probe.py` (comebacks phase 2, step 1; owner-approved): `odds-check.yml`
  `task=inplay-probe` with `league` and `cap`. `hist_dates` set to one ISO time buys one
  historical h2h snapshot (10 credits); otherwise one live `/odds` call (1 credit), only if a
  match is in play (a free events list checks first). Prints each started match's prices per
  book, their age and ESPN's score then. Every bought answer is kept in
  `data/raw/inplay_probe/<league>/` (paid cache `inplay-probe-`, from 28 Oct); a historical
  snapshot already held is never bought again. First run (24 Oct, run 40136522857, 10 credits): the
  archive keeps in-play prices (four Premier League matches at half-time, Pinnacle,
  DraftKings and Betfair among the books; `docs/lab.md` "Phase 2, step 1"). A second
  snapshot (run 40136975819, 10 credits, 25 May 2025) agreed, except that Pinnacle's quote was
  sometimes stale. Live (25 Oct, run 40204253352, 1 credit): four Premier League matches at
  half-time priced live by 8–9 books, 0.2–1.4 min old, prices matching the score (`docs/lab.md`
  "Phase 2, step 1b").
- `lab/comeback_plan.py` (lead brief, 24 Oct; free, football-data only): phase 2's planner. Kickoff
  slots (one league's matches kicked off together) holding a favourite that trailed at half-time,
  2022/23–2025/26, eight leagues; one historical snapshot per slot requested at kickoff +
  `SNAPSHOT_AFTER` 55 min (UK `Time` → UTC), `HIST_COST` 10 credits; `designs` A–D and
  `matches_needed` (870 for a 3.8-point gap). `odds-check.yml` `task=comeback-plan`; log line
  `COMEBACK_PLAN_JSON`.
- Comeback phase 2, design B (owner-approved 24 Oct, cap 1,920; pre-registered in `docs/lab.md`
  "Phase 2, step 2", commit e4b3f8b): the frozen sample `lab/comeback_b_slots.json` (192 slots,
  210 trailing favourites, top five 2024/25; `comeback_plan.slot_list`).
  `lab/comeback_fetch.py` (`odds-check.yml` `task=comeback-fetch`, `cap`; 0 = dry run): one
  historical h2h snapshot per slot at `BOOKS` (ten, one region), `CappedBudget` with the
  3,000 reserve, first call budgeted at `FIRST_ESTIMATE` 20, stop if a call costs more than
  `MAX_CALL_COST` 10 or on any HTTP/network error; bodies and `calls.jsonl` in
  `data/raw/comeback_odds` (cache `comeback-odds-*`, saved even on failure, plus the artifact);
  a slot with a cached body or an answered call is never bought again; reads no outcomes. A sport
  key missing from the free sports list (`known_sports`) is never asked: its league-season is
  blocked in `guard.json` and counts as not priced (28 Oct, H2's ROU).
  `lab/comebacks2.py` (`task=comebacks2`, no key): the frozen analysis (quote check,
  `PIN_TOL` 0.05, DraftKings ROI pass rule at ≥ `MIN_MATCHES` 100, Betfair after 2%, implied
  gap, blend weight c). Log lines `COMEBACK_FETCH_JSON`, `COMEBACKS2_JSON`.
- Comeback phase 2, design C (owner-approved 25 Oct, 9,010 in all; pre-registered in `docs/lab.md`
  "Phase 2, step 3", commit dca429e): the judged sample `lab/comeback_c_slots.json` = design C's
  slots minus B's (709 slots, 902 trailing favourites, eight leagues 2022/23–2024/25, ~7,090
  credits); B is descriptive only. `comeback_fetch --slots C` (`odds-check.yml` `design=C`) buys
  in time order with the empty-data guard on every league-season (`guard_key`, e.g. "E0
  2022/23"; amended before any purchase): if its first `GUARD_FIRST` 3 snapshots have no started
  event freshly priced by DraftKings or Betfair (`snapshot_priced`), it stops buying that
  league-season and writes `guard.json` (its matches count as not priced). `comebacks2 --slots C` joins by league and season (`season_of`), counts
  not-priced slots, judges C minus B and prints B alone and C+B pooled as descriptive lines,
  with per-league and per-season tables.
- `lab/timelines.py` (owner, 25 Oct; exploratory, free; `docs/lab.md` "Goal timelines from
  ESPN"): ESPN scoreboard goal timelines on football-data's match days, eight leagues
  2017/18–2024/25. `fetch` (≤ 2 requests a second, `PAUSE` 0.5 s, retries on 5xx only,
  `RUN_SECONDS` budget, resumable; compact days in `data/raw/espn_timelines/<slug>/<YYYYMMDD>.json`,
  cache `espn-timelines-*`); `join` (names, date ±1 day, the 90-minute and half-time scores must
  match football-data's); `trail_first` (the underdog's opening goal, `minute_band`, half-time
  state), `behind_at` (minutes 15/30/45/60/75), `cells` (phase 1's `cb.cell` per group),
  `trail_first_costing` (one snapshot 5 min after each opening goal, shared per league and
  5-minute bucket, 2022/23–2024/25, beside the half-time slots). `odds-check.yml`
  `task=timelines-fetch` (counts only) and `task=timelines`; log lines `TIMELINES_FETCH_JSON`,
  `TIMELINES_JSON`.
- `lab/comeback_research.py` (lead brief, 26 Oct; no key): the frozen comeback summary for the app,
  `lab/comeback_research.json` (title, rule, verdict, cost, runs, `designs` C judged / B / pooled
  with by_league, by_season, by_band, the 930 DraftKings `bets` in kickoff order, `phase1`,
  `timelines`, `notes`), rebuilt from the cached snapshots via `comebacks2.match_rows`; fails unless
  runs 40176653428 and 40145295663 reproduce (`EXPECTED`). `odds-check.yml` `task=comeback-research`,
  log line `COMEBACK_RESEARCH_JSON`.
- `lab/heavy_favourites.py` (lead brief, 26 Oct; free, football-data only): scope of a 75%+ favourite
  comeback test (`MIN_FAV`; Pinnacle's close, else the average's close). Counts trailing at half-time,
  slots and credits for the eight leagues 2025/26–2026/27 (`EIGHT_YEARS`) and `OTHER` leagues with sport
  keys 2022/23–2025/26; `needed(gap)` sizes the sample. `odds-check.yml` `task=heavy-favourites`, log
  line `HEAVY_FAVOURITES_JSON`; `docs/lab.md` "Heavy favourites (75%+)" (the free scope; the draft there was replaced by
  design H's final pre-registration, frozen and run: H ∪ H2 inconclusive, run 40764816980).
- `lab/heavy_more.py` (lead, 28 Oct; free, no key): counts for the 75%+ idea beyond design H. It
  covers the domestic and UEFA cups (ESPN half-times; `DOMESTIC` = FAC, EFLC, CDR, DFBP, CI, CDF),
  football-data's extra leagues joined to ESPN half-times, and earlier priced seasons. ESPN days
  are cached in `heavy-espn-*` (saved on the `team/research` branch only, with no keep-alive
  row; a new study needing these days caches them from the default branch), and a run is resumable within `--minutes`. `why(exc)` names each
  error's type and line. `cup_prematch_slots` builds design H2P: one pre-match snapshot per
  domestic cup kickoff slot holding a match not level at half-time, at kickoff − 5 min (no guard,
  no score kept). `--prematch-out` prints `CUP_PREMATCH_SHA256` and `CUP_PREMATCH_JSON`.
  `odds-check.yml` `task=heavy-more`, log line `HEAVY_MORE_JSON`. The frozen file is
  `lab/h2_cup_prematch_slots.json` (911 snapshots, 9,110 credits, SHA 97976174…, run 40723506826;
  `docs/lab.md` "Design H2P"), bought by `comeback_fetch --slots H2P` from the default branch
  (run 40744814233: 911 snapshots; 3,590 credits by the cost headers). `--uefa-out` builds design
  H2U the same way for the UEFA cups (`UEFA`), leaving out the held Champions League closes
  (`HELD_UCL`, 2024/25 and 2025/26). The frozen file is `lab/h2_uefa_prematch_slots.json` (419
  snapshots, 4,190 credits, SHA ce759ff6…, run 40744037363), bought by `--slots H2U`.
- `lab/prematch_coverage.py` (lead, 28 Oct; counts only, no key, never a final score): what a
  bought pre-match design (H2P, H2U) holds. `coverage`: snapshots with any event and with one at
  the slot's kickoff, cost per call (empty snapshots bill 0), matches found (`find_side`: kickoff
  ±30 min, names via `same_team`, either way round) and with a full 1X2 at Pinnacle/DraftKings,
  by cup and season. `--trailing` (`trailing`): among the priced matches, favourites 75%+
  (Shin-fair, Pinnacle else DraftKings) and how many trailed at half-time (`half_times`: the
  cached `heavy-espn-*` days, names, status and half-time only); H2U adds the held UCL closes
  (`ucl_closes`, data-log `odds_history/UCL_closes.jsonl`). `odds-check.yml`
  `task=prematch-coverage` with `design`; dispatch it on the `team/research` branch itself
  (`heavy-espn-*` lives only there; GitHub caches are per branch, so a `team/research-<topic>`
  branch can't see it). Log lines `PREMATCH_COVERAGE_JSON`, `PREMATCH_TRAILING_JSON`. H2P (run 40750915981):
  359 of 911 snapshots held events; 722 of 1,686 matches priced, 697 of them FA Cup or EFL Cup.
  H2U (run 40753094483, 3,800 credits): 380 of 419 snapshots held events; 1,250 of 1,481 matches
  priced with the held UCL closes. `trailing` also returns `trailing_list` (the matches).
- `lab/h2_slots.py` (lead, 28 Oct; free, no key): design H2's slot list (`docs/lab.md` "Design
  H2"): the 75%+ favourites trailing at half-time from H2P, H2U (with the held UCL closes) and
  `heavy_more`'s extra leagues (`extra_league` now lists `trailing_list`; its KeyError in a
  season without a heavy favourite is fixed), one snapshot per slot at kickoff + 55 min, guard
  on, nothing used by B, C, H or X. `odds-check.yml` `task=h2-slots` (dispatch it on the
  `team/research` branch itself, as above), log lines `H2_SLOTS_SHA256`, `H2_SLOTS_JSON`. The frozen file is
  `lab/comeback_h2_slots.json` (70 slots, 700 credits, SHA aeadf289…, run 40755843673), bought
  by `comeback_fetch --slots H2` (cap 1,000) from the default branch: bought and analysed (below).
- `lab/heavy_analysis.py` (lead, 28 Oct; no key): the 75%+ favourites' judged analysis, H ∪ H2
  (`docs/lab.md` "Design H2"). H's rows from `comebacks2.match_rows`; H2's (`h2_rows`) through the
  same quote checks (`quote_fields`), events by `prematch_coverage.find_side`, results from
  ESPN's 90-minute score (`espn_results`, cups) or football-data's extra file (`extra_result`).
  `verdict`: ≥ `MIN_BETS` 136 usable and the ROI range above 0, else fail, or "inconclusive" under
  136. `designs` pooled (judged), H, H2, cups, leagues; `app_file` → `lab/heavy_favourites_research.json`
  (`RUNS`, `COST`). `odds-check.yml` `task=heavy-analysis` (run it once, on the `team/research` branch itself),
  log lines `HEAVY_ANALYSIS_JSON`, `HEAVY_RESEARCH_SHA256`, `HEAVY_RESEARCH_JSON`. Run once
  (40764816980): inconclusive, 114 bets.
- Research studies (owner, 28 Oct; shown by the app under Portfolio, registered in
  `publish.RESEARCH_STUDIES`): one committed JSON per study, `lab/<id>_research.json`, in
  `comeback_research.json`'s shape. Every field is optional except `verdict`: `name` (the row's
  label), `title`, `question`, `rule`, `verdict` ("pass" / "fail" / "pending"), `verdict_text`,
  `closed_at`, `preregistered_at` (date), `preregistered` {design key: commit}, `planned`
  {bets, matches, credits, note} (a running study's plan), `cost` {total, design_<k>, probes,
  …}, `runs` {name: run id or list}, `designs` {key: {role "judged"/"descriptive", label, short?,
  series?, bets, wins, win_rate, implied, implied_matches, gap, gap_ci95, roi, roi_ci95,
  betfair_roi?, betfair_roi_ci95?, not_priced?, by_league [{code, bets, wins, win_rate, implied,
  roi, roi_ci95}], by_season [{season, …}], by_band [{lo, hi, label?, bets, wins, win_rate,
  implied, roi, roi_ci95}]}} (key "pooled" = every bet), `bets` [{date, kickoff?, lg, home, away,
  odds, implied, won, design, pick?, profit? (per $1, when not odds − 1, e.g. a cash-out),
  result_text?, fav?, ht?}] in date order, `why` [{title, text, rows [{label, n, won, ref,
  unit?}], ref_name}], `notes` [...], and display words `price_name` ("In-play price"),
  `band_noun` ("favourite"), `band_title`, `band_note`, `designs_note`, `live_note`. The comeback
  study's `phase1` and `timelines` keep its own Why. Chances 0–1, ROI per $1, ranges [lo, hi].
- `lab/cashout.py` (owner via the lead, 28 Oct; exploratory, no key): hold vs cash out a winning
  underdog at half-time on the design B/C snapshots (`comebacks2.match_rows` rows now also carry `ft`,
  `close`, `dk_prices`, `model_draw`): entry at Pinnacle's close, cash-out at DraftKings' margin-free
  in-play chance × (1 − m), `MARGINS` 0/5/10%, a quarter-Kelly partial line; by design, entry band and
  half-time chance. `odds-check.yml` `task=cashout`, log line `CASHOUT_JSON`; `docs/lab.md` "Cash-out".
- `lab/cashout_plan.py` (owner via the lead, 28 Oct; `docs/lab.md` "Cash-out test"; free): the
  cash-out test's frozen sample `lab/cashout_slots.json` (design X, SHA-256 2c5738d8…): every match
  with an underdog quoted 3.0+ at the close (4.0+ primary), 2024/25 onward in the 18 leagues the
  archive prices in play, B/C/H matches left out, snapshots at kickoff + 55 and + 85 min shared per
  slot (`requests_for`); `--b64` prints the file gzipped in base64 with its SHA-256 (the sandbox
  can't download artifacts). `odds-check.yml` `task=cashout-plan`. Bought by `comeback_fetch
  --slots X`, which takes `--minutes` (the workflow gives 120) and resumes on the next run.
- `lab/cashout_test.py` (owner via the lead, 28 Oct; written before any outcome was read): the cash-out
  test's frozen analysis on design X. Per match DraftKings' Shin-fair underdog chance at half-time
  and the 70th minute (quote updated after kickoff, ≤ 5 min old, snapshot in its window); hold vs
  cash out at T 0.40/0.50/0.60 and margins 0/5/10%, and a half-time Kelly partial; growth
  log(1 + s × profit) at stakes 1/2/5% with its difference from holding, drawdowns, q's
  calibration; `verdict` = the one primary (5%, T 0.50, 2%, 4.0+, ≥ 300 decisions).
  `odds-check.yml` `task=cashout-test`, log line `CASHOUT_TEST_JSON`. Run 40706645115, rerun
  40709968765 after the result-join fix (`comebacks2.result_row`: teams plus kickoff when a pair
  meets twice at a ground, SC0/B1/G1): fail.
- `lab/cashout_research.py` (lead brief, 28 Oct; no key): the app file `lab/cashout_research.json`
  in the shape the app's research studies read (`kind: "cashout"`, `primary_rule`, `test_verdict`,
  `designs` = `analyse_band` dicts plus `role`, `label`, `by_league`, `by_season`: `primary` judged,
  `band_3_4`, `put_back` (B and C's matches back, half-time only, already read), `frozen_ht`,
  `season_2025` descriptive; `curves` (hold vs cash at 2%, $1,000, ≤ 200 points), `bets` (the judged
  rule's cash-outs), `why`, `notes`), rebuilt from `cashout_test`; fails unless the analysis run
  reproduces (`EXPECTED`). `odds-check.yml` `task=cashout-research` prints `CASHOUT_RESEARCH_JSON`
  (no bets) and the file as `CASHOUT_RESEARCH_B64` chunks with its SHA-256.
- `lab/cashout_check.py` (lead, 28 Oct; read-only, no key, H never joined to a result): checks on
  the cash-out hold line (football-data alone on every frozen match, the result join, unmatched
  matches, the matches B/C bought). `odds-check.yml` `task=cashout-check`, log line
  `CASHOUT_CHECK_JSON` (run 40708947532).
- `lab/strategy_search.py` (owner via the lead, 28 Oct; `docs/lab.md` "Strategy search with a
  locked holdout"; no key): every arm (a base of the raw model's best edge ≥ t, Lean's best z ≥ k
  on 1X2/DNB or every side; 1X2, DNB, AH and O/U 2.5 at Pinnacle's early price; none, one or two
  filters of different kinds) plus line-movement arms at the close (ROI only), on football-data
  before 2024-07-01 (`Holdout` checked on every row). One shared match bootstrap (2,000 draws)
  gives every arm's ROI and CLV ranges, White's reality check (recentred maxima over arms with
  ≥ 300 bets; per-arm adjusted p) and the null's share of arms above 0; finalists = CLV range
  above 0, ≥ 300 bets, p < 0.05, at most 3. `odds-check.yml` `task=strategy-search`, log line
  `STRATEGY_SEARCH_JSON`, every arm in the artifact; `--app-json` writes the app file
  `lab/strategy_search_research.json` (comeback research shape). Result (run 40646880618): 11,857
  arms, best CLV +1.3% with reality-check p 0.94, 2% of large arms above 0: no strategy found,
  holdout still locked.
- `lab/residual_map.py` (owner via the lead, 5 Nov; exploratory, no key; `docs/lab.md` "Residual
  map"): every outcome of every match, 2019/20–2023/24 (2024/25 on locked, `Holdout`), with the
  model, the blend, and Pinnacle's fair early and close prices. Core surfaces (`surface`: x =
  the market's chance, y = model minus market, z = won minus market; n and a match-resampled
  95% range per cell, `thin` under 200 rows) for the close and the early price; nine slices
  (`slice_grid`: the factor's levels × five bands of model minus the close): side, league,
  month, rest days, after a UEFA match (`load_europe`, ESPN), xG luck, new to the division,
  price move (descriptive) and Lean's driver; `multiplicity`, `NOTE`, `WARNING`.
  `odds-check.yml` `task=residual-map` prints the file as `RESIDUAL_MAP_B64` chunks with its
  SHA-256; the committed `lab/residual_map.json` is that text (run 42424591226: all eight leagues,
  16,276 matches; Understat's older seasons from the archived copies in `xg-good-`, I1 2022/23
  goals-only). `xg_status` names each Understat league-season file (ok, archived copy,
  goals-only) and `xg_note` puts that in the file's note; a tenth slice splits home sides by
  league. Result: 7 of 331 cells with 200+ rows exclude 0, fewer than chance; the four-league
  home-side cell did not hold (+0.9 points, −0.6 to +2.5). The lead builds the owner's 3D view from it.
- `lab/auc.py` (owner via the lead, 8 Nov; exploratory, no key; `docs/lab.md` "ROC AUC"): ROC AUC
  (weighted, tie-aware, one shared match bootstrap) of the match model, blend, Pinnacle's early and
  close and DraftKings' 48 h price (eight leagues 2019/20–2023/24), within 5-point price bands,
  live corner lines (SP1, D1, E1–E3; E0/I1/F1 locked) and goalscorer B's 2025/26 development rows
  (run 41346853368's artifacts). `odds-check.yml` `task=auc`, log lines `AUC_JSON`, `AUC_B64`;
  committed `lab/auc_research.json` (run 42457943922): model 0.662 vs Pinnacle early 0.680, no
  ranking beyond the price (within-band 0.499); goalscorer B 0.746 = the best price 0.746.

- `lab/corner_lean.py` (lead, 12 Nov; `docs/totals.md` "Corner Blend Lean: pre-registration"
  §4 with Amendment 1; no key): the corner Blend Lean's development gate. `look_rows` (Pinnacle's
  first two-sided look per team half line from 14 Oct, the newest close beside it),
  `attach_counts` (football-data HC/AC), `eligible` (`FIT_LEAGUES` SP1, D1, E1, E2, E3 only,
  never `LOCKED`; kickoff + 1 day before the fit; count known), `meets_minimum` (300 lines, 150
  matches), `fit` (logit p = a + b·logit(fair) + c·logit(model), σ), `c_range` (match bootstrap),
  `schedule` (first fit at the first look meeting the minimum, then every 28 days), `replay`
  (§3's picks, descriptive: z, driver, CLV vs Pinnacle's close). `odds-check.yml`
  `task=corner-lean-gate` (`design=counts`: counts only), log line `CORNER_LEAN_GATE_JSON`.
  Shared with the live track (24 Nov): `next_due` (the next 28-day date after the latest fit),
  `fit_at_times(df, times, fits)` (Amendment 1a at given check times; never changes a stored
  fit; `schedule` = it on the look times), `side_pick(p, pm, sigma, over, under)` (§3 at one
  line; an unquoted side is skipped) and `chances(row, fit)`.
- `paper_corner_lean.py` (owner, 24 Nov; `docs/totals.md` "Corner Blend Lean: the paper track"):
  the corner Blend Lean paper track in Team corners. `KEY` "corner_lean" (Pinnacle, judged) and
  `DK_KEY` "corner_lean_dk" (DraftKings, `variant_of`, descriptive). `bet_type` "corner_lean"
  (never "corners", so the corner tracks, bet alerts and `corner_strategy_of` ignore it),
  `portfolio` "corners", `p_source` "corner_blend" (Kelly on `model_p` = `p_bet`).
  - Ids: `<code>|<season>|<home>|<away>|cornerlean|<home/away>` (+ "|dk").
  - Ledger: `paper_trades/<code>_cornerlean_<season>.jsonl` (`paper._is_match_ledger` skips it).
  - `look_frame(rows, results)`: `look_rows` over every league, with counts attached for the fit
    leagues only. Each result frame (football-data's, ESPN's) is read on its own
    (`attach_counts(df, *frames)`). On 25–27 Nov, three publish runs that settled a match
    through ESPN joined the two, and the NaN kickoffs crashed `_result_index`, which now uses
    the date when the kickoff is empty. Nothing was missed (corners team, 27 Nov).
  - `update_fits`: stored fits plus, once, the backcast's at look times before `defined_at`, then
    a live one at `now` when due.
  - `fit_for` (the latest fit at or before a look), `candidates`, `best_per_team`, `new_trade`
    (the fit's `fit_at`, `fit_a`/`b`/`c`, `sigma`, `fit_lines`, `fit_matches`, `fit_source`; z,
    driver, tier, `p_bet`, `p_model`, `p_fair`; `close_missing` until a real close).
  - `open_trades` (a look before `defined_at` is backcast, `backcast_from` "corner_log"; a live
    look opens only before kickoff) and `update_ledger` (duplicate sweep, open,
    `paper.corner_close_update`, `paper.corner_settle_update`).
  - `judged(trades, defined, now, log_dir, verdict_file, target, deadline)`: 300 bets each with a
    final close, or the deadline (31 May 2027; under 300 = inconclusive); stored once in
    `corner_lean_verdict.json`.
  - `sections`: `strategy_section` plus `defined_at`, `note`, `gate_note`, `by_driver`, `fits`,
    `backcast`, `corner_lean_trades`, and `judged` (main) or `compare` (DK).
  - `run` (`paper.run` after the corner tracks, in its own try) and `summary_line`, log line
    "Corner Blend Lean: …".
  - `paper.portfolios_section(corner_lean=)` appends both sections to Team corners'
    `strategies` and puts the trades in `live.corner_lean_trades`, never in its `trades` or
    summary. `paper.awaiting_results` includes them.
- `paper_corner_shop.py` (owner, 24 Nov; `docs/totals.md` "Corner line shop vs Pinnacle: the
  paper track"): the corner line shop in Team corners.
  - `KEY` "corner_shop" (2%, judged) and `SHADOW_KEY` "corner_shop_1pct" (1%, `variant_of`,
    descriptive, its own entries).
  - `bet_type` "corner_shop", `portfolio` "corners", `p_source` "pinnacle_fair" (Kelly on
    `model_p`).
  - Ids: `<code>|<season>|<home>|<away>|cornershop|<home/away>` (`cornershop1` for the 1%).
  - Ledger: `paper_trades/<code>_cornershop_<season>.jsonl` (`paper._is_match_ledger` skips it).
  - `BET_BOOKS` (draftkings, fanduel, betmgm, betrivers; also the tie order), `SEEN_BOOKS`
    (bovada), `FRESH` 3 h, `JUDGED_FROM` 8 Nov.
  - `look_calls(rows)`: each team half line's first look call from 8 Nov with Pinnacle
    two-sided and fresh, plus every other book's row from the same call.
  - `evaluate(call)`: the best bettable gap, plus `gaps` per book (Bovada included).
  - `entries(rows)`: per track, one per match × team, the largest gap ≥ T.
  - `new_trade`: `book`, `book_name`, `gap`, `pinnacle_fair` (= `model_p`), Pinnacle's and the
    book's entry prices, `gaps`, `close_missing` until a real close, `from_log` for a look
    logged before `defined_at`.
  - `update_ledger`: duplicate sweep, open (a later look only before kickoff),
    `paper.corner_close_update` (Pinnacle), `_book_close` (`book_close_*`, `clv_book`),
    `paper.corner_settle_update`.
  - `sections`: `strategy_section` plus `defined_at`, `note`, `books`, `seen_books`,
    `judged_from`, `from_log` {trades, note}, `corner_shop_trades`, and `judged`
    (`paper_corner_lean.judged` from 8 Nov, `corner_shop_verdict.json`) or `compare`.
  - `run`, and `summary_line`: log line "Corner line shop vs Pinnacle: …".
  - `paper.portfolios_section(corner_shop=)` puts its sections after the corner Lean's and the
    trades in `live.corner_shop_trades`.

- `lab/lasso_residual.py` (owner, 8 Nov; `docs/lab.md` "LASSO on the market residual",
  pre-registered before any fit; development only, no key): one row per match, eight leagues,
  a multinomial logistic (draw reference) with Pinnacle's Shin-fair early 1X2 as a fixed
  offset and an L1 penalty on 13 frozen factor groups, 46 features (`FACTORS`: rest, europe,
  xg_luck, form_vs_market, newcomer, season_phase, model_gap, price_shape, and from the frozen
  list of 8 Nov motivation (`places`, the frozen place table; `table_features`, the table from
  results before the decision day), congestion (league, UEFA and `load_cups`' domestic cups,
  `LEAGUE_CUPS`, `CUPS_COMPLETE` and the `cups_covered` flag), last_match, red_card and sot_form
  (football-data's HST/AST/HR/AR via `fd_extra`, `data.COLUMNS` untouched)), fitted by FISTA in numpy
  (`fit_l1`, `lambda_max`; scikit-learn takes no offset). `walk`: 28-day blocks of decision
  days (kickoff − 4 days) from 2019-07-01, each fitted on matches kicked off before the block;
  `choose_lambda` picks λ on the window's last 365 days and refits the whole window.
  `build_factors` uses only results before the decision day (a test perturbs later results).
  `report`: selection share per factor, the refits' paths, log-loss improvement vs the price
  with a match bootstrap (pooled, per league and season), the T = 0.03 rule's CLV vs
  Pinnacle's close, and `gate` (range above 0 and a factor in most refits → ask to open
  2024/25). `Holdout` from 2024-07-01. `odds-check.yml` `task=lasso-residual`, log line
  `LASSO_RESIDUAL_JSON`.
- `lab/market_moves.py` (owner via the lead, 8 Nov; `docs/lab.md` "Market-move factor model",
  pre-registered before any code; development only, no key, 0 credits): can Pinnacle's early-to-close
  move m = log(fair close / fair early) be predicted at decision time? Design A = football-data's
  early price (eight leagues, scored 2019/20–2023/24); design B = Pinnacle at kickoff − 48 h in the
  bought ten-book history (`snapshot_files` never opens a file requested from 2024-07-01; scored
  2021/22–2023/24; football-data's early price unused). Factor groups: LASSO's 13 (`lr.build_factors`),
  cross-book (`fd_features` from `fd_books`; `book_features`/`look_rows`), market structure
  (`structure_features`, `days_early`), team-news proxies (`news_features`: games in hand, a cup or
  UEFA match within 4 days after). Group lasso (`fit_group`, FISTA on the Gram matrix) on m_home and
  m_away (clipped ±0.5; draw derived, `predicted_close`), ridge beside it (`fit_ridge`), `walk` in
  28-day blocks (`split_valid`: last 365 days, or the last third when under 1,000 rows precede it).
  Judged per design at 97.5%: R² range above 0, ≥ 300 bets and the T = 0.01 rule's CLV range above
  0 (`verdict`). `odds-check.yml` `task=market-moves` (restores the paid `odds-history-` cache with
  the archive fallback), log line `MARKET_MOVES_JSON`.
- Model tuning programme (owner via the lead, 8 Nov; Research lab 2; `docs/lab.md` "Model
  tuning programme"; development only, 2024/25 locked, no key). `lab/tuning_base.py`: `Config`
  (xi, xG weight, window, minimum team matches; `default_for(code)`), `walk` (the walk-forward
  Dixon-Coles for any configuration, identical to `backtest.walk_forward` at the defaults, with
  each refit's in-sample log loss every fourth refit and team ratings), `load_league` (from a
  first year, nothing at or after 2024-07-01), `with_prices` (Pinnacle's fair early and close),
  `boot_mean`. `lab/tuning_bias.py` (phase 1): four windows' learning curves, the blend with
  capped training rows, bias (out of sample − the close) and variance (out of sample − in
  sample) per league and pooled, team-rating stability. Workflow `tuning.yml` (`phase`, a job
  per league then a pool job; log lines `TUNING_BIAS_LEAGUE`, `TUNING_BIAS_JSON`).

- `lab/model_assumptions.py` (owner via the lead, 8 Nov; Model evaluation and tuning;
  `docs/lab.md` "Model evaluation, stage 1"; descriptive, no key): out-of-sample assumption
  checks on 2017/18–2023/24 per league. Goals: dispersion given the walk-forward model's means,
  home–away residual correlation, the 0-0/1-0/0-1/1-1 cells vs the model and vs independent
  Poisson (`goals_checks`). Corners: model (f) refitted every 28 days (`corner_walk`), dispersion
  under Poisson and the fitted NB2 (`corner_checks`). `odds-check.yml` `task=model-assumptions`,
  log line `MODEL_ASSUMPTIONS_JSON`.

  `lab/tuning_ceiling.py` (phase 2, descriptive, every oracle never tradable): the Lean backtest
  (all odds, Pinnacle early) against (a) the blend's chance replaced by Pinnacle's fair close,
  (b) the model's by Poisson on the match's own post-match xG (refitted blend; xG leagues),
  (c) the z cut swept in hindsight (`Z_GRID`), (d)/(e) the same picks entered at DraftKings'
  48 h price, the best of the ten books at 48 h (`best_at_look`, `entry_rows`, the paid
  odds-history bodies) and Pinnacle's quoted close; `tuning.yml` `phase=ceiling`, log line
  `TUNING_CEILING_JSON`.
  `lab/tuning_grid.py` (phase 3): blocks varied one at a time from the defaults (A xi × xG
  weight, R the ratings ridge via `Config.ridge`, B window × minimum team matches, C the blend's
  refit × minimum rows), each walk-forward from 2017-07-01; `nested` picks per league and season
  the configuration with the lowest log loss on earlier seasons and scores it against the
  default on the same rows; pass = pooled gain range above 0. `tuning.yml` `phase=grid`, log
  line `TUNING_GRID_JSON`.
  Block P (ρ via `DixonColes(rho_option=)`, `Config.rho`) and R2 (ridge {0, 1, 3, 10, 30}) run
  alone with `--blocks` (`phase=grid-rho`, `grid-ridge`). `tuning_base --xg-check` counts a
  season's xG coverage (`phase=xg-2025`). `lab/tuning_judged.py`: the frozen 2025/26 judged read
  (`dev_choice` picks each league's ridge on 2017/18–2023/24; `judged_rows` runs default and
  candidate over 2025/26 only, unlocking `Holdout` from 2025-07-01 with the logged reason and
  refusing any 2024/25 or 2026/27 row; `pool` gives the verdict); `phase=judged`, log line
  `TUNING_JUDGED_JSON`.
  `lab/model_scorecard.py` (model evaluation stage 2, part 1; descriptive, `docs/lab.md` "Model
  evaluation, stage 2"): on `residual_map.load_league`'s outcome rows (2019/20–2023/24) the
  model, blend and Pinnacle's early and close (`series_card`: log loss and Brier with paired
  ranges vs the early price, calibration, argmax confusion; `auc_card` via `lab/auc.py`'s
  `compare`; `threshold_card`: the Model 12% (`pick_12`) and Lean picks' 2 × 2 counts, win rate
  vs implied and fair early), and model (f)'s corners vs a league-mean baseline (`corner_card`:
  RMSE, MAE, log score, 80%/90% coverage; `corner_baseline`), 2017/18–2023/24. `tuning.yml`
  `phase=scorecard`; the pool prints `lab/model_scorecard.json` as `MODEL_SCORECARD_B64` chunks
  with `MODEL_SCORECARD_SHA256`.
  `lab/model_scorecard2.py` (stage 2, part 2; method in `docs/lab.md` before any run): the goal
  distributions on the live model with its ridge (`goal_rows`, `goals_card`: O/U 2.5 beside
  Pinnacle's own P>2.5/PC>2.5 (`pinnacle_ou`, no average fallback), total-goals RPS and 80%
  coverage and team goals beside a league-mean Poisson baseline, `goal_baseline`), the cup
  model beside the UCL closes (`cup_rows`, `cup_card`) and goalscorer B's 2025/26 development
  rows (`goalscorer_card`, T 20% confusion). `tuning.yml` `phase=scorecard2` (a `cup` job reads
  data-log's `UCL_closes.jsonl`; input `goal_run` = a `goalscorer-test.yml` run to score).
- `lab/xg_fallback.py` (owner via the lead, 26 Nov; `docs/lab.md` "An xG fallback without Understat",
  pre-registered before any code; development only, no key): the live match model
  (`dashboard.match_model`, per-league ridge) walk-forward from 2019/20 in four forms on the same
  rows: (a) Understat xG (`xg.with_xg`, weight 0.7), (b) goals only, (c) a shots proxy
  α·HST + β·(HS − HST) (`fd_shots`, `fit_proxy` per league on 2017/18–2018/19 by non-negative least squares, `proxy`), (c-sot)
  α'·HST. Model and blend (`lean_backtest.walk_forward`) log loss with paired ranges, Lean's picks
  and CLV per form, the recovery share R = (LL_b − LL_c)/(LL_b − LL_a), and `proposal` (the
  blend's c − b range below 0 and R ≥ 0.5). `tuning.yml` `phase=xg-fallback`, log line
  `XG_FALLBACK_JSON`.
- `lab/late_news.py` (Research, 30 Nov; `docs/lab.md` "Late team news"; counts only, no key, never
  a close or result): from data-log's `team_news/` and every-book log, per match the XI time
  (`xi_times`), moments with Pinnacle and DraftKings (`moments`), entry moments after the XI and
  more than `CLOSE_MINUTES` 18 before kickoff, run-to-run changes per book (`step_changes`) and the
  lag-rule triggers at the entry prices (`THRESHOLDS` 0/1/2%). CLI `python -m
  soccer_stats.lab.late_news --log-dir --since --until` on a local copy of data-log, log line
  `LATE_NEWS_COUNTS_JSON`.
- `close_gap.py` (lead, 9 Dec; free, no key; `docs/leagues.md` "Pinnacle's close: football-data's
  against our own"): per league the played matches before `GAP_END` (28 Oct 2026, the every-book
  log's start) with no football-data Pinnacle close, by window, and the close-only snapshots a
  historical buy needs (`odds_history.plan_snapshots`, less those held in the paid
  odds-history cache, 10 credits each); plus the timing variants' −25 and −15 snapshots over
  2024/25. `odds-check.yml` `task=close-gap`, log line `CLOSE_GAP_JSON`.
- `close_check.py` (lead, 9 Dec; free, no key; method and rule in `docs/leagues.md` "Pinnacle's
  close: football-data's against our own", written before the code): on the eight leagues'
  2022/23–2024/25 matches holding both, football-data's Pinnacle close (A) against the bought
  history's API close snapshot (B, `dk_price_backtest.quote`). `api_closes`, `both_closes`,
  `training` (A or B through `match_calibration.training_rows`), `price_measures`,
  `coef_measures` (`league_fit` at 2025-07-01, B − A and σ/σ_dnb ratios on one match bootstrap),
  `lean_bets`/`lean_measures` (`lean_backtest.walk_forward` with fits on A or B, CLV against A,
  common picks, paired CLV difference), `verdict` (the pooled rule: `COEF_TOL` 0.10,
  `SIGMA_BAND` 0.90–1.10, `COMMON_MIN` 0.90). `odds-check.yml` `task=close-check` (`design=counts`:
  `counts`, match counts only), log lines `CLOSE_CHECK_JSON`, `CLOSE_CHECK_COUNTS_JSON`.
- `lab/dk_gap_counts.py` (lead, 5 Nov; prices only, no key): how many matches a DraftKings vs
  Pinnacle price-gap rule would bet at the bought history's 48 h looks (`look_rows`, `counts`,
  `report`; per league, season, T and freshness; no result, close or CLV read).
  `odds-check.yml` `task=dk-gap-counts`, log line `DK_GAP_COUNTS_JSON` (run 42006552522).
  It backs `docs/lab.md` "DraftKings vs Pinnacle's fair price" (withdrawn, untestable: about
  15 bets a year) and "Line shop vs Pinnacle" (approved 5 Nov, rules frozen).
- `lab/research_overview.json` (owner, 8 Nov; `docs/lab.md` "Research overview"): every study to
  date in one file for the app's Research tab (UI Design builds it): `areas`, `verdicts`, and per
  study `area`, `name`, `when`, `verdict`, `question`, `sample`, `result`, `doc`, plus `measure`
  (clv/roi) with `value`/`lo`/`hi`/`bets`, a backtest's `roi` range, `luck`, and `due`/`due_date`
  for running tests. Copied from the recorded verdicts; Research updates it when one changes.
  Map: https://claude.ai/artifact/WkPzT1s1u5hK3qDS6LZFY8.
- `lab/markets_research.json`: goal and corner research numbers for Moneyline's Goals markets and
  Team totals rows (corners' are Team corners → Backtest's research view),
  verbatim from `docs/totals.md` with run ids; edit it when a result changes.
- `edge/`: `signals.py`, `totals.py`, `corners.py` (bake-off 1), `corner_recal.py`, `corners2.py`
  (bake-off 2; its 2026/27 test is locked until `EARLIEST_OPEN` 3 Feb 2027), `corner_history.py`
  (historical corner prices: not available), `market_probe.py` (live market discovery, `--leagues`,
  `--coverage`, `--names`), `lineups.py`, plus line-shopping and prop helpers (`run.py`).
  `corner_markets.py` (corners team, 8 Nov; `odds-check.yml` `task=corner-markets`, `cap`,
  lead's cap 20; `docs/totals.md` "Corner-market discovery"): per corner league one discovery
  call (regions us, uk, eu, au), then priced calls in the first `ODDS_LEAGUES` 3 (every corner
  key, team → total → handicap → first half, at Pinnacle, exchanges, then the books listing
  most, ten books = one region); `pairs` (margin, Shin fair), `against_sharp` (each side's
  value at Pinnacle's fair price), `summarize`; stops on a call billing more than planned;
  log line `CORNER_MARKETS_JSON`. `corner_moves.py` (`task=corner-moves`, no key; "Corner
  price moves", pre-registered): does model (f)'s side predict Pinnacle's look → close move,
  on the price log's half lines (`p_model_over` as logged); primary = mean sign(r) × m with a
  match-resampled range; log line `CORNER_MOVES_JSON`.
  `corner_alpha.py` (corners team, 8 Nov; `docs/totals.md` "Corner dispersion: candidate
  f-oos"): `CandidateFOos` = (f)'s means with α moment-matched on out-of-sample residuals (the
  last `OOS_DAYS` 365 before the fit, 28-day inner blocks; in-sample α under `MIN_OOS` 200,
  `alpha_source`); development only, scored by Model evaluation through
  `lab.model_assumptions.corner_walk(..., model=)`; judged once on 2025/26 (pre-registered):
  failed (run 42478718647; `lab/corner_foos.py`, `tuning.yml` `phase=foos-dev`/`foos-judged`), so
  it stays research code and (f) keeps its α.
- Data warnings: football-data's average/maximum Asian handicap columns are unreliable (use
  `match_markets.clean_prices`; Pinnacle's are fine). football-data's 2025/26 files have Pinnacle
  1X2 prices for only about half the season (E0 52%, E1 47%, E2/E3 30%): check coverage before
  fitting or pre-registering on 2025/26.

**Site and CLI**
- `publish.py`: builds `data.json`, `players_stats.json`, `players_stats_<code>.json` and the site.
  No Odds API calls except through the modules above.
  - Per live league `league_fixtures` → `(cards, source, block)`; UCL via `cup_league_fixtures`.
    Every card has `league`; `data.json` has `league_code`, `leagues` (`[{code, name, live,
    fixtures, odds}]`; an off league without fixtures is left out, `league_list`), `odds_sources`,
    `teams_by_league[code]` (`team_block`; a failure drops only that block), and
    `players_stats_by_league` (`league_season_stats`, SP1/D1/I1/F1 from Understat's cached file).
  - Names: `align_to_schedule` and `_season_teams` keep DraftKings events on scheduled cards;
    unknown pairs go to the source's `unmatched` list; the log prints "Duplicate fixtures: N".
  - `add_match_blend` (E0's `p_bet` from `E0_dk.json`), then `add_lean(data, match_blends())`: per
    priced card with a league fit, `p_bet` home/draw/away from that fit, `z`, `z_market`,
    `lean_pick` (None on `low_data` cards or without a fit; with `in_range` (bool) and
    `odds_range` [1.50, 3.00] since 24 Oct: `in_range` false = the pick opens no trade); `data.match_blends` = `{generated_at,
    note, leagues: {code: {coef, sigma, matches, fit_from, fit_to, fit_date, refit}}}`. Log
    "Match blends: … Lean picks: N".
  - Cards also carry `goals_cdf` (P(team goals ≤ k), k = 0..6), `total_goals_cdf` (P(home + away
    ≤ k) from the full score matrix), `team_totals` (`add_team_totals`, file reads only: `{book:
    "fanduel", fetched_at, home/away: [{line, fair_over, over, under}]}`, the newest FanDuel quote
    per side and line before kickoff), `corners` (`add_corners`: model, then the fetch on the
    default branch, then `add_quotes` per book; each step in its own try), `team_news` (ESPN, not
    the top-level FPL `team_news` dict) and `news` (FPL absences, E0, applied to the model).
  - `markets_research` (`lab/markets_research.json` + `team_total_progress`, counts only).
  - `research_studies` (owner, 28 Oct: every strategy we test shows in Portfolio, pass or fail;
    `research_studies()` over the registry `RESEARCH_STUDIES` = `[{id, file, portfolio, name}]`,
    `portfolio` in `STUDY_PORTFOLIOS` (comebacks = In-play research, moneyline): each committed
    `lab/<file>` passed through plus `id`, `portfolio` and `name` (the file's own `name` wins); a
    missing or unreadable file is skipped, so Research adds a study by committing its file;
    its own try; log "Research studies: <id> <verdict>, …"). Registered: `comeback_ht`
    (`comeback_research.json`), `heavy_fav_ht` (`heavy_favourites_research.json`),
    `cashout_ht` (`cashout_research.json`, the cash-out test: "Cash out a heavy underdog once it
    reaches 50%"), `strategy_search` (`strategy_search_research.json`, Moneyline; committed, #131). A search
    study's judged design carries `arms`, `best_clv`, `best_roi`, `reality_check`,
    `positive_share`, `by_market`, `top_clv`, `top_roi`, `finalists` and `sizing`, and the file
    `bets_of`; the app gives it its own view. A cash-out study (`cashout_research.json`; the
    test is closed: fail, rerun 40709968765) is `lab/cashout_test.py`'s `analyse` output laid into the same file:
    `kind: "cashout"`, `primary_rule` {t, m, s} (0.50, 0.05, 0.02), `test_verdict` (its `verdict`
    dict), `designs.primary` (judged, the 4.0+ band: `analyse_band`'s positions, won, avg_entry,
    quoted_ht, quoted_m70, `variants` [hold; cash T/m with decisions, at_ht, at_m70; kelly m/s],
    each with mean, sd, ci95, minus_hold and `growth` {"0.01"|"0.02"|"0.05": {mean, ci95,
    minus_hold, minus_hold_ci95, drawdown}}, `calibration` [{moment, lo, hi, n, won, implied, gap,
    gap_ci95}], plus `counts`, `by_league` and `by_season` {key: {positions, decisions, hold, cash,
    growth_minus_hold}}), `designs.band_3_4` (descriptive), `curves` {stake, start, points [{date,
    hold, cash}]} (bankrolls, ≤ 200 points; `flat` {stake 1, start 0, points}, the running
    profit of $1 a bet, which the chart draws when present, and `note`), `bets` (the judged rule's cash-outs: {date, lg,
    home, away, odds, won, moment, q, hold, cash}), any further descriptive designs (each one
    line: its hold and judged-rule numbers when it has them, else its bets) and `sample_note`
    (shown first, above the tiles: why the sample leaves matches out). The file shape is under
    "Research studies" in the research-lab code map. `comeback_research(path)` reads one file.
  - Every optional step is wrapped so it can't stop the build.
- `bet_alerts.py` (owner, 5 Nov; CLI `bet-alerts --log-dir --state`, `push/README.md`): phone
  alerts for new lead-strategy trades. `new_opens(log_dir)` = open events in the data-log
  working tree's `paper_trades/*.jsonl` whose ids HEAD's don't hold (None without a HEAD);
  `kind_of(t)` = `"lean"` (live, `strategy` lean, `rule_version` 2, in `LEAN_ODDS_RANGE`) or
  `"corners_dk"` (DraftKings corners passing `DK_BELOW60`'s filter), else None (backcasts,
  shadows, DNB, Model 12%, Pinnacle corners, updates); `message(t, kind)` = `{title, body,
  kickoff, url "./?trade=<id>", tag}`; `run(log_dir, state, env, post)` POSTs each to
  `ALERT_URL/alert` (Bearer `ALERT_TOKEN`, `TIMEOUT` 10 s, `BUDGET` 60 s, `MAX_ALERTS` 30),
  records each sent id in data-log `alerts/sent.jsonl` and the `--state` file (a retried push
  never re-sends), is off without the secrets or off the default branch, never raises; log line
  "Bet alerts: N sent (Lean L, corners C), M skipped[, F failed (…)]". Only HTTP status or the
  error type is logged. `sent.jsonl` is the record across runs, the state file covers a retry
  within one. `send_test(env, post)` (CLI `--test`) sends `TEST_MESSAGE` and reports the phones
  the Worker reached. `publish.bet_alerts_block` gives `data.json` → `bet_alerts` =
  `{worker}` (the Worker's https address from `ALERT_URL`, else None).
- `push/` (owner, 5 Nov): the Cloudflare Worker `soccer-model-alerts` (Workers Builds, root
  `push`, `npx wrangler deploy`, `wrangler.jsonc`: KV `SUBS`, vars `VAPID_SUBJECT`,
  `ALLOW_ORIGIN`; secrets `VAPID_PUBLIC_KEY`, `VAPID_PRIVATE_KEY`, `ALERT_TOKEN`, `PAIR_CODE`).
  `src/webpush.js`: VAPID ES256 JWT and aes128gcm (RFC 8291) on WebCrypto only; `src/index.js`:
  `GET /health`, `GET /vapid-public-key`, `POST /subscribe` (pairing code), `/unsubscribe`,
  `/test` (pairing code), `/alert` (Bearer token; 404/410 drops the subscription).
  `test/worker.test.mjs` (`node --test`, CI): RFC 8291 Appendix A byte for byte, the VAPID
  signature, every route on a fake KV and push service. `scripts/vapid-keys.mjs` makes the keys,
  token and pairing code once. Owner's set-up steps in `push/README.md`.
- `cache_archive.py` (owner, 28 Oct; stdlib only, run as a script by the workflows):
  `PAID` (name → key prefix, exact paths), `list_files`, `content_sha256`, `entry` (files, bytes,
  `by_path`, key, `content_sha256`, archive parts and sha256), `changed`, `merge` (an unchanged or
  missed cache keeps its entry), `verify`, `missing`, `key_prefix` (caches.yml's usage job: the longest kept-alive prefix a key starts
  with, else the key less its run id or content hash, so hashed `xg-good-<sha>` keys count as
  kept; 8 Nov); subcommands `entry`, `merge`, `verify`, `missing`. `ARCHIVED_FREE` (lead, 7 Nov): free caches archived like the paid ones,
  today `xg-good-` (`ARCHIVED` = `PAID` | `ARCHIVED_FREE`): `caches.yml` packs every row with
  `archive: true` into the same release and manifest and the fallback test covers it; each
  `xg-good-` restore is followed by the fallback action with `continue-on-error: true`.
- `cli.py`: `soccer-stats` commands (publish, log-odds, log-news, log-team-news, log-team-totals,
  log-corners, log-cup-odds, paper, close-plan, estimate-credits, estimate-team-totals,
  estimate-corners, estimate-cups, fit-match-blends, backtest-dk, backtest-lean, backtest-edge12,
  backtest-edge12-filters, backtest-band-edges, backtest-dnb, backtest-players, backfill-odds,
  backfill-player-odds, backfill-cup-odds, match-markets, team-totals-report, espn-probe,
  goalscorer-pilot, understat-probe, understat-repair, understat-backfill, player-lab, goal-lab, goal-league, goal-pool, player-odds-check,
  player-segments, corner-history-probe, cup-corners). `cup_and_league_results` gives the
  paper step football-data and ESPN cup results (tagged `result_source`).

## App (`web/`)

- One vanilla JS file (`app.js`), plus `style.css`, `index.html`, `sw.js`. Name "Soccer Model";
  the header subtitle names the league, or "N leagues".
- Bump the cache name in `sw.js` (`soccer-model-vNN`, now v88) on every web change, and
  `APP_VERSION` in `app.js` with it (the smoke test checks they match), or phones keep the old
  app. Updates reach a home-screen app without killing it: `sw.js` skips waiting and claims
  the page; `app.js` reloads once on `controllerchange` (not on the first install; `reloadOnce`
  can't loop), calls `registration.update()` when the app comes back to the front and on ↻, and
  on ↻ also reloads when the deployed `sw.js` names another version (`newerAppDeployed`). The
  header subtitle ends "App vNN". The smoke test's `updateCheck` runs with the service worker
  allowed: first install no reload, a new `sw.js` one reload, ↻ on a newer `sw.js` one reload.
- Tabs: Matches; Teams (per league, with Players season stats); Portfolio; Research (v78); Explore. The Record
  tab was retired in v66 (owner via the lead, 28 Oct; `setTab` sends any unknown tab to
  Portfolio): Goals & corners became Moneyline's goals rows (below), Match bets' model replay
  moved to Moneyline → Model (`modelReplayHtml`) and its DraftKings threshold sweep to Model 12%'s
  Premier League backtest (`dkSweepHtml`), Player shots to the retired portfolio's Backtest
  (`playerBacktestHtml`), and its minimum-edge panels were dropped (a one-line note stays).
- Competition filter (`leagueFilter`, localStorage `league`): chips for every league with fixtures
  or trades (on Moneyline → Backtest also every league in the backtest files); `LEAGUES` names,
  then `EXTRA_COMPETITIONS` (v70: the research studies' cups and extra leagues, FAC … ROU, as
  `inplay_events.COMPETITIONS`, [name, short]; any other code shows as is);
  "xG" only in Understat leagues (`XG_LEAGUES`), else "exp. goals".
- **Matches** (with `portfolio.strategy_order` containing `lean`, `leanOn()`): cards show only the
  Lean badge (`leanPick(fx)` = the card's `lean_pick`; "Strong · 2.6σ: Away @ +650 · Market-driven",
  or "Would pick now" when its Lean trade is on another side) and the open Lean trade. Open
  trades are keyed by match and strategy (`tradeKey(home, away, strategy)`). Lean's odds range
  (owner, 24 Oct; `leanOut(lp)` = `lean_pick.in_range === false`, `leanRangeInfo` from the Lean
  rule's `odds_range`, `odds_range_from`, `odds_range_note`): an out-of-range pick is shown
  greyed, not hidden ("Lean pick outside its odds range, no trade: Away @ +650 (Lean trades
  −200 to +200 only)", `.badge.lean-out`), the note counts in-range picks and the ones outside,
  and the match sheet says "No Lean trade: the pick is … at +330, outside Lean's −200
  to +200 range since 24 Oct". The note counts Lean picks and says Model 12% runs under
  Portfolio. Started matches: "In play"/"Finished", no pick.
  Without `strategy_order` (older data) the 12% live test shows instead (`bestPick` on
  `pickProbs(fx)`: raw `p` under `fixed_raw`, else `p_bet || p`; must match `trades.best_pick`).
- **Match sheet**: Markets (Model, Blend `p_bet`, DK margin-free, Odds, Edge = blend × payout − 1,
  σ column from `fx.z` with "mkt ±xσ" from `fx.z_market`), `leanPickText`/`driverText` with
  `LEAN_CAVEAT`; Team news (FPL first, ESPN injuries not already listed, Confirmed XI or "Not out
  yet"); Goals (model total-goals over/under 0.5–4.5 from `total_goals_cdf`, a fold with each
  team's goals and FanDuel's margin-free over); Corners (`cornersSection`: per team expected
  corners, one row per line and book with Model, Fair, Over, Under, Edge; "Live-test pick" and
  "Paper trade open" marks matched by match, team side, line and book via `cornerTrade`;
  `WEAK_CORNER_FIT` note for SP1, D1, E1; `UNTESTED_CORNER_FIT` note for E2, E3, where model (f) was never tested; `NO_DK_CORNERS` E1, E2, E3 get "DraftKings lists no team corners in …"); Player shots (Premier League; player trades are off).
  Cards with `no_model` (UCL clubs no league covers) show "No model chance: odds only"
  (`noModelHtml`).
- **Portfolio** (drill-down lists since v58, owner, 24 Oct; `state.pfLevel` "home" /
  "portfolio" / "strategy", in memory only, `pfLevelOn`): the top level (`pfHomeHtml`) lists one
  row per portfolio (name, status pill, its strategies, live profit of all of them together,
  settled and open counts) with retired Player shots behind a link; `PF_HIDDEN` is empty since
  v80 (Anytime goalscorer, hidden from 24 Oct, shows again with its paper track). A portfolio (`pfFolderHtml`, `data-pfid`) shows crumbs ("‹ Portfolio"), its
  name, status and note, the competition filter and one row per strategy (`strategyFolders`,
  `data-pfstrat`: full name, `stratMeta`, live profit and record, a "Backtest:" line from
  `backtestHeadline`). Since v59 (owner, 25 Oct) every strategy is its own row, none filed
  under another: a shadow test (corners' "…, below 60%") follows its parent, reads "Shadow test
  · places no bets · judged from …" and has no backtest line; an archived old rule
  (`archivedStrat`: `adds: "shadow"`, today Lean's all-odds rule) sits in an "Archive" list
  below, reads "Old rule, until …" and carries the whole Lean replay as its backtest. Lean's
  replay is the old rule (every price), so the new rule's row shows `leanRangeBt`: the replay's
  `by_odds_band` rows inside its `odds_range` (1.50–2.00 and 2.00–3.00), pooled ROI per $1
  weighted by bets ("Backtest: −1.8% · 1,345 bets, −200 to +200 · at Pinnacle"), and Lean's
  Backtest view notes the same. **Backtest at DraftKings' prices** (lead brief, 28 Oct; v65):
  Moneyline's replays of Blend Lean and Model 12% at DraftKings' own historical prices come as
  `strategy_backtests.lean_dk` / `.edge12_dk` (`kind: "draftkings"`, the Pinnacle files' shape,
  CLV against Pinnacle's close in the same snapshot). `btSourceView(key, lg)` puts a switch
  "At DraftKings' prices" | "At Pinnacle's prices" (`state.btSource`, localStorage `btSource`,
  DraftKings first; `btSources`/`btSourceOn`: only the sources whose file covers the chosen
  competition, the chosen one else the first) above a coverage line per file (`btCoverage`:
  seasons and leagues; "La Liga is only in the replay at Pinnacle's prices" when one book
  lacks it), "The same rule at both books" (`lbCompare`, DraftKings | Pinnacle, the
  competition's or All's metrics) and the chosen replay (`strategyBacktestHtml`, whose verdict,
  title and `btWhere` say which book via `isDkBt`/`bookPrices`). Lean's and the old rule's row
  headlines, and Model 12%'s, read DraftKings' file when it covers the competition
  (`btPartBest`; Lean's new rule still pools its range's bands, "· at DraftKings"). Model 12%
  under the Premier League keeps its DraftKings 2025/26 backtest (`E0_dk.json`, $10 a bet)
  first, then "Replays at DraftKings' and Pinnacle's prices" with the switch; without
  `edge12_dk` the old layout stays. Since v67 the DraftKings files' own fields show:
  under All the pre-registered test (`dkTestHtml`, `.dk-test`: `verdict`, Lean's `live_rule`
  and `all_odds`, pooled CLV vs Pinnacle's close in the same snapshot, its range above 0 to
  pass; `method` named), CLV against DraftKings' own close as a descriptive line
  (`dkCloseLine`, `clv_dk`, All and each league), within a competition "The same rule at both
  books" is like for like (DraftKings vs "Pinnacle, same matches" from
  `pinnacle_same_matches[key]`), and DraftKings' coverage table reads "DK 48 h" / "PIN
  close". The fixture copies data-log's real `lean_backtest_dk.json` / `edge12_backtest_dk.json`
  (trimmed by `_trim_dk`: 20 bets, no calibration, no `pinnacle_same_matches.by_season`,
  sizing curves only under All and the Premier League at every eighth point; made up from the
  Pinnacle replay only when data-log lacks them) and keeps every third point of the Pinnacle
  files' bankroll curves, All's included, to stay under 1.5 MB. Since v60 (owner, 25 Oct) the corners' two plain 12% tracks are
  archived too (`PF_ARCHIVED` {corners: pinnacle, draftkings}, `archivedTrack`: "Archived Oct
  25 · still logs every 12%-edge pick"; data and ledgers unchanged), so Team corners' main list
  is the two under-60% lines, renamed by `stratLabel` from the variant's `filter` and rule:
  "Model (f) vs Pinnacle: 12% edge, under 60% to win" (meta "Only the 12%-edge picks model (f)
  gives under a 60% chance to win · judged from …"; `variantShort` "Under 60% to win" in
  legends, readouts and the judged box). Since v71 (owner, 5 Nov) DraftKings leads Team corners:
  `leadOrder` puts the DraftKings track (and so its under-60% line) before Pinnacle's, in the main
  list and the Archive (`CORNER_LEAD`, display only; `trades.CORNER_STRATEGY_ORDER` and the
  ledgers keep Pinnacle first), and with nothing chosen a portfolio opens on its lead
  (`pfSelected` falls back to `pfLead`). Since v63 (owner, 26 Oct) Moneyline's Model 12% is archived too
  (`PF_ARCHIVED.moneyline` {keys: edge12, since, note}; its ledger and paper trades unchanged),
  and a draw no bet track goes to the Archive with its parent (`archivedTrack` takes a
  DNB track's `variant_of`), so Moneyline's main list is Blend Lean and Lean's draw no bet track;
  the Archive note joins the old-rule sentence and the portfolio's `PF_ARCHIVED` note. The
  top-level row's profit and settled/open counts are the portfolio's lead strategy's
  (`pfLead`: the first in its list that is not archived, a draw no bet track or a study;
  `leadTrades`; every trade when a portfolio has no sections): Moneyline = Blend Lean, Team
  corners = DraftKings under 60%; In-play research keeps its study headline. The meta names it
  ("Lead: … · 1 more · 2 archived") and the note says "Profit is each portfolio's lead
  strategy …". **Draw no bet tracks** (owner via the lead, 26 Oct; v62): `lean_dnb` and
  `edge12_dnb` (`adds: "dnb"`, `isDnbStrat`) each get their own row right after their parent in
  the main list (not the Archive), meta "Tracked beside the record · places no bets of its own ·
  a draw returns the stake" and, in place of a backtest line, the 24 Oct backtest's sentence from
  the rule note (`dnbBacktestText`); the top-level Moneyline row counts them ("2 draw no bet
  tracks") instead of naming them. Their trades resolve against `live.dnb_trades`
  (`strategyLiveSet`; `allTrades` too, for the sheet). A refunded draw (`isDraw`: void + push)
  reads "Draw · stake back" in rows and "Draw: stake back" in the sheet; `tradeStats.draws`;
  tiles say "(not refunded)" and "CLV … per stake not refunded", with a note that ROI counts only
  bets not refunded. "Profit over time" overlays only the parent ("1X2 (the record)", solid,
  its trades opened since the track's `defined_at`) and "Draw no bet" (dashed), both from
  `defined_at`, no marker; the parent's own chart leaves the track out. `dnbCompareHtml` replaces
  the judged box: "Compared with <parent>, since <date> · descriptive" from `compare` (trades,
  settled + refunded, profit, ROI, CLV per $ vs DraftKings; Pinnacle's per $ in a line; not a
  like-for-like cut). The page leads with the track's own `note` (`dnbHead`, above the
  tiles; the empty-state sentence and "(shown as a push)" stripped; Moneyline's section note is
  not shown on a track), and the rule box at the foot holds "The parent's rule, …". Backtest and Model show the parent's with a
  note. `lean_dnb` with `rule.source: "none"` says it starts after the refit that adds
  `sigma_dnb`. Trade sheet: strategy, "Built from DraftKings' 1X2" (`entry_prices`, side × (1 −
  1/draw)), chance "draw taken out", CLV per stake not refunded and per $ (`clv_dk_staked`,
  `clv_pinnacle_staked`). **Backcasts** (owner via the lead, 28 Oct; v68: every new strategy or
  track starts on the original portfolio's start, backcast from logged prices): any live section
  with `backcast.applied` (`bcOf`; `bcStart` = `started`, else Lean's `lean_started`; `bcDay`)
  gets one treatment. A draw no bet track's lines start at the backcast's start (the parent's
  counts its trades since then) with the "rule set (judged from here)" marker at its
  `defined_at`; a note "Backcast before <date>: this line starts <date>, with the N trades … the
  rule would have opened before it was set" (σ source when `sigma_from`), descriptive, the judged
  comparison counting only live ones (Lean's new rule keeps its own sentence); each trade with
  `backcast: true` carries a Backcast chip (`bcChip`, `.chip-backcast`) and a "Backcast" sheet
  row; the strategy row's meta and empty right side read "since <start>". The fixture adds seven
  synthetic `edge12_dnb` trades (`DNB_TRADES`: three won, two lost, a draw, one open;
  `FIXTURE_DNB_FROM` 27 Sep), the two opened before it marked `backcast`, and a `backcast` block
  from `FIXTURE_DNB_STARTED` 14 Sep (`add_dnb_backcast`, kept when paper.py builds one); none for
  Lean. **Research studies** (owner, 28 Oct; v64: every strategy we test shows in
  Portfolio, pass or fail; data `research_studies`, older data's `comeback_research` read as
  the one study): `studies()`, `studiesFor(portfolio)`, `studyStrat` (key = study id, `study`
  set; `isStudy`), `studyJudged` (role "judged", else the first design), `studyHeadline`,
  `studyRowHtml` (verdict pill `verdictPill`: Passed / Failed / Running, `.pill.v-pass` /
  `v-fail` / `v-run`, and since v69 Inconclusive (`verdict: "inconclusive"`, too few usable
  bets to decide; `.pill.v-inc`, neutral outlined; row "Result: too few bets to decide", page
  "Closed <date>: inconclusive, …", its `verdict_text` first; counted in `studyCounts`); meta "Closed Oct 25 · never traded · 8,011 credits" or "Pre-registered Oct
  4 · planned 410 bets · up to 4,300 credits"; the judged ROI per $1 on the right, "Running" for
  a pending study). In-play studies are the rows of "In-play research" (id `comebacks`,
  `CB_ID`; "Comeback bets" until 28 Oct): its top-level row counts them ("3 studies · N credits",
  "1 failed · 1 passed · 1 running · never traded"; `cbHeadline`, never live profit; one study
  shows its own headline), its pill is `researchPill` (Running while any is pending, "Closed: no
  edge" when all failed, else Research), its list is `cbFolderHtml` (no chips; selection
  `state.pfStratResearch`). Pre-match studies are Moneyline rows after its strategies
  (`pfStrategies`): a failed one in the Archive (`archivedStrat`; the Archive note says failed
  studies stay with their result), a running or passed one in the main list (the top-level row
  adds "N studies running"). A study's page (`studyPageHtml`, from `pfStrategyHtml` for any
  selected study) has Result and Why; a pending study's Result is its plan (`studyPlanHtml`:
  pre-registered date and commits, planned sample, credit cap, spent so far, question, rule).
  A search study (`studySearch`: the judged design has `arms`; today the real strategy search,
  `strategy_search_research.json`, #131, in Moneyline's Archive) has its own Result
  (`studySearchHtml`): verdict, tiles (rules tried, best CLV with the luck check's p, the share
  of large rules beating the close against a no-skill search, finalists and cost), "The best rule,
  against luck" (`reality_check.clv`), the shares as rows (`cbRowsChart` `cbshare`), the best
  rule's curve (`cbcv`, from `bets`' `profit`; `bets_of` names it), every market (`rangeChart`
  `cbmk` from `by_market`), the best rules by CLV (`top_clv`, 10 then a fold) and by ROI (folded)
  with each rule's p, and the bets (market and side, CLV; result from `profit`). Rule labels are
  put into words by `ruleWords` ("Asian handicap, edge ≥ 0% · Premier League, odds 2–3"). Its row
  reads "None found · of 11,857 rules". The fixture keeps 60 of its bets and 12 rules per list.
  A cash-out study (`studyCashout`: the judged design has `variants`) has its own Result
  (`studyCashoutHtml`): verdict, tiles (decisions with half-time and 70th-minute counts, growth
  vs holding at the judged stake with its range via `growthText`, hold and cash-out per $1),
  the judged rule in words with the sample's counts, hold vs cash out (`overlayCurveChart` id
  `cbcv`: `curves.flat`, the running profit at $1 a bet, when present, with the bankroll at the
  judged stake in one sentence, since at 2% both fall to almost nothing in the real file; else
  the bankrolls from `curves.points`, base `curves.start`) and `curves.note` folded, the grid by threshold and margin
  (`.co-grid`, the judged row `.co-primary`), the Kelly partials folded, the in-play price's
  calibration (`cbRowsChart` `cbcal`, per moment and band), the other band in one line, tables by
  league and season, and the cash-outs folded (moment, chance, hold and cash per $1). Its row
  reads the growth difference ("growth a bet vs holding"). The fixture uses Research's file when
  it is committed, trimmed (`_trim_cashout`: the judged design whole, hold and the judged rule for
  the other samples, 60 points a curve, 40 cash-outs), else a made-up one in its shape
  (`_cashout_study`); beside them a made-up passing study (`_passed_study`) and an inconclusive
  one (`_inconclusive_study`). Since DraftKings' replay covers every league (28 Oct) the fixture
  keeps backtest parts whole only in `FULL_LEAGUES` (E0, SP1, E3, UCL): elsewhere DraftKings'
  files drop seasons and edge/CLV bands and Pinnacle's drop calibration, to stay under 1.5 MB.
  The first study, "$1 on the trailing favourite at half-time" (`comeback_ht`), renders as before:
  its page (`cbStrategyHtml` → `studyPageHtml`) has Result and Why in place of Live / Backtest
  / Model (other portfolios fall back to Live paper). Result (`studyResultHtml`, any study: tiles on the judged design, Betfair and not-priced lines only when present, one profit line per design with `betProfit` = `profit` or odds − 1, rows by league, season and band only when present, cash-out `result_text` in the bet list): verdict, "No live
  trades", tiles (bets, won vs the price with the gap, return per $1 and range, cost in
  credits), Betfair after 2%, profit over time at $1 a bet (`cbProfitChart`, scrub id `cbcv`: C
  judged solid, B and the two together dashed, from `bets`), return by league and season
  (`rangeChart` `cblg`/`cbse`), won vs the in-play price by pre-match favourite band
  (`cbRowsChart` `cbband`: Wilson ranges), the judged bets folded (50, then 100 more per "Show
  more", `state.cbShown`). Why (`cbWhyHtml` for a study with `phase1`/`timelines`, else `studyWhyHtml`: its `why` sections with `cbRowsChart` rows `why<i>`, then `studyMeasuredHtml`): phase 1 (`cbp1`), the ESPN timelines by minute
  (`cbmin`), the conclusion, and run ids and pre-registration commits under "How this was
  measured". The minute chart and its totals use the matches with a fair benchmark
  (`benchmarked`, 3,789); a bet's `implied` can be null (shown "–"). The "Won" tile and the Why text use the like-for-like pair
  on the bets with a fair price (`cbPair`: implied + gap on `implied_matches`, "17.0% vs 21.3%
  … on the 700 bets with a fair price"); the per-league, season and band rows mix every bet's
  win rate with the priced bets' chance, and a note under them says so. A strategy
  (`pfStrategyHtml`) shows crumbs "‹ Portfolio › Moneyline" (`data-pfnav`), its name and status ·
  rule ("Shadow test of …" / "Archived: the rule until …"), the competition filter and Live
  paper / Backtest / Model (a shadow test's or archived rule's Backtest and Model are its
  parent's, with a note). A portfolio with one strategy (Player shots) opens
  straight on its views. Tapping the Portfolio tab again goes back to the top; the match sheet's
  corners link opens the Team corners list. Selections stay in `pfId`, `pfStrat` (Moneyline)
  and `pfStratCorners`. Live (`liveStrategyHtml`): tiles counted from the strategy's own trades after
  the filters (`tradeStats`), the <200-settled caveat, paper.py's ROI range only when its summary
  covers exactly the trades shown, Lean's driver panel (`by_driver`, filter `pfDriver`), "Profit
  over time" (`curveChart`: scrubbable, see below), "Bankroll: flat $10 vs ¼ Kelly" (owner, 24
  Oct; `sizingHtml(id, sizing)` on the strategy's `sizing`, scrub id `kz-<key>`; the same on
  Backtest from the part's `sizing`, `bz-<key>-<lg|all>`, beside the bands: the framing line
  "Flat $10 is the record. Kelly is shown for comparison and only helps once a strategy beats
  the closing price."; `overlayCurveChart` with `opts` {id, base 1000, axis/end `bankUsd`,
  `sizingReadout}` drawing flat, ¼ Kelly and, for Model 12%, `kelly_raw` ("Kelly on the raw
  model (over-confident)") from each block's `curve`; tiles for ¼ Kelly with flat beside it
  (bankroll now, profit, max drawdown, bets staked / no stake / no chance); `drawdownText`:
  flat past $0 or `max_drawdown_pct` > 1 reads "would have gone broke (fell $X below the
  $1,000 start)", Kelly under $1 "bust"; `p_note` and `note` folded; the trade sheet's
  `kellyStakeLine` from `sizing.kelly.stakes[id]`: "¼ Kelly stake: $x" or "Kelly: no stake
  (no edge on the calibrated chance)", plus "How it was sized" (`data-klrow`, on the open
  strategy's live view) jumping to its row). Under it the folded "Kelly bet log" (v72; live
  strategies only, `kellyLogHtml(x, kelly)`, `details#kl-<key>`): the formula line
  (`KELLY_FORMULA`), the chance used (`KELLY_CHANCE` by `p_source`), then `kelly.log` newest
  first, 25 rows then 50 more a tap (`state.kellyShown`, `data-klmore`), columns date, match
  and pick, odds (American and decimal), chance, full Kelly, stake ($ and % of the bankroll,
  "capped at $50", or "No stake" with the reason), result, P/L (flat $10's beside it) and
  bankroll after; a table on a laptop, one stacked block per bet under 700px (`.kl-table`,
  cells labelled from `data-label`). Backtest sizing says in one line that the backtests keep
  no per-bet stakes. The fixture keeps each log's newest 27 rows (`trim_kelly_logs`), every judged
  design-C bet of the comeback study but a third of design B's (the fixture test counts C), the
  backtest files' bankroll curves at every fourth point (All and `FULL_LEAGUES`) or eighth (the
  rest), Pinnacle's files' calibration only in `CALIBRATION_LEAGUES` (E0, SP1, UCL) and their
  edge and CLV bands only in `FULL_LEAGUES`: about 1.48 MB in all, 7 Nov.
  "Where the bets sit on the odds" (owner, 24
  Oct; `liveOddsBandsHtml`: the backtest's `oddsBandChart` on the section's `by_odds_band`, or
  `by_league[lg].by_odds_band`, rows `lob-<key>-<lg|all>`, CLV on the section's
  `odds_bands.clv_field`; the ROI table; on Moneyline a table beside the same strategy's
  backtest bands, "In the backtest … CLV was x"; a note that live samples are small and the
  backtest bands answer the edge question; corners have no priced backtest, so no
  comparison), Open / Awaiting result / Settled lists (`tradePhase`:
  upcoming, in play under `IN_PLAY_MIN` 135 min, awaiting, settled; started trades show their
  close and CLV), the rule note (Lean's row reads "1σ+ · −200 to +200" and its rule box leads
  with the odds range). Shadow-filter variants (owner, 23 Oct; any live strategy
  with `variant_of`, today the corners' `pinnacle_below60` / `draftkings_below60` and Lean's
  `lean_all_odds`): an
  own row right after the parent (`pfStrategies` orders it there; its Backtest
  and Model show the parent's), its own trades and tiles via `trade_ids`, one box
  (`sinceDefinedHtml`) with a descriptive "Whole period, from <first trade>" part on top
  (the variant's and parent's full summaries, and the CLV difference kept minus all computed
  in the app from the trades' `clv_pinnacle`, won or lost with a value (as the summaries), with n; "includes the
  trades the 60% cut was chosen from, so it can't prove the filter") and the pre-registered
  "Judged from <date>" part below: `since_defined` variant vs parent, each
  `clv_diff` difference and range with `trades`, `kept`, `matches`: `clv_pinnacle` is the
  judged measure on both corner tracks, `clv_dk` a descriptive line on DraftKings'; "Not
  enough trades yet" under `JUDGE_MIN` 30 kept; N in "picked after the first N settled
  trades" = the parent's settled trades opened before `defined_at`; an `error` variant shows a banner).
  A variant with `adds: "shadow"` (Blend Lean, all odds (old rule), 24 Oct) is a superset: its
  `trade_ids` resolve against the live `trades` and `shadow_trades` together
  (`strategyLiveSet`), shadow rows carry "Shadow: no trade opened (outside the odds range)"
  (`shadowChip`), the row sits in the Archive list ("Old rule, until …"), the
  live rule is the kept side ("Live rule" vs "All odds (old rule)"; the cut is "the odds
  range"; `old_code` trades are noted), notes come from the variant's `note` (or its
  `filter.note`) and its rule note precedes the parent's. Lean's own line is the new rule
  backcast from its first trade (`backcast`, Moneyline #91): both overlay lines start at
  `backcast.lean_started`, the marker reads "rule set (judged from here)", Lean's view notes
  "Backcast before <date>: …" (descriptive), and the variant box's descriptive part is "Before
  the rule, <start> to <date> · backcast" from the variant's `before_defined` (same shape as
  `since_defined`, "Live rule (backcast)" vs "All odds (old rule)", plus "Cut (outside the range)" from
  `backcast.cut`) in place of "Whole period"; with a parent or its variant selected, "Profit over time" is
  `overlayCurveChart` (parent solid, named "All", or "Live rule" beside a shadow; variants dashed, end labels, legend, a "filter set
  (judged from here)" marker at `defined_at`; readout "Sat 18 Oct · All +$23.40 · Below 60%
  +$31.10 (difference +$7.70)"). The fixture builds them through `paper.corner_strategies`, moving `defined_at` to 20 Sep
  (`FIXTURE_DEFINED_AT`; the real 23 Oct is after its `NOW`). Corner CLV is the trade's own book's (`tradeClv`). Backtest
  (`strategyBacktestHtml(bt, lg, key)` for `strategy_backtests.lean` and `.edge12`): verdict, units
  tiles, per-league ROI and CLV range plots, seasons, coverage and fits, bet list; UCL (`kind:
  "close"`) gets `closeVerdict`; Model 12% under the Premier League shows the DraftKings backtest
  first. Bands (owner via the Research lab, 23 Oct; `backtestBandsHtml`, in the full and brief
  views, from the part's `by_odds_band`, `by_edge_band`, `by_clv_band` and the file's `bands`):
  "Where the bets sit on the odds" (`oddsBandChart`, rows `ob-<key>-<lg|all>`: share bar,
  CLV dot and range with 0 marked, "no bets" for empty bands; ROI, range, bets and won vs
  needed in a table below, not plotted), "Claimed edge vs what the price did" (`edgeClvChart`,
  `ce-…`: x = the band's mean `claimed`, y = CLV with range, dashed y = claimed and y = 0; a
  verdict from `edgeVerdict`/`bandTrend`, the bet-weighted slope and the first and last bands
  agreeing; a table with claimed, σ for Lean, CLV, ROI, bets) and the fold "Does beating the
  close predict profit?" (`clvProfitFold`, a `rangeChart` of ROI by CLV band, `cb-…`). UCL Lean
  (0 bets) keeps its note and draws none; UCL's CLV says "Pinnacle's close at the same moment". Corners' backtest is the research view (`researchBacktestHtml`). Model (third view,
  Moneyline and Team corners only; `modelViewHtml(cur, x, lg)`): equation cards from
  `portfolio.models` (`MODEL_KEYS`: Lean → `blend` then `match`, Model 12% → `match`, corners →
  `corners_f`; `equationCard`: equation lines, terms folded, the chosen competition's fitted
  numbers in words via `modelNumbers`, or a per-league table under All via `modelTable`); for
  Lean the blend's shape (`shapeChart`: p_bet's home chance against the market's fair one,
  draw and away sharing the rest 45 : 55, the model equal / 10 points higher / lower, plus the
  diagonal; under All the Premier League's fit); then "Lined up with results": (a) every
  outcome (`reliabilityChart`, SVG, x predicted, y happened, model ring / blend dot / price
  tick with Wilson ranges, from `strategy_backtests.<lean|edge12>` → `calibration.all_outcomes`,
  `all` under All), (b) the strategy's own backtest bets and (c) live paper trades
  (`binRowsChart` rows: said ring, break-even tick, won dot and range, blue when it won at least
  as often as the price implied; live bins merge only under 3 trades and a `few` bin, under
  10, is greyed and labelled "few trades"; `calibration.bets`, the live section's `calibration` and its
  `by_league`), (d) corners: every logged half line per book (`quote_calibration[book].model`,
  with the model's and the price's slopes). Slopes in words (`slopeWords`: 1 = right, below 1
  over-confident). Corners also get model (f)'s shape (`cornerShapeChart`: the chance of over
  3.5 / 4.5 / 5.5 corners against the team's expected corners, 2 to 9, NB2 via `nbOver` with the
  league's `alpha_home`; under All the Premier League's fit) and the diagonal reliability chart
  over every logged half line (model (f) ring, the book's fair price tick), with the per-bin rows
  folded below it. A corner trade with `close_missing` (corners team, 23 Nov, PR #258: its line
  moved and had no real closing quote; close and CLV fields empty) reads "No close: the line
  moved and had no closing quote" in the sheet's Closing odds row (`NO_CLOSE_TEXT`, v86); its row
  shows no CLV figure (fixture: the settled Wolves v Leeds trade; smoke step `portfolio-corners-no-close`).
  Every chart scrubs (see below). Missing blocks or `error` give a plain note; the data files' own notes are
  folded under "How this is measured". On Moneyline's Model view the chips list every league in
  the backtest files, as on Backtest.
- **Sizing switch** (owner, 7 Nov; v75): "Sizing: Flat $10 | ¼ Kelly" at the top of every
  Portfolio level (`sizingSwitchHtml`, `data-sizing`, `state.sizing`, localStorage `sizing`
  through `store`, default flat; `kellyOn`). Flat $10 stays the record; in Kelly mode the framing
  line `KELLY_FRAMING` shows under the switch, and every figure reads the section's
  `sizing.kelly` (`kellyOf`: the block, `flat` and its `log` rows by trade id; `kellyTrade(t, kl)`:
  the log row, else `stakes[id]` with P/L from the result; `kellyStats`; `kellyText`;
  `kellyHome(t)`: the first live section sizing a trade). Never invented: a section without
  `sizing.kelly` reads "Kelly not tracked" (today the line shop's 1% line in the fixture).
  - Portfolio home: the lead strategy's ¼ Kelly profit, "· ¼ Kelly", and "bankroll $X of
    $1,000" in the meta; the note says "at ¼ Kelly on its own $1,000 paper bankroll".
  - Strategy rows: ¼ Kelly profit and ROI on staked beside the won–lost record.
  - Live paper: tiles (bankroll now, ¼ Kelly profit and ROI on staked with flat's beside it, max
    drawdown, bets staked / no stake / open at risk; bankroll and drawdown are for every
    competition); "Bankroll over time, ¼ Kelly" (`kellyCurveHtml`, scrub id `kv-<key>`, Kelly
    solid, flat dashed) in place of "Profit over time"; `sizingHtml(..., compact)` keeps only the
    notes and the Kelly bet log; paper.py's flat ROI range is hidden.
  - Trade rows, in both modes (owner, 7 Nov): every live row of a section with `sizing.kelly`
    (`pfTradeRow(t, kl)`, `kellyCell`) shows ¼ Kelly beside flat $10: the stake and its share of
    the bankroll with "to win $X" while open, the ¼ Kelly P/L with the stake and share once
    settled, "capped at $50" at the cap, or "No stake" with a short reason (`KELLY_SHORT`), in two
    right-hand columns (`.vals.two`: `.vcol` Flat 74px, `.kcol` ¼ Kelly 84px; owner via the lead,
    7 Nov: chosen over a stacked line) headed once per list by `kellyColsHead`. Nothing in a
    trade row is truncated: its `.meta` lines wrap, and a `.nowrap` phrase (the DraftKings CLV
    line) moves to its own line and wraps if still too wide. The Open and Settled headers add "¼ Kelly $X at risk" and "¼ Kelly ±$X". A section without
    `sizing.kelly` (the line shop's 1% line in the fixture) keeps flat alone.
  - Trade sheet: the Kelly line (`kellyStakeLine`, now with its share of the bankroll and the
    cap; the line shop's chance is Pinnacle's fair one) leads, above the table.
  - The cap (owner, 8 Nov; v79): a fixed $50, 5% of the $1,000 start, not 5% of the current
    bankroll. `KELLY_CAP_TEXT` "$50 (5% of the $1,000 start)" in `KELLY_FORMULA` and the trade
    sheet's Kelly line, `KELLY_CAP_SHORT` "$50" in the trade-row column and the Kelly bet log
    ("capped at $50"); each stake still shows its share of the bankroll that sized it. The labels
    read only `capped`; the data fields keep their names (`fraction` = the stake's actual share).
  - Backtest: the bankroll chart (`sizingHtml` on the part's `sizing`) leads, above the tiles;
    since v76 (data-log's files carry them from 7 Nov) each bet in the list has a ¼ Kelly line
    (`kMeta`: "¼ Kelly $x (y% of $B) · ±$P" from `kelly_stake`, `bankroll_before`,
    `kelly_profit`, or "¼ Kelly: no stake"), under a note naming the bankroll from `kelly_from`
    (`.bt-kelly`: "pooled" = one $1,000 bankroll over every domestic league in date order, a
    league code = that league's own). A file without `kelly_stake` in `bet_fields` keeps the
    "no per-bet stakes yet" note (`.bt-no-kelly`).
  - Matches: the open Lean trade's badge adds "¼ Kelly stake $X" (`openBadge` via `kellyHome`).
  - The line shop sizes on Pinnacle's fair chance (`sizing` on its sections); the Kelly bet log
    names it.
- **Line shop vs Pinnacle** (owner-approved 5 Nov; v74; `paper_lineshop`): Moneyline's
  `live.strategies` carries `lineshop` (the 2% judged line) and `lineshop_1pct` (`variant_of`
  "lineshop", `adds: "threshold"`, a descriptive comparison), both right after Blend Lean in the
  main list; their trades resolve against `live.lineshop_trades` (`isLineshopStrat`: rule
  `rule: "lineshop"`; `strategyLiveSet`, `allTrades`). Rows: `stratMeta` ("Live since … · 2%+
  over Pinnacle's fair price · best of 4 books · backcast from …"; the 1%: "Descriptive
  comparison · a 1% gap · never judged") and, in place of a backtest line, `lsJudgedLine` ("Judged
  at 300 bets: N with a final close so far", then the stored verdict). The page has Live paper
  only (no model, no backtest), "Avg gap" in place of "Avg edge", no Kelly sizing; `lsJudgedHtml`
  (`judged`: "N of 300 bets with a final close" and a bar until `verdict` is set, then
  Passed/Failed with mean CLV vs Pinnacle's close and its 95% range, `read_at`, "never changes"
  when `frozen`); the 1% line's `lsCompareHtml` (`compare`: trades, settled, profit, ROI, CLV vs
  Pinnacle per line since `defined_at`); `lsBooksHtml` ("Where the price was": `books` counts and
  `age_note`); the overlay "2% gap (judged)" / "1% gap" with the "rule set" marker at `defined_at`;
  the generic backcast note plus the block's `exception`. Trade rows (`isLineshop`: `bet_type`
  "lineshop") show the gap and book, "Quote N min old when logged" (`price_age_min`, flagged
  `.ls-old` "(old)" from `LS_OLD_MIN` 10) and Pinnacle's fair chance; CLV is `clv_pinnacle`
  (`tradeClv`, `tradeBeat`). The sheet adds the quote's age (the book under Bookmaker), Gap at entry, Pinnacle's
  fair chance at entry (its 1X2 and age), "CLV vs Pinnacle's close (judged)" and the book's own
  close (`clv_book`), and drops model-only rows. Since v75 its sections' `sizing` (on Pinnacle's
  fair chance) shows like any other strategy's. The fixture adds ten synthetic trades through
  `paper_lineshop.new_trade` (`LINESHOP_TRADES`, `lineshop_trades()`; `defined_at` moved to
  27 Sep and `BACKCAST_START` to 14 Sep), without the sections' `calibration` (no Model view),
  and drops the 1% line's `sizing` so "Kelly not tracked" is tested.
- **Bet alerts** (owner, 5 Nov; v73; `push/README.md`): at the foot of Portfolio's top level
  (`alertsHtml`, `.alerts-card[data-alerts-state]`), state in `state.alerts` (`alertsRefresh`):
  "setup" (no `bet_alerts.worker`), "unsupported" (`alertsSupport`: no service worker, PushManager
  or Notification; on iPhone outside the home-screen app it says alerts need the home-screen app
  on iOS 16.4+), "blocked" (permission denied), "off" (pairing code field until one is kept in
  localStorage `alertCode`, "Turn on"), "on" ("Send a test", "Turn off"), "busy". `alertsAction`
  (`data-alerts`): "on" asks permission first (iOS needs the tap), fetches the Worker's
  `/vapid-public-key`, subscribes and POSTs `/subscribe` with the code (a 403 forgets it); "off"
  POSTs `/unsubscribe` and unsubscribes; "test" POSTs `/test`. `sw.js` shows each push (title,
  body plus "kicks off …" in the phone's time from `kickoff`, `tag` = trade id) and on a tap
  focuses the app and posts `{openTrade}` (`openTradeById` opens the sheet) or opens
  `./?trade=<id>` (`openTradeFromUrl` after the first load, then drops the query). Push can't
  run headless: the smoke test renders every state and opens a trade by id.
- **Scrubbable charts** (owner, 23 Oct; every chart since v52): a wrapper with
  `data-scrub="<id>"` (role slider, focusable, `touch-action: pan-y` so vertical swipes still
  scroll the page); `scrubCharts[id]` = `{n?, readout(i), readoutId, at}` plus how a pointer
  finds a stop: `xs` (nearest by x; `points(i)` place the `.cdot` circles and the `.cursor`
  line follows), `pick(x, y)` (point charts, SVG units) or `rows: true` (the `[data-stop]`
  element nearest the pointer's height; Up/Down step too). Any `[data-stop="i"]` element gets
  `.sel` while stop i is on. Delegated pointer events (`scrubIndex`, `scrubTo`; the readout and
  legend inside a wrapper are ignored): a mouse scrubs on hover, a finger or pen while pressed,
  release keeps the spot; Left/Right/Home/End step when focused. No tooltips: the readout line
  follows. The hit area (`scrubPad`) spans the whole SVG, so a pointer past either end selects
  that end. Charts:
  - line (`xs`): "Profit over time" (`curveChart`, id `cv`; `settledCurve` days carry
    won/lost/void; readout "Sat 18 Oct · +$23.40 to date · that day +$8.20 on 5 trades (3–2)",
    the latest day by default; its $0 origin is a stop too, labelled with the first trade
    opened, `firstOpened`, readout "Thu, Oct 9 · first trade opened · …"), `overlayCurveChart`
    (same id), the running profit (`profitChart`, id `pc`, readout under the chart; Moneyline →
    Model's replay and the classic backtest views), the
    blend's shape (`shape-<code>`, 1-point steps 4–94%, a dot on each of the three curves) and
    model (f)'s shape (`cshape-<code>`) and the backtest's claimed edge vs CLV (`ce-…`);
  - point (`pick`): `reliabilityChart` (`rel-…`, `qrel-<book>`): one stop per bin of chances
    holding every series' point, nearest by x then distance, all series' marks highlighted and
    compared in one readout;
  - row (`rows`): `rangeChart` (per-league ROI/CLV, corner development, the Goals markets
    row, the backtest's CLV bands), `binRowsChart` (bets and live trades), `oddsBandChart`
    (`ob-…`), `edgeBucketsHtml` (`eb-<pfId>`) and the
    Teams players chart (`devChartHtml`, id `dev`, bars as stops).
  Not charts: the match card's 1X2 bar, the Teams table's net bars and the team-total progress
  bar (numbers printed beside them); threshold sweeps are tables.
- **Goals rows in Moneyline** (v66; `marketStudies` adds them to `studies()` from
  `data.markets_research`, `isMarketStudy`, `marketStudyHeadline`, `marketStudyPageHtml`):
  "Goals markets: total goals and each team's goals" (`goals_markets`, verdict "closed", pill
  Closed, in the Archive; the total-goals CLV `rangeChart` `tg`, the league tables folded, each
  team's goals' research with its live part pointing at the next row) and "Team totals (logging
  only)" (`team_totals_log`). Since v85 (lead, 12 Nov: the test was read, no edge, PR #248) a
  `live.result` makes it verdict "closed", pill Closed, in the Archive after Goals markets
  (closed `markets_research.updated`): row "No edge · N model bets", meta "Closed … · never
  traded · logging continues", the model's CLV against FanDuel's close; the page shows
  `teamTotalsResultHtml` (per candidate in `TT_CANDIDATES` its matches, bets at the 2% rule
  and CLV, the model's blend weight c and log-loss gain with ranges, the run and "Logging
  continues"). Without `live.result` (older data) it stays testing in the main list with
  `teamTotalsProgressHtml` (settled of 50 toward the round-13 gate; `teamTotalsLiveHtml` picks).
  Neither row has Result/Why.
  **Moneyline → Model** under All or the Premier League ends with "The model replayed, Premier
  League" (`data.record`: accuracy vs the price, the 12% replay in units, goals + xG vs goals only,
  the running profit folded); other leagues get a one-line note. **Model 12% → Backtest,
  Premier League** folds `E0_dk.json`'s sweep (Model alone and Blend columns, odds caps) and log
  loss (`details.dk-sweep`) under its bets. **Player shots → Backtest**: the classic view, then
  "The strategies compared" (switch `data-recstrat`, tiles for a non-main strategy, the sweep,
  predicted vs actual, the shot model's checks).
- **Research tab** (owner, 8 Nov; v78; `viewResearch`): Research lab's
  `src/soccer_stats/lab/research_overview.json` (every study: id, area, name, when, verdict,
  question, sample, result, doc; `measure`/`value`/`lo`/`hi`/`bets`, a backtest's `roi`/`roi_lo`/
  `roi_hi`, `luck`, a running test's `due`/`due_date`), passed through by `publish.research_overview`
  as `data.json` → `research_overview` (its own try; None when missing or not that shape; display
  only, nothing recomputed; Research updates the file when a verdict changes). The tab: a thesis
  line ("N studies so far. None has beaten Pinnacle's closing price." unless a passed study's CLV
  range sits above 0), the verdict tally (`RS_TALLY`; pills reuse `VERDICT`, which adds `running`,
  `withdrawn` `.pill.v-wd` and `exploratory` `.pill.v-exp`), "Against the closing price" and
  "Return per $1" (`rangeChart` ids `rs-clv` / `rs-roi`, class `rc-stack`: the label over its bar;
  rows best first, a figure without a range drawn as a dot, the strategy search's luck row toned
  neutral (`r.tone`) with "luck (p 0.94)"; readouts name value, range, bets and verdict), the
  cards by area (`rsCard`: left edge coloured by verdict via `data-v`, question, result, sample,
  date or due), and "Still to be read" (the running tests by `due_date`). A card links to its
  Portfolio page (`RS_LINKS` → `researchGo`, `data-rsgo` "portfolio|key|view|source": the in-play
  studies, the strategy search, the line shop, the Lean and Model 12% backtests at Pinnacle's or
  DraftKings' prices, the corners under-60% line, the goals-markets study), only when that page is
  in the build (`rsLink`); otherwise it names its write-up (`doc`). The fixture carries the file
  whole (`make_fixture`), about 1.49 MB in all, 8 Nov.
- **Model vs Market Map** (owner via the lead, 9 Nov; v82): the owner's artifact (reference page
  `docs/reference/model_vs_market_map.html` on branch `claude/fervent-brown-3antck`) ported into
  the Research tab as its own page, linked from the tab's top (`data-mmopen`, `state.mm.open`;
  "‹ Research" goes back, and so does tapping the tab again). Data: Research lab's committed
  `lab/residual_map.json`, passed through by `publish.residual_map` as `data.json` →
  `residual_map` (its own try; None when missing or not `kind: "residual_map"` with `core` and
  `slices`; log "Model vs Market Map: …"). `mmPageHtml`: header chips (leagues, matches and
  outcomes, seasons, the locked season), the xG note (Wayback copies, goals-only seasons from
  `xg_files`, E1–E3 no xG), the map (`mmFlatHtml`: market chance across × model minus market
  down, each square won minus market, toned blue/red/grey by who was right via `mmTone`,
  strength by |z|, thin under `thin_below` faint, ringed when the range clears 0), the switches
  3D | Flat (`data-mmview`; phones open on Flat), Closing | Early price (`data-mmprice`) and
  "Hide groups under 200" (`#mm-thin`), the readout (`mmDescribe`, the artifact's wording) on
  tap, Enter or a drag across the squares (pointer handlers on `.mm-grid`, `touch-action:
  pan-y`); "What stands out" (`mmFindings`), "By factor" (ten chips `data-mmfactor`, `MM_FACTORS`
  order, grid `mmSliceHtml`, readout), "Read with care" (`warning`) and "How this was measured"
  (`note`, run ids). 3D (`mm3dSvg`): no CDN (the artifact's Plotly never loaded for the owner);
  an SVG orthographic projection (`mmProject`, `state.mm.az`/`el`, default −20° / 34° since v83 so
  the depth axis has length) of the same points: floor grid, axes with tick labels and names,
  stems, 95% ranges, heads sized by n, theme colours by class; a drag (one finger on a phone,
  `touch-action: none`) turns it, a tap on a point reads it (`mmPick3d`). Since v83 (lead, 10
  Nov) the scale is fitted to what is drawn at the current turn (`mmFit` over the floor, the
  height axis, the points and their ranges, inside `MM3D`'s margins), so the cloud fills the box;
  the labels are drawn last with a halo (`paint-order: stroke`) and outside the cloud: the
  market's ticks and name under everything, the depth ticks and name end-anchored at the box's right
  edge, level with their places on the floor (never clipped), the height axis at the near corner
  with no tick labels, its name and range ("±N pts at the axis ends") in the box's top-left corner;
  the smoke step checks every label lies inside the SVG's box (`labelsInBox`).
  **The surface** (owner, 10 Nov; v84; the reference page's `surface()`, commit a5e18c4): a
  switch "Surface | Points | Both" (`data-mmshow`, `state.mm.show`, default Surface, only in 3D;
  phones still open on Flat). `mmSurface(core)` (kept per price in a WeakMap, so Closing | Early
  redraws it): grid x 7.5–77.5% by 2.5, y −14 to +14 pts by 1 (`MM_SURF`); at each point every
  group with n > 0 (thin too), w = n·exp(−½((x_c − x)/7)² − ½((y_c − y)/3)²), z = Σw·z/Σw, blank
  under Σw 300; se ≈ √(Σw²·var)/Σw with var from the group's range (width ÷ 3.92, squared), else
  x(1 − x)/n; all in pts. Drawn as SVG quads between four non-blank points, sorted back to front
  with the points by projected depth (re-sorted as it turns), filled on a diverging scale
  symmetric at the sheet's largest |height| (`mmSurfFill`: `color-mix` of `--surf-lo` orange /
  `--surf-mid` / `--surf-hi` teal, light and dark tokens; never the blue/red of who was right),
  a faint mesh outline, lighter in Both; whole-point contours on the floor by marching squares
  (`mmContours`). The height scale stays the points' (`mmZmax(mmShown())`) in every mode. Under
  the chart a key "Happened vs market (pts)" (`mmKeyHtml`), the point legend only when points
  show, and the reference's #surfnote word for word (`MM_SURF_NOTE`). A tap on the sheet (or a
  mouse over it) reads the nearest grid point (`mmSurfAt`, `mmPickSurf`, `state.mm.ssurf`, dot
  `#mm-sdot`; `mmSurfDescribe`: "Market's chance 40% · model minus market +3 pts · happened +0.4
  pts vs the market · 95% range about −0.6 to +1.4 · smoothed from about 5,200 outcomes"); a drag
  still turns it. On the committed map the closing-price sheet runs −2.4 to +3.9 pts, early
  −1.6 to +3.3, higher where the model sat below the market (smoke steps `research-map-surface`,
  `research-map-both`). The fixture's copy is trimmed to what the app reads (`add_residual_map`: no
  empty cells, slice totals, `league_reports`, `model_resid` or `thin`; 4 decimals), and the
  goals-only replay keeps only its bets at the 12% edge it is read at: about 1.47 MB in all, 9 Nov.
- **Anytime goalscorer archived** (owner, 27 Nov; v88; display only): `PF_SHELVED` {goalscorer:
  {since, text}} (`pfShelved`, `shelvedLabel`, `shelvedNote`) takes it off the top level's list
  and puts it behind a link under it like the retired ones (`.pf-archived`: "Archived: Anytime
  goalscorer · Archived Nov 27 · still logs and settles; the priced test is read once on 1 Feb
  2027"); its pill reads "Archived"; its folder and strategy pages (from the link, or the
  Research card `goalscorer_priced`) open with that note (`.pf-archived-note`); `pfCurrent`'s
  fallback and the classic switcher skip it. Ledgers, the paper step and `trades.PORTFOLIOS`
  are unchanged; it still logs and settles.
- **Anytime goalscorer** (owner-approved 9 Nov; v80; `player_goal_paper`): the portfolio shows
  again (`PF_HIDDEN` empty; archived since v88, above). `live.strategies` = `goalscorer` (main line, model B 20%+ over the
  best of nine books, the lead) and `goalscorer_dk` (`variant_of`, DraftKings' price only, right
  after it); their trades are the portfolio's own `trades` (`isGoal`: `bet_type` "goalscorer";
  `isGoalStrat`: rule `goalscorer_b`); selection `state.pfStratGoal`. Live paper only, with the
  competition filter; rows say `GOAL_JUDGED` ("Judged once on 1 Feb 2027 (test §16)") in place
  of a backtest line, and the folder note and the page's box link to the Research card
  `goalscorer_priced` (`data-rscard`: opens Research, marks the card `.rs-focus`; the card's
  `RS_LINKS` entry opens the main line). Trade rows: "<player> to score", team · match, the
  book's odds (American and decimal) "at <book>", B's chance (`p_B`) and edge, CLV best-to-best
  (`clv_best`; `tradeClv`/`tradeBeat` read `clv_best`/`beat_close`); a void reads "didn't start:
  stake back"; a stale trade carries "Data up to 30 Sep" (`goalChip`, `features_through`,
  `goalDay` "31 Oct" from a fixed month list) and the page says "Understat is down, so these
  chances use player data only up to <date>." (`goalStaleHtml`, the latest stale date, with the
  section's `features_note` folded). `goalJudgedHtml`: mean CLV best-to-best and against the same
  book's close over the shown settled trades, "Not judged here", and on DraftKings' line the
  `compare` table. "Where the price was" counts trades per book (`goalBooksHtml`). Overlay
  "Best of nine books" / "DraftKings only", marker "track set". Kelly as everywhere (on B's
  chance). Sheet: `GOAL_FIELDS` (player and team, book, B's chance, break-even, edge, player data
  up to, best and same-book closes, both CLVs, status with `void_reason`, his goals, result
  source, the Understat `result_check`).
- **Corner Blend Lean and corner line shop** (owner, 24 Nov; v87; `paper_corner_lean`,
  `paper_corner_shop`): Team corners' `live.strategies` adds `corner_lean` (judged) with
  `corner_lean_dk` (`variant_of`, DraftKings' price, descriptive) and `corner_shop` (2%, judged)
  with `corner_shop_1pct` (`variant_of`, descriptive), in the main list after the under-60% lines
  (`leadOrder` keeps DraftKings under 60% the lead and headline). Trades resolve against
  `live.corner_lean_trades` / `live.corner_shop_trades` (`isCornerLeanStrat` / `isCornerShopStrat`
  by rule; `isCornerLean` / `isCornerShop` / `isCornerTrack` by `bet_type`; `isCornerAny` for
  labels; `strategyLiveSet`, `allTrades`); CLV is `clv_pinnacle` on both lines of both tracks
  (`tradeClv`, `tradeBeat`, `closeWho`). `isShopStrat` = the 1X2 or corner line shop (live paper
  only, `lsJudgedHtml`, `lsCompareHtml`). `lsJudgedLine`/`lsJudgedHtml` read `deadline` ("Judged
  at 300 bets or on 31 May 2027") and an `inconclusive` verdict (`VERDICT_WORD`, `deadlineDay`);
  `lsCompareHtml(..., labels)` names the corner Lean's lines "DraftKings' price" / "Pinnacle
  (judged)".
  - Corner Blend Lean: row meta "Built knowing the development gate found no model signal ·
    judged once at 300 bets or 31 May 2027 · backcast from …" and the judged line; views Live
    paper and Model (no backtest). Live: the judged box, the generic backcast note, "What carried
    each pick" (`cornerLeanDriverHtml`), "The fits" (`cornerLeanFitsHtml`: one wrapped line per
    fit, date, a, b, c, σ, lines and matches; "no picks before the first fit"; the `gate_note`),
    the overlay "Pinnacle (judged)" / "DraftKings' price". Rows: the line and side, the odds "at
    Pinnacle" (or DraftKings), blend `p_bet` and σ, the driver chip, Pinnacle's fair and model
    (f)'s chance, CLV vs Pinnacle's close (DraftKings' line adds its own close's), "no close: the
    line moved" on a `close_missing` trade after kickoff. Model (`cornerLeanModelHtml`): the
    blend's equation with the latest fit's numbers, in words (b under 1 flattens, c ≤ 0 adds
    nothing), the fit leagues and the locked ones, and the fits.
  - Corner line shop: row meta "Counted from <judged_from> · 2%+ over Pinnacle's fair price ·
    best of 4 books"; the chart's marker "counted from here" at `judged_from`; "Counted from …"
    note with the `from_log` entries (counted, never a backcast chip; rows say "opened from the
    logged look"); "Where the price was" (`cornerShopBooksHtml`: the four books' counts and
    "Bovada: recorded, never bet", with `seen_books.bovada_at_threshold`). Rows: gap and book,
    Pinnacle's fair chance.
  - Sheet: `CORNER_TRACK_FIELDS` (strategy, book, entry; the shop's gap, Pinnacle at entry and
    every book's gap, Bovada marked; the Lean's Pinnacle at entry, model (f), blend, break-even,
    σ, driver and fit; closes with `NO_CLOSE_TEXT`, CLV vs Pinnacle's close "(judged)" on the
    judged lines, DraftKings' close on its line, the shop book's own close, the corner count).
  - `RS_LINKS`: `corner_lean_live` and `corner_lineshop` open these pages. Kelly reads
    `p_source` "corner_blend" (`KELLY_CHANCE`).
- The xG banner (`setUpdated`, shown while `data.xg_error` is set; owner via the lead, 9 Nov;
  v81): when the fit still has xG (`xg_coverage` > 0) it reads "Understat (xG) hasn't updated
  since <date>. Ratings use xG up to then and goals for later matches." from `data.xg_through`
  (`build_data`: the last match with xG, a display field); with no xG at all it keeps "xG was
  unavailable at the last update, so ratings use goals only."
- The odds line (`oddsAge`, Matches and Moneyline's notes; v77, lead 7 Nov): "DraftKings odds
  updated N min ago. Refreshed hourly, and every 15 minutes near kickoff." (the policy floor since
  the 28 Oct plan upgrade), or "Paused while the odds credits are at their reserve." when the
  odds source's `error` starts "paused"; the smoke test fails on any "free plan" wording.
- Live trade fields the app reads (Moneyline contract): per trade `close_odds`,
  `close_fetched_at`, `close_minutes_before`, `clv_dk`, `beat_close_dk`; summary `clv_dk`,
  `beat_close_dk`, `close_early`. A close over 60 min before kickoff is "approx."
  (`CLOSE_APPROX_MIN`). Missing fields show "–". Not mirrored from `paper.update_ledger`: the
  3-hour odds freshness gate (the app flags on older odds and shows the odds age).
- Teams: `teams_by_league[code]` with a chip row (`teamsLeagueChips`; "All" shows the Premier
  League); season stats per league from `players_stats_<code>.json`, loaded on demand
  (`state.psBy`; the smoke test fails if a file is fetched twice); no UCL block. The shot model,
  player lines and the player sheet are Premier League only.
- Edge panel: under Lean, "Blend Lean rule" (`leanEdgeRec`); under the fixed test `fixedEdgePanel`
  with the learned finding folded; the learned-level machinery (`edgeRule`, `edgeInfo`,
  `edgeBucketsHtml`, `edgeChartSource`, `noEdgeText`) still serves `edge_threshold` data
  (`by_bucket[{edge_lo, edge_hi, n, implied, model, realized, realized_lo, realized_hi, roi, roi_lo,
  roi_hi}]`; null `min_edge` shows its `note`).
- Test data: `tests/fixtures/web/` (all JSON files together under 1.75 MB: raised 25 Nov for the
  two corner tracks rather than trim live-shaped data; the cap in `tests/test_web_smoke.py` was
  raised from 1 MB to 1.5 MB on 24 Oct for the same reason). Rebuild with
  `uv run python tests/web/make_fixture.py` (synthetic leagues through `publish.build_data`, the real
  ledger and backtests from `origin/data-log` through `paper.run`; fixed `NOW`, reproducible).
  To stay small it trims lists (`LEAN_BETS`, `EDGE12_BETS` 30, `DK_BT_TRADES` 20,
  `PLAYER_BT_TRADES` 25, `SAMPLE_PLAYERS`, and the player sample's appearances from `APPS_FROM`
  2025-07-01, 9 Nov); `add_models` rebuilds `portfolio.models` once every
  block is in (the synthetic leagues' fits via `publish.safe_fit_info`, data-log's real
  `match_blends.json` for the blend's numbers) and gives the corners live section a synthetic
  `quote_calibration` (the fixture logs no quotes); synthetic blocks (`add_lean_strategy`, `add_corners`,
  `add_champions_league`, `STARTED_OPEN`, `add_second_league`, `add_goalscorer`: ten synthetic
  goalscorer trades through `player_goal_paper._new_trade`, `close_fields` and `settle_fields`,
  won, lost, a non-starter void, open, three stale, one backcast; `GOALSCORER_TRADES`, the track
  moved back to 14 Sep / 27 Sep like the line shop's; `add_corner_tracks`, 25 Nov: the corner
  Blend Lean's and corner line shop's trades through `paper_corner_lean.new_trade` /
  `paper_corner_shop.new_trade`, `CORNER_LEAN_TRADES` (won, lost, open, a backcast pick, a
  no-close trade, DraftKings' line) with one stored fit `CORNER_LEAN_FIT`, `CORNER_SHOP_TRADES`
  (won, lost, open, a `from_log` entry, a no-close trade, the 1% line), the shop's count from
  20 Sep) cover states the real data lacks; about 1.58 MB in all, 25 Nov.
- Fixture refresh (lead, 12 Nov): rebuilt from that day's data-log with no step needing new
  data. The ~40 Moneyline failures seen on a rebuild during v85 were one step's knock-on: a
  check that stops mid-way leaves the page elsewhere, so every later step that clicks fails.
  Counts that follow the app's own lists are read from the page (Moneyline's "N archived" from
  the Archive list), not written into the step; states the real ledgers lack stay synthetic
  (the `add_*` blocks). After a step fails, fix the first failure and rerun before reading the rest.
- Smoke test (its `closeSheet` is a no-op when no sheet is open): `node tests/web/smoke.mjs [--shots DIR]` visits every tab, view and sheet at 390px
  light and dark and at 1280px; fails on console errors, horizontal scroll, or "undefined", "NaN"
  or "${" in the text. `tests/test_web_smoke.py` runs it under pytest (skips without node or
  Chromium at `/opt/pw-browsers/chromium` or `CHROMIUM`).

## Agent team (`.claude/agents/`)

| Agent | Owns |
| --- | --- |
| `ui-designer` | `web/*` and the display fields in `publish.py`. Screenshot-tests at 390px, light and dark. |
| `player-props` | Every player market (shots, on target, anytime goalscorer, assists, cards): models, backtests, calibration, live player lines and new player ideas (`player_*.py`, `factors.py`, `models/player_counts.py`, `players.yml`). Formerly `player-shots`. |
| `moneyline` | The match model and match bets (`models/dixon_coles.py`, `backtest.py`, `odds*.py`, match parts of `trades.py` and `paper.py`, `backfill.yml`). |
| `corners` | Team corners end to end (owner, 8 Nov): model (f), the live Pinnacle and DraftKings corner prices and paper tracks, their shadow filters, corner research (`corners_live.py`, corner parts of `trades.py` and `paper.py`, `edge/corners*.py`, `edge/corner_*.py`, `cup_corners.py`, the corner sections of `docs/totals.md`). |
| `research-lab` | The shared evaluation harness and pass rules (`src/soccer_stats/lab/`, `docs/lab.md`), the machine-learning model bake-off, and signal/market research (`src/soccer_stats/edge/`, `docs/edge.md`, `odds-check.yml`). Proposes; owners build. Formerly `edge-finder`. |
| `lead-reviewer` | Reviews and merges specialist branches, CI, CLAUDE.md, README, `docs/history.md`, the work plan, and credit budgets. |

**Before every task** (every session, every time):
1. `git fetch origin claude/soccer-stats-scaffold`, then read "Current state" in CLAUDE.md from
   `origin/claude/soccer-stats-scaffold` (`git show origin/claude/soccer-stats-scaffold:CLAUDE.md`),
   not from memory or from an old branch.
2. Cut `team/<name>` fresh from the default branch (or merge the default branch into it first).
3. A long-running session re-reads before each new task: its earlier context may be stale.
4. If something in the notes looks wrong, tell the lead rather than acting on an older belief.

Process:
- Specialists work as separate cloud sessions on `team/<name>` (`team/moneyline`,
  `team/research-<topic>`, `team/player-props`, `team/ui`). They push only their branch, never merge,
  never push `data-log` by hand, and open a pull request into `claude/soccer-stats-scaffold`.
- Each PR updates the parts of CLAUDE.md it changes (code map, App, and "Current state" when a
  live fact or verdict changes). Dated round notes go in the PR body and, if worth keeping, in
  `docs/history.md`, not in CLAUDE.md.
- Only the lead sets Odds API credit caps. The default cap is 0.

## Lead handoff

The lead is the cloud session **"Soccer model lead"**, `session_01UShqQuDALoVuRNteQppxqG` (from
4 Nov 2026). Past rounds are in `docs/history.md`.

The first lead (`session_013C98kDhuk4rGAZntMJZxFT`, 5 Oct to 3 Nov) can no longer start: it was
created on a `main` branch that no longer exists (`ref_not_found`, not recoverable), after about
730K tokens of context. Its last act was merging PR #172; nothing was left half done.

**If the lead session dies again** (`get_session` shows a non-recoverable `last_init_error`, or
it no longer answers):
1. Start a new cloud session on `claude/soccer-stats-scaffold` (never `main`; the repo has no
   `main`), title it "Soccer model lead" and have it read this file.
2. `list_triggers`: for every scheduled task whose `persistent_session_id` is the old lead,
   create the same one-shot task in the new session (same time, prompt brought up to date),
   then delete the old one.
3. Start each team session from the new lead with `create_session` (title "Soccer team: <Role>",
   the default branch, `outcome_branch` its `team/<name>`, tags `soccer-team`,
   `soccer-team:<role>`; the prompt names the lead's id and the agent file), so the app nests them
   under the lead. Move each team's scheduled tasks to its new session (create there, delete the
   old) and retire the old team sessions once their open work is pushed.
4. Update the lead and team ids here and the trigger ids under "Scheduled checks", and open a PR.
5. Check that nothing was left open: `list_pull_requests` (open), the latest `publish.yml`,
   `closes.yml` and `inplay.yml` runs, and the old lead's last `post_turn_summary`.

Keep the lead's context small: read CLAUDE.md's "Current state" rather than old transcripts,
delegate long reads to subagents, and start a fresh lead session (steps above) when the context
nears its limit rather than letting it run on.

**Team sessions** (message with claude-code-remote `send_message`, check with `get_session`). Since
5 Nov they are created by the lead session (`create_session`), so the app lists them under it, as
the baseball team does. The first team sessions (created by the first lead) were retired then.


| Session title | Session id | Branch |
| --- | --- | --- |
| Soccer team: Moneyline | session_01UShqQynmnE1egcCsoeQvyq | team/moneyline |
| Soccer team: Research lab | session_01UShqQxNjtyWw56v1yofbNb | team/research |
| Soccer team: Player props | session_01UShqQw8MRfRzHSg5BG6g26 | team/player-props |
| Soccer team: UI Design | session_01UShqQxkd2gvZrLN27etJEA | team/ui |
| Soccer team: Model evaluation and tuning | session_01UShqQvgsVwKSXpXgieEppK | team/model-eval (LASSO: team/research-lasso) |
| Soccer team: Corners | session_01UShqQu7dU5SjysFPPXbUgM | team/corners |

Model evaluation and tuning (owner, 8 Nov; created as "Research lab 2", renamed the same day) runs
the `research-lab` role for one remit: evaluation metrics and tuning for every model, live and past
(match model, blend, cup model, corners model (f), goalscorer B, the goals distributions, the
retired shots model and the bake-off candidates). Three stages: method selection (is the method
right for the target, data type and size), performance evaluation (one out-of-sample scorecard
per model beside the market's price: AUC, log loss, Brier, calibration, a confusion matrix at each
strategy's threshold, RMSE/MAE and interval coverage for counts; `lab/model_scorecard.json`) and
tuning (bias vs variance, ceiling analysis, a grid search on never-tuned settings, LASSO on the
market residual). Development data 2019/20–2023/24 only; 2024/25 stays locked for one judged read
that needs the owner's approval. Research lab keeps signal and market research, study
pre-registrations and the research overview.

**Process:**
- The lead reviews each PR (diff, CI on the PR, local checks), leaves a review comment (GitHub
  won't take a formal self-approval: all sessions post as the owner) and merges ONLY through the
  GitHub API (`merge_pull_request`, method `merge`). A local merge pushed to the base shows the PR
  as Closed instead of Merged.
- After merging, run `players.yml` / `backfill.yml` (0-credit inputs) if backtests changed, then
  `publish.yml`. Keep "Current state" and the work plan's "Status and next steps" current.

**Owner preferences:**
- Plain English, no branch names in parentheses in session titles or summaries.
- Session titles follow "Soccer team: <Role>", like the baseball team.
- One shared Odds API key, upgraded 28 Oct to ~5M credits a month (owner: "don't skimp on
  data"). Baseball usage is small in its post-season, which ends late October.
- Credit caps are still set by the lead (0 by default in code), but data spend is now approved
  generously: estimate first, pre-register any research purchase, keep the 3,000 reserve.

**Open threads:**
- Player shots are parked (owner, 9 Oct): no new work or spend; the free display and weekly
  model keep running. A ≤20-credit check for any book offering unders may run every few
  months, only when the lead asks.
- Name watch: check each publish log's "Duplicate fixtures" and "odds events unmatched" lines; a
  promoted or relegated club needs its spelling checked (`odds-check.yml` `task=markets` /
  `task=espn` with `leagues=…`, free).

## Conventions

- A new strategy or track is backcast from 14 Oct on logged prices (descriptive), and judged only
  from its `defined_at` (owner, 28 Oct; `backcast.py`).
- Workflows run on `ubuntu-24.04` (pinned 24 Oct: `ubuntu-latest` moved to 26.04 with Python 3.14,
  where argparse rejects a bare `%` in a help string and Playwright 1.56.1 can't install Chromium;
  publish failed until the pin). Write `%%` for a percent sign in any argparse `help=`;
  `tests/test_cli_help.py` expands every help string.
- Checks before every push: `uv run ruff format src tests && uv run ruff check src tests && uv run
  pytest -q` (CI runs the same; `.venv/bin/pytest` if `uv` isn't on the path). JS: `node --check
  web/app.js`, and after web changes `node tests/web/smoke.mjs` (regenerate the fixture first if
  `data.json`'s shape changed).
- No look-ahead anywhere: features, refits, calibration, filters and settlement use only earlier
  kickoffs. Tests check this.
- Results out of sample, with bet counts and 95% ranges; pre-register before any run; losses
  reported.
- Commit messages: imperative summary, a body explaining why, and the attribution lines the
  session gives.
- App text is plain English for a non-specialist. Money in $ for portfolio views and units for
  the replays. Odds American plus decimal.
- Charts: blue `--pos` and red `--neg`; a readout line instead of tooltips; colour tokens for both
  light and dark themes.
