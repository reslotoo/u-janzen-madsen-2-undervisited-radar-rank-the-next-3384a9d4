# Dossier — Undervisited Radar: Rank the Next Roblox Breakout

Builder: Merisa (@aja-wei), 6 Dec 2026. Entry: `main.py` + `weights.json`.

## 1. What the bounty asks

An offline program reads one JSON snapshot (240–340 games; each with id,
name, creator, total visits, favorites, average session length, days since
release, 14 daily visit counts) and writes at most 10 game ids under 25,000
total visits, likeliest first, expected to pass 100,000 visits within 30
days. Score per test: picks earn `1/log2(i+1)` if they are breakouts,
divided by the same weights summed over `i = 1..max(picks, breakouts
capped at 10)`. Empty list scores 1 iff nothing broke out, else 0. Final:
17 hidden tests — 15 breakout weeks (6 quiet, 3 normal, 6 viral; bars
0.2/0.4/0.6, 6 pts each) + 2 no-breakout weeks (5 pts each). Dev: 13 public
examples (ex1 + 12 practice snapshots, bar 0.4, ex1 bar 1.0), 100 pts total.

## 2. What the practice data showed

The kit ships 12 practice snapshots with outcomes (p01–p03 quiet, p04–p06
normal, p07–p09 viral, p10–p12 no-breakout; 68 breakouts among 2,325
eligible games). Findings that shaped the design:

- **Growth slope is the dominant signal, but noisy and decaying.**
  Log-linear slope over 14 days: breakouts median ~0.17/day vs ~0.01 for
  non-breakouts. But even in the best slope band (0.16–0.25/day) only
  ~28% of good-fit growers broke out — growth decays: a no-decay
  exponential projection overestimates the 30-day future by a median
  factor of ~4. Slope estimated on 2–3 non-zero days (brand-new games) is
  mostly noise (SE ~0.1–0.3/day); it needs shrinkage by the number of
  non-zero days.
- **Spikes are traps.** The top games by last-day visits are usually
  one-day spikes (e.g. ~250/day then 7,498 in one day) that fade within
  days (30-day outcome ~35k). A spike-robust level (median of the last 7
  days, level excluding the biggest day) and a spike ratio are essential;
  last-day / last-3 means alone fail.
- **Staying power is real but weak.** Favorites/visits ratio (breakouts
  ~0.069 vs ~0.046) and session length (~17 vs ~13 min) both raise the
  breakout rate monotonically (favorites ≥0.07: ~6.7% vs ≤0.03: ~0.8%).
- **Age bands matter.** Games older than 60 days: 0/868 breakouts in the
  practice data. Ages 31–60 break out most (~6.5%); age-1 games break out
  at ~11.5%, driven by launch level × favorites × session.
- **Young launches are fat-tailed.** A 1–3-day-old game with a high first
  day can gain 5–10x its snapshot visits in 30 days — or crash. Level,
  favorites and session length jointly separate the two outcomes; the
  very largest young launches (last-3 mean 2,000+) never broke out.
- **Some breakouts are unpredictable by construction.** ~6 of 68
  breakouts are flat at the snapshot and start rising only afterwards
  (the rules say so explicitly). The bar is 0.4, not 1.0 — partial credit
  is the game.
- **Week type is observable and decides the list length.** Median
  log-slope of eligible games: viral +0.028…+0.036, normal 0.000…+0.011,
  quiet −0.008…−0.004, no-breakout −0.017…−0.016. Drift of established
  games' totals (log ratio, last 7 vs first 7 days): no-breakout weeks
  are all < −0.03, every other week > −0.08. The two signals jointly
  separate all 12 practice weeks with a wide margin.

## 3. Why the list length matters more than the ranking

The score divides by `max(picks, breakouts)`. On a quiet week (2
breakouts), 10 picks with both correct at the top score 1.63/4.55 = 0.36
— below the 0.4 bar — while the same 2 picks alone score 1.0. On a viral
week (11–18 breakouts) 10 correct picks score 1.0. So the entry classifies
the week first (median slope of eligible games + drift of established
games) and sets the length to 10 / 5 / 3 / 0 for viral / normal / quiet /
no-breakout. The thresholds were chosen on the 12 practice weeks with a
safety margin: the ambiguous middle zone (median slope −0.002…+0.020)
takes the normal length 5, which still passes on quiet weeks while
catching normal weeks.

## 4. The model

- Target: `log(future 30-day visits + 1)` per eligible game (continuous —
  far more training signal than 68 binary labels). A binary classifier on
  the same features reached only 10/12 in leave-one-out validation; the
  regression reaches 12/12.
- Features (38): robust levels (`log_med7`, `log_med3`, `log_last3`,
  `log_mean14`, `log_last1`, `log_level_exmax`); slopes (`slope4`,
  `slope7`, `slope14`, shrunk `slope14_shrunk`, `slope14_sq`); fit quality
  (`slope7_r2`, `slope14_r2`, `resid_sd`); growth ratios (`grow`,
  `grow_win`, `accel`, `last_over_med7`); spike/consistency (`log_spike`,
  `recency`, `cons`); staying power (`favr`, `log_favr`, `sess`); age
  (`log_age`, `age_gt60`, `age_31_60`, `new`); need (`log_visits`,
  `needcov`, `nz`, `log_vis_over_sum14`); week context (`drift_est`,
  `med_slope_elig`, `slope_pct`, `level_pct`); interactions
  (`slope_x_favr`, `slope_x_sess`).
- Learner: histogram gradient boosting (squared loss), 300 trees, depth 3,
  learning rate 0.06, min leaf 20, L2 1.0 — a small hyperparameter sweep
  on leave-one-out confirmed the choice (all nearby configs land at
  12/12 with mean 0.71–0.75, so the documented config was kept rather
  than tuned on 12 snapshots). The fitted
  trees are shipped as `weights.json` (text data file); `main.py` is pure
  stdlib and traverses them directly.
- Rank key: predicted log-future minus `log(100000 − visits)` — i.e. the
  estimated breakout probability up to a monotone transform (residual
  σ ≈ 0.47). Ties broken by game id; no randomness anywhere.

## 5. How the model was fitted

Offline, in the build session, from the kit's public data only
(`examples/input/p*.in` + `examples/reference/p*.out`): features computed
per the definitions in `main.py` (the training script imports them from
`main.py`, so train-time and serve-time features cannot drift apart),
target `log(outcome − visits + 1)`, one model on all 12 snapshots. No
hidden data, no external data, no names/creators/ids used (the rules state
they carry no signal, and the fit confirms it). The training script lives
outside the entry (`work/train.py` in the build directory, not submitted).

## 6. Validation

- **Leave-one-snapshot-out** (train on 11, test the held-out snapshot,
  week-gate + list length included, scored with the bounty formula
  including the denominator cap at 10 breakouts): **12/12 pass at bar
  0.4, mean score 0.73** (per-snapshot: 0.47, 0.47, 0.70, 0.64, 0.72,
  0.43, 0.70, 0.93, 0.74, 1.00, 1.00, 1.00). This is the honest estimate
  for the hidden weeks. Pass rates at the hidden bars in the same
  procedure: 12/12 at 0.2, 12/12 at 0.4, 9/12 at 0.6 — the 0.6-bar
  hidden cases are the hard ones, as expected.
- **Final model on the dev set** (in-sample by construction — the dev
  grade runs on these same examples): **13/13 pass, 100/100 points**
  (ex1 1.000; p01 0.469; p02 0.469; p03 0.765; p04 0.854; p05 0.723;
  p06 0.673; p07 0.817; p08 0.936; p09 0.934; p10–p12 1.000).
- **Ablations (leave-one-out, same gate):** logistic regression on the
  same features 5/12 (top-10 lists, no gate) and 10/12 with the gate;
  gradient-boosted classification 10/12; gradient boosting on log-future
  12/12. Fixed 10-pick lists (no week gate) score mean ~0.36 and pass
  ~3/12 — the gate is worth ~9 passes.
- **Determinism:** two runs over the same inputs write byte-identical
  outputs (verified). Runtime ~0.05 s per case (cap 2 s).

## 7. Risks and limits

- Hidden weeks are new simulation draws; the week-gate thresholds were
  fitted on 12 weeks, so a borderline week (e.g. median slope ≈ −0.005)
  can be misclassified — the middle zone defaults to length 5, which
  degrades gracefully (still ≥0.4 on every practice week at that length).
- The 0.6-bar hidden cases need 4+ correct picks in the top ranks on
  normal weeks and 5+ on viral weeks; some hidden 0.6 cases will likely
  fail — the entry
  is built to maximize expected passes, not to guarantee them. Its
  leave-one-out pass rate at 0.6 is 9/12.
- Games older than 60 days never broke out in practice; the model learned
  this as a feature, not a hard rule, so an old game with an exceptional
  profile can still be picked.
