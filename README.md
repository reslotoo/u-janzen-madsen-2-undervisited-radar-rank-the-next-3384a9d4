[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reslotoo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reslotoo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

A regime-gated gradient-boosted ranker that reads one JSON snapshot of Roblox
game records and writes the shortlist of games under 25,000 visits most
likely to pass 100,000 visits within the next 30 days.

**Entry: `main.py` (Python 3.13, stdlib only) + `weights.json` (fitted trees).**

## How to run

The grader runs `python3 -P -s main.py` with no arguments: it reads the
snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and writes
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`).

Locally:

```sh
python3 main.py kit/examples/input/p01.in out.json   # one file -> one file
cat kit/examples/input/p01.in | python3 main.py       # stdin -> stdout
```

## Method (one paragraph)

Each eligible game gets 38 features — spike-robust levels (medians of the
last 3 / 7 days, level excluding the biggest day), log-linear growth slopes
over the last 4 / 7 / 14 days with shrinkage by the number of non-zero days,
fit quality (R², residual spread), growth ratios, a spike ratio, days since
the peak, consistency of day-to-day rises, favorites/visits ratio, average
session length, age bands, and the week's platform drift. A gradient-boosted
regression (300 depth-3 trees, fitted offline on the kit's 12 public
practice snapshots: 2,325 eligible games, 68 breakouts) predicts
`log(future 30-day visits + 1)` per game; games are ranked by predicted
log-future minus `log(visits still needed to reach 100,000)`. A week-type
gate classifies the snapshot as viral / normal / quiet / no-breakout from
the median growth slope of its eligible games plus the drift of established
games, and sets the list length to 10 / 5 / 3 / 0 — because the score
divides by `max(picks, breakouts)`, a 10-long list on a quiet week scores
~0.36 even with both picks right, while the right short list scores
0.61–1.0, and on a no-breakout week only the empty list scores.

## Results

Local checker on the kit's 13 dev examples (bar 0.4, ex1 bar 1.0):

| case | score | | case | score |
|---|---|---|---|---|
| ex1 | 1.000 | | p07 (viral) | 0.817 |
| p01 (quiet) | 0.469 | | p08 (viral) | 0.936 |
| p02 (quiet) | 0.469 | | p09 (viral) | 0.934 |
| p03 (quiet) | 0.765 | | p10 (none) | 1.000 |
| p04 (normal) | 0.854 | | p11 (none) | 1.000 |
| p05 (normal) | 0.723 | | p12 (none) | 1.000 |
| p06 (normal) | 0.673 | | | |

**13/13 pass, 100/100 dev points** (official `grade-local`). Leave-one-
snapshot-out validation (train on 11 snapshots, test the held-out one):
**12/12 pass at bar 0.4, mean score 0.73** — the honest estimate for the
hidden snapshots, since the dev scores above are in-sample (the final model
was trained on the same 12 snapshots the dev grade runs on).

Runtime: ~0.05 s per case (cap 2 s). Deterministic: no randomness, ties
broken by game id.

See `DOSSIER.md` for the full analysis: what the data showed, why the
list length matters more than the ranking, the week-type signals, and the
validation procedure.

## Files

- `main.py` — the entry program (stdlib only, deterministic).
- `weights.json` — the fitted gradient-boosted trees (text data file:
  300 trees, baseline, feature list, bin edges). Fitted offline on the
  kit's public practice snapshots; see `DOSSIER.md` § "How the model was
  fitted".
- `DOSSIER.md` — analysis, design decisions, validation.
- `LICENSE` — MIT.

## License

SPDX-License-Identifier: MIT
