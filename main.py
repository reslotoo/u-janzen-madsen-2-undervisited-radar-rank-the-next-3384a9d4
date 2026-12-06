#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout (Merisa / @aja-wei).

Reads one JSON snapshot of Roblox game records and writes a ranked shortlist
of at most 10 eligible games (under 25,000 visits) most likely to pass
100,000 visits within the 30 days after the snapshot.

Method (see DOSSIER.md for the full analysis):
  * Each eligible game is described by ~35 features: spike-robust levels,
    log-linear growth slopes over the last 4 / 7 / 14 days shrunk by the
    amount of history available, fit quality, growth ratios, spike and
    consistency statistics, staying power (favorites share, session
    length), age bands, how much of the 100k target is still missing, and
    the week's platform context.
  * A gradient-boosted regression (histogram trees, fitted offline on the
    kit's 12 public practice snapshots) predicts log(future 30-day visits
    + 1) per game. Games are ranked by predicted log-future minus
    log(visits still needed to reach 100,000).
  * A week-type gate classifies the snapshot as viral / normal / quiet /
    no-breakout from the median growth slope of its eligible games (plus
    the drift of established games) and sets the list length to 10 / 5 /
    3 / 0. The length matters as much as the ranking: the score divides
    by max(picks, breakouts), so a 10-long list on a quiet week scores
    ~0.36 even with both picks right, while the right short list scores
    0.61-1.0, and on a no-breakout week only the empty list scores.

Pure stdlib, deterministic (ties broken by game id), ~0.05 s per case.

Usage:
  python3 main.py                        # $MAKEFUN_INPUT_DIR/<id>.in -> $MAKEFUN_OUTPUT_DIR/<id>.out
  python3 main.py input.json output.json # one file -> one file
  python3 main.py input.json            # one file -> stdout
  cat input.json | python3 main.py       # stdin -> stdout
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 100000
ELIGIBLE_MAX = 25000

# ---------------------------------------------------------------- features

FEATURES = [
    "log_med7", "log_med3", "log_last3", "log_mean14", "log_last1",
    "log_level_exmax",
    "slope4", "slope7", "slope14", "slope14_shrunk", "slope14_sq",
    "slope7_r2", "slope14_r2", "resid_sd",
    "grow", "grow_win", "accel", "last_over_med7",
    "log_spike", "recency", "cons",
    "favr", "log_favr", "sess",
    "log_age", "age_gt60", "age_31_60", "new",
    "log_visits", "needcov", "nz", "log_vis_over_sum14",
    "slope_x_favr", "slope_x_sess",
    "drift_est", "med_slope_elig", "slope_pct", "level_pct",
]
NF = len(FEATURES)


def _log(x):
    return math.log(max(x, 1.0))


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _ols_slope(xs):
    """Slope and R^2 of an OLS fit of log(x) against its index (xs nonempty)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 0.0
    ys = [_log(v) for v in xs]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    slope = sxy / sxx if sxx else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    sd = math.sqrt(ss_res / max(n - 2, 1)) if n > 2 else 0.0
    return slope, r2, sd


def _despike(dv):
    """Replace isolated one-day spikes (a day > 3x the series median) by the
    mean of its neighbours, so a single viral day cannot inflate the level
    or the trend."""
    d = list(dv)
    med = _median(d) or 1.0
    for i in range(len(d)):
        if d[i] > 3.0 * max(med, 1.0):
            lo = d[i - 1] if i > 0 else d[i + 1]
            hi = d[i + 1] if i < len(d) - 1 else d[i - 1]
            d[i] = 0.5 * (lo + hi)
    return d


def week_context(games):
    """Platform signals for one snapshot.

    Returns (median log-slope of eligible games, log drift of established
    games' daily totals). A viral week drifts up and grows fast, a normal
    week is flat, a quiet week drifts down, and a week where nothing broke
    out is slower and weaker still.
    """
    elig = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    est = [g for g in games if g.get("visits", 0) >= ELIGIBLE_MAX]

    def med_slope(gs):
        vals = []
        for g in gs:
            dv = g.get("daily_visits") or []
            nz = [v for v in dv if v > 0]
            if len(nz) >= 2:
                vals.append(_ols_slope(nz)[0])
        return _median(vals) if vals else 0.0

    def drift(gs):
        if not gs:
            return 0.0
        tot = [0.0] * 14
        for g in gs:
            dv = g.get("daily_visits") or []
            for i, v in enumerate(dv[:14]):
                tot[i] += v
        first = sum(tot[:7]) / 7.0
        last = sum(tot[7:]) / 7.0
        if first <= 0 or last <= 0:
            return 0.0
        return math.log(last / first)

    return med_slope(elig), drift(est)


def game_features(g, wk):
    """Feature vector for one eligible game. `wk` is (med_slope_elig,
    drift_est) plus the snapshot's slope/level percentile ranks, filled in
    by rank_games()."""
    med_slope_elig, drift_est, slope_pct, level_pct = wk
    dv = list(g.get("daily_visits") or [])
    if not dv:
        dv = [0]
    n = len(dv)
    visits = max(int(g.get("visits", 0)), 0)
    favs = max(int(g.get("favorites", 0)), 0)
    sess = float(g.get("avg_session_min", 0.0) or 0.0)
    age = max(int(g.get("days_since_release", 1)), 1)

    nz_list = [v for v in dv if v > 0]
    nz = len(nz_list)
    d2 = _despike(dv)
    # Active history: from the first non-zero day on (pre-release zeros
    # carry no information about the game's trajectory).
    first_nz = next((i for i, v in enumerate(dv) if v > 0), n - 1)
    act = d2[first_nz:]

    med7 = _median(dv[-7:])
    med3 = _median(dv[-3:])
    last3 = sum(dv[-3:]) / min(3, n)
    last1 = dv[-1]
    mean14 = sum(dv) / n
    # Level excluding the single biggest day (spike-robust).
    tail7 = sorted(dv[-7:])
    level_exmax = _median(tail7[:-1]) if len(tail7) >= 2 else med7

    s4, _, _ = _ols_slope(act[-4:])
    s7, r2_7, _ = _ols_slope(act[-7:])
    s14, r2_14, resid_sd = _ols_slope(act)
    # A slope from 2-3 points is mostly noise: shrink it toward zero.
    shrink = nz / (nz + 3.0) if nz else 0.0
    s14s = s14 * shrink

    first3 = sum(dv[:3]) / min(3, n)
    first7 = sum(dv[:7]) / min(7, n)
    grow = last3 / max(first3, 1.0)
    grow_win = (sum(dv[-7:]) / min(7, n)) / max(first7, 1.0)
    accel = s7 - s14
    last_over_med7 = last1 / max(med7, 1.0)

    med_all = _median(dv) or 1.0
    mx = max(dv)
    log_spike = _log(mx / max(med_all, 1.0))
    imax = dv.index(mx)
    recency = float(n - 1 - imax)
    # Consistency: share of day-to-day rises over the active history.
    rises = sum(1 for a, b in zip(act, act[1:]) if b > a)
    cons = rises / max(len(act) - 1, 1)

    favr = favs / max(visits, 1)
    log_favr = _log(favr + 0.005) if favr > 0 else _log(0.005)
    need = TARGET - visits
    needcov = _log(max(med7, 1.0) * 30.0 / max(need, 1))

    feats = {
        "log_med7": _log(med7),
        "log_med3": _log(med3),
        "log_last3": _log(last3),
        "log_mean14": _log(mean14),
        "log_last1": _log(last1),
        "log_level_exmax": _log(level_exmax),
        "slope4": s4,
        "slope7": s7,
        "slope14": s14,
        "slope14_shrunk": s14s,
        "slope14_sq": s14 * s14,
        "slope7_r2": r2_7,
        "slope14_r2": r2_14,
        "resid_sd": resid_sd,
        "grow": _log(grow),
        "grow_win": _log(grow_win),
        "accel": accel,
        "last_over_med7": _log(last_over_med7),
        "log_spike": log_spike,
        "recency": recency,
        "cons": cons,
        "favr": min(favr, 0.15),
        "log_favr": log_favr,
        "sess": min(sess, 40.0) / 40.0,
        "log_age": _log(age),
        "age_gt60": 1.0 if age > 60 else 0.0,
        "age_31_60": 1.0 if 31 <= age <= 60 else 0.0,
        "new": 1.0 if nz <= 3 else 0.0,
        "log_visits": _log(visits),
        "needcov": needcov,
        "nz": _log(nz),
        "log_vis_over_sum14": _log(visits / max(sum(dv), 1)),
        "slope_x_favr": s14 * min(favr, 0.15) * 10.0,
        "slope_x_sess": s14 * min(sess, 40.0) / 40.0,
        "drift_est": drift_est,
        "med_slope_elig": med_slope_elig,
        "slope_pct": slope_pct,
        "level_pct": level_pct,
    }
    return [feats[name] for name in FEATURES]


# ------------------------------------------------------------------- model

def _load_weights():
    path = os.path.join(HERE, "weights.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _bin_index(edges, value):
    """Bin of `value` under the stored quantile edges (binary search)."""
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if value <= edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1 if lo > 0 else 0


def _tree_value(tree, bins):
    node = tree
    while node[0] == "node":
        _, feat, cut, left, right = node
        node = left if bins[feat] <= cut else right
    return node[1]


def predict(weights, feat_rows):
    base = weights["baseline"]
    edges = weights["edges"]
    trees = weights["trees"]
    lr = weights["lr"]
    out = []
    for row in feat_rows:
        bins = [_bin_index(edges[j], row[j]) for j in range(NF)]
        pred = base
        for tree in trees:
            pred += lr * _tree_value(tree, bins)
        out.append(pred)
    return out


# -------------------------------------------------------------------- gate

def list_length(med_slope_elig, drift_est):
    """Week-type gate -> how many games to list.

    Thresholds fitted on the 12 practice weeks with a safety margin; the
    ambiguous middle zone takes the normal length 5, which still passes on
    quiet weeks while catching normal ones.
    """
    if med_slope_elig < -0.012 and drift_est < 0.0:
        return 0  # no-breakout week: only the empty list scores
    if med_slope_elig >= 0.020:
        return 10  # viral week: 11-18 breakouts
    if med_slope_elig >= -0.002:
        return 5  # normal week: 4-8 breakouts
    return 3  # quiet week: 2-4 breakouts


def rank_games(snapshot):
    games = snapshot.get("games", [])
    med_slope_elig, drift_est = week_context(games)
    elig = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    if not elig:
        return []

    # Percentile ranks of each game's slope and level within this snapshot.
    slopes = []
    levels = []
    for g in elig:
        dv = g.get("daily_visits") or []
        nz = [v for v in dv if v > 0]
        slopes.append(_ols_slope(nz)[0] if len(nz) >= 2 else 0.0)
        levels.append(_median(dv[-7:]))
    s_sorted = sorted(slopes)
    l_sorted = sorted(levels)

    def pct(sorted_vals, v):
        if not sorted_vals:
            return 0.5
        i = 0
        for x in sorted_vals:
            if x <= v:
                i += 1
            else:
                break
        return i / len(sorted_vals)

    rows = []
    for g, s, lv in zip(elig, slopes, levels):
        wk = (med_slope_elig, drift_est, pct(s_sorted, s), pct(l_sorted, lv))
        rows.append(game_features(g, wk))

    weights = _load_weights()
    preds = predict(weights, rows)

    scored = []
    for g, pred in zip(elig, preds):
        need = TARGET - max(int(g.get("visits", 0)), 0)
        key = pred - _log(need)
        scored.append((key, str(g["id"])))
    # Highest predicted log-future relative to what is still needed first;
    # ties broken by game id so the output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))

    k = list_length(med_slope_elig, drift_est)
    return [gid for _, gid in scored[:k]]


# ---------------------------------------------------------------------- io

def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_games(snapshot)
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    if len(argv) == 2:
        with open(argv[1], "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        sys.stdout.write(json.dumps({"ranked": rank_games(snapshot)}) + "\n")
        return 0

    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        case_id = ins[0][:-3]
        with open(os.path.join(in_dir, ins[0]), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_games(snapshot)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    # No mounted input: read a snapshot from stdin, write to stdout.
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_games(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
