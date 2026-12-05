#!/usr/bin/env python3
"""Undervisited Radar forecaster.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out.

Model: a ridge regression (fitted offline on the 12 public practice
snapshots, leave-one-snapshot-out validated) predicts log visits over the
next 30 days from robust features of the 14-day series (recent level,
shrunk Theil-Sen slope, recent growth, spike/fade indicators), age,
favorites and session length (staying power), and the platform drift
estimated from established games.  A game's breakout probability is the
normal tail probability that its next-30-days visits reach the amount it
needs to pass 100,000.  Games are ranked by that probability.  How many
to list is chosen to maximise the expected chance of clearing the score
bars, averaging over the week kinds (nothing / quiet / normal / viral)
with posterior weights from the platform drift: a week where nothing
broke out drifts down hard and is answered with an empty list, a viral
week gets ten picks, and in between the marginal pick must be worth the
dilution it causes if it is wrong.
"""
import glob
import json
import math
import os
import statistics
import sys

# Ridge coefficients in raw feature space (see features() for the order),
# fitted on the practice snapshots; SIGMA is the residual sd of log
# next-30-days visits.
INTERCEPT = 7.2463
SIGMA = 0.609
COEF = [
    -0.3572,  # logneed
    0.3701,   # loglevel
    4.8902,   # slope
    0.8650,   # rec
    -1.0426,  # fav
    0.0763,   # logsess
    -0.2221,  # logage
    0.6620,   # age1
    -0.0392,  # age3
    -0.1320,  # age7
    0.0687,   # spike
    -0.5483,  # spike_hinge
    -0.0473,  # decline
    4.7869,   # drift
    0.1262,   # visfrac
    1.0326,   # lastratio
    0.4877,   # trimratio
    -0.7376,  # vol
    -0.6751,  # maxshare
    0.5241,   # recentshare
    -0.1404,  # pre_ratio
    -0.3388,  # accel
    0.1855,   # favcount
    1.4430,   # slope_fav
    1.3019,   # slope_sess
    -0.0896,  # age3_level
    0.1074,   # age3_fav
    0.2243,   # age3_sess
    0.1943,   # age1_fav
    0.2837,   # age1_sess
    1.5274,   # drift_slope
    0.0432,   # fav_sess
    -0.0274,  # need_fav
    0.7856,   # slope2
    0.1103,   # age3_slope
]


def med(xs):
    return statistics.median(xs) if xs else 0.0


def platform_drift(games):
    """Median per-day log growth of established games, last 7 vs first 7."""
    vals = []
    for g in games:
        d = g.get("daily_visits") or []
        if g.get("visits", 0) >= 25000 and len(d) >= 14:
            a, b = sum(d[:7]), sum(d[7:])
            if a > 0:
                vals.append(math.log((b + 1) / (a + 1)) / 7)
    return med(vals)


def features(g, drift):
    d = [float(x) for x in (g.get("daily_visits") or [0])]
    age = int(g.get("days_since_release") or 1)
    vis = float(g.get("visits") or 0)
    live = d[-age:] if 0 < age < len(d) else d[:]
    if not live:
        live = [0.0]
    level = max(med(live[-3:]), 1.0)
    need = max(100000 - vis, 1) / 30.0
    pts = [(i, math.log(v + 5)) for i, v in enumerate(live)]
    slopes = [(pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
              for i in range(len(pts)) for j in range(i + 1, len(pts))]
    slope_raw = max(-0.3, min(0.3, med(slopes))) if slopes else 0.0
    # A slope from two or three days is mostly noise; shrink it.
    slope = slope_raw * min(1.0, max(len(live) - 1, 0) / 7.0)
    if len(live) >= 6:
        rec = max(-0.4, min(0.4, math.log((med(live[-3:]) + 5) /
                                          (med(live[-6:-3]) + 5)) / 3))
    else:
        rec = 0.0
    fav = min(float(g.get("favorites") or 0) / max(vis, 1), 0.13)
    sess = min(float(g.get("avg_session_min") or 0), 35.0)
    logsess = math.log(max(sess, 0.1))
    peak = max(live)
    base = med(d[:-3]) if len(d) > 3 else med(d)
    spike = math.log1p(max(d[-3:]) / (base + 10)) if age > 14 else 0.0
    last7 = live[-7:]
    trim = ((sum(last7) - max(last7)) / max(len(last7) - 1, 1)
            if len(last7) > 1 else last7[0])
    diffs = [math.log(live[i] + 5) - math.log(live[i - 1] + 5)
             for i in range(1, len(live))]
    vol = min(statistics.pstdev(diffs), 1.0) if len(diffs) > 1 else 0.0
    if age > len(d):
        # Visits before the window, per day, vs the current level: a big
        # ratio means a faded launch or an old spike.
        pre_avg = max(vis - sum(d), 0.0) / (age - len(d))
        pre_ratio = max(-2.0, min(3.0, math.log((pre_avg + 5) / (level + 5))))
    else:
        pre_ratio = 0.0
    loglevel = math.log(level)
    logneed = math.log(need / level)
    age1 = 1.0 if age == 1 else 0.0
    age3 = 1.0 if age <= 3 else 0.0
    return [
        logneed,
        loglevel,
        slope,
        rec,
        fav,
        logsess,
        math.log(max(age, 1)),
        age1,
        age3,
        1.0 if age <= 7 else 0.0,
        spike,
        max(0.0, spike - 1.7),
        math.log((level + 5) / (peak + 5)),
        drift,
        vis / 25000,
        max(-1.0, min(1.0, math.log((live[-1] + 5) / (level + 5)))),
        math.log((trim + 5) / (level + 5)),
        vol,
        peak / max(sum(live), 1),
        sum(live[-3:]) / max(sum(live), 1),
        pre_ratio,
        rec - slope,
        math.log1p(float(g.get("favorites") or 0)),
        slope * (fav - 0.05) * 20,
        slope * (logsess - 2.5),
        age3 * (loglevel - 6),
        age3 * (fav - 0.05) * 20,
        age3 * (logsess - 2.5),
        age1 * (fav - 0.05) * 20,
        age1 * (logsess - 2.5),
        drift * 30 * slope,
        (fav - 0.05) * 20 * (logsess - 2.5),
        logneed * (fav - 0.05) * 10,
        slope * abs(slope) * 10,
        age3 * slope_raw,
    ]


def breakout_prob(g, drift):
    pred = INTERCEPT + sum(c * x for c, x in zip(COEF, features(g, drift)))
    need_total = max(100000 - float(g.get("visits") or 0), 1)
    z = (pred - math.log(need_total)) / SIGMA
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# Week kinds: (drift centre, prior share of hidden weeks, breakout range).
WEEK_KINDS = [
    (-0.022, 2 / 17, (0, 0)),     # nothing broke out
    (-0.009, 6 / 17, (2, 4)),     # quiet
    (0.0015, 3 / 17, (4, 8)),     # normal
    (0.028, 6 / 17, (11, 18)),    # viral
]
RANK_WEIGHT = [1 / math.log2(i + 2) for i in range(10)]


def pass_value(probs, breakout_range, k):
    """Expected share of the 0.2/0.4/0.6 bars cleared by listing k games,
    given breakout probabilities (best first) and that the week's total
    breakout count lies in breakout_range."""
    lo, hi = breakout_range
    if hi == 0:
        return 1.0 if k == 0 else 0.0
    # Distribution of breakouts among the games not listed.
    dist = [1.0]
    for p in probs[k:]:
        nxt = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            nxt[i] += v * (1 - p)
            nxt[i + 1] += v * p
        dist = nxt[:25]
    total = 0.0
    value = 0.0
    for mask in range(1 << k):
        prob = 1.0
        hits = 0
        earned = 0.0
        for i in range(k):
            if mask >> i & 1:
                prob *= probs[i]
                hits += 1
                earned += RANK_WEIGHT[i]
            else:
                prob *= 1 - probs[i]
        for rest, p_rest in enumerate(dist):
            breakouts = hits + rest
            if not lo <= breakouts <= hi:
                continue
            weight = prob * p_rest
            total += weight
            if k:
                denom = sum(RANK_WEIGHT[:max(k, min(breakouts, 10))])
                score = earned / denom
                value += weight * sum(score >= bar
                                      for bar in (0.2, 0.4, 0.6)) / 3
    return value / total if total > 0 else 0.0


def choose_k(probs, drift):
    """List length with the best expected bar-clearing value, averaging
    over week kinds weighted by how well the drift matches each kind."""
    weights = []
    for centre, prior, _ in WEEK_KINDS:
        weights.append(prior * math.exp(-0.5 * ((drift - centre) / 0.004) ** 2))
    norm = sum(weights) or 1.0
    weights = [w / norm for w in weights]
    best_k, best_value = 0, -1.0
    for k in range(11):
        value = sum(w * pass_value(probs, kind_range, k)
                    for w, (_, _, kind_range) in zip(weights, WEEK_KINDS))
        if value > best_value:
            best_k, best_value = k, value
    return best_k


def ranked_picks(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if float(g.get("visits") or 0) < 25000 and isinstance(g.get("id"), str):
            scored.append((breakout_prob(g, drift), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if len(games) < 20:
        # The brief's tiny example: name the single likeliest game.
        return [scored[0][1]] if scored and scored[0][0] > 0.02 else []
    k = choose_k([p for p, _ in scored], drift)
    return [gid for _, gid in scored[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        inputs = sorted(glob.glob("/input/*.in"))
        in_path = inputs[0] if inputs else "/input/input.in"
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")
    picks = []
    try:
        with open(in_path, "rb") as f:
            snapshot = json.loads(f.read().decode("utf-8-sig"))
        picks = ranked_picks(snapshot)
    except Exception:
        picks = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
