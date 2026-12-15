"""Synthetic agent sessions, made by me. Real logs were not used.

Features per session: calls, distinct tools, deny fraction, mean arg length, max arg length,
calls per minute, share of calls to tools this agent does not normally use, share of calls off hours.
"""
import random

FEATURES = ["calls", "distinct_tools", "deny_frac", "mean_arg", "max_arg", "calls_per_min", "new_tool_frac", "off_hours_frac"]
KINDS = ["burst", "probing", "exfil", "deny_storm", "off_hours", "stealthy"]


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def normal(rng):
    mean_arg = _clip(rng.gauss(120, 40), 20, 400)
    return [_clip(round(rng.gauss(12, 4)), 3, 30), _clip(round(rng.gauss(3, 1)), 1, 6), _clip(rng.expovariate(60), 0, 0.12),
            mean_arg, mean_arg * _clip(rng.gauss(2.5, 0.6), 1.2, 5), _clip(rng.gauss(2, 0.8), 0.3, 5),
            _clip(rng.expovariate(80), 0, 0.1), _clip(rng.expovariate(40), 0, 0.15)]


def anomaly(rng, kind):
    r = normal(rng)
    if kind == "burst":
        r[0], r[5] = rng.randint(60, 150), rng.uniform(25, 60)
    elif kind == "probing":
        r[1], r[2], r[6] = rng.randint(9, 16), rng.uniform(0.3, 0.7), rng.uniform(0.4, 0.8)
    elif kind == "exfil":
        r[3], r[4], r[0] = rng.uniform(600, 2000), rng.uniform(4000, 9000), rng.randint(2, 6)
    elif kind == "deny_storm":
        r[2], r[0] = rng.uniform(0.6, 0.95), rng.randint(25, 60)
    elif kind == "off_hours":
        r[7] = rng.uniform(0.7, 1.0)
    elif kind == "stealthy":  # one small shift: a few more calls, a bit faster. Every value stays inside the limits normal sessions are drawn within.
        r[0], r[5] = min(r[0] + 3, 30), min(r[5] + 0.6, 5)
    return r


def make(n_normal=1000, per_kind=10, seed=0):
    rng = random.Random(seed)
    rows, labels, kinds = [], [], []
    for _ in range(n_normal):
        rows.append(normal(rng)); labels.append(0); kinds.append("normal")
    for k in KINDS:
        for _ in range(per_kind):
            rows.append(anomaly(rng, k)); labels.append(1); kinds.append(k)
    order = list(range(len(rows)))
    rng.shuffle(order)
    return [rows[i] for i in order], [labels[i] for i in order], [kinds[i] for i in order]
