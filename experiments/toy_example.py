"""Small artificial example for the paper (section "An artificial example").

Part 1 prints, step by step, what every method sees for two short series
that differ only in the order of their values. Part 2 runs the feature
methods on a small synthetic dataset of the same kind (early bump vs. late
bump), clean and with points removed, and writes results/toy_example.csv.

Run: python -m experiments.toy_example
"""
import csv
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import dmd_features, extract, signature_features, summary_stats
from src.missing import drop_points, to_even_grid
from src.signature import add_basepoint, add_time, signature

OUT = Path("results/toy_example.csv")
FRACS = [0.0, 0.3, 0.5, 0.7]
SEEDS = [0, 1, 2]
T = 50


def frac(v):
    """Print a float as a short fraction (the example uses quarters)."""
    return str(Fraction(float(v)).limit_denominator(1000))


def words(d, depth):
    """Names of the signature terms, in the order of `signature`."""
    names = []
    for k in range(1, depth + 1):
        for idx in np.ndindex(*([d] * k)):
            names.append("".join(str(i + 1) for i in idx))
    return names


def part1():
    times = np.linspace(0, 1, 5)
    A = np.array([0.0, 2.0, 1.0, 0.0, 0.0])
    B = np.array([0.0, 0.0, 1.0, 2.0, 0.0])
    print("Part 1: two series at times", [frac(t) for t in times])
    print("  A =", A, " B =", B)
    for name, s in (("A", A), ("B", B)):
        print(f"  summary stats {name}:", np.round(summary_stats(s[:, None]), 4))
    names = words(2, 3)
    sA = signature_features(A[:, None], depth=3, times=times)
    sB = signature_features(B[:, None], depth=3, times=times)
    print("  signature terms (1 = time, 2 = value):")
    for n, a, b in zip(names, sA, sB):
        flag = "" if abs(a - b) < 1e-12 else "   <- differs"
        print(f"    S^{n:<4} A = {frac(a):>8}  B = {frac(b):>8}{flag}")

    # Step by step for A with Chen's identity, depth 2.
    path = add_basepoint(add_time(A[:, None], times))
    print("  path of A with basepoint:", [[frac(v) for v in p] for p in path])
    for j in range(1, len(path)):
        part = signature(path[: j + 1], depth=2)
        print(f"    after segment {j}: increment {[frac(v) for v in path[j] - path[j-1]]}"
              f"  level 1 {[frac(v) for v in part[:2]]}  level 2 {[frac(v) for v in part[2:]]}")

    # Points removed from A: keep indices 0, 1, 4 (one long gap).
    keep = np.array([0, 1, 4])
    tA, vA = times[keep], A[keep]
    s_miss = signature_features(vA[:, None], depth=3, times=tA)
    print("  A with points 2 and 3 removed: times", [frac(t) for t in tA], "values", vA)
    for n, a, m in zip(names, sA, s_miss):
        print(f"    S^{n:<4} full = {frac(a):>8}  missing = {frac(m):>8}")
    gaps = np.diff(keep, prepend=0)
    print("  gaps in original steps (GRU, CfC, LTC input):", gaps)
    print("  Neural CDE increments of [t, x] per segment:",
          [[int(keep[i] - keep[i-1]), vA[i] - vA[i-1]] for i in range(1, 3)],
          " RK4 steps:", [int(np.ceil(g)) for g in gaps[1:]])
    grid = to_even_grid([vA[None, :]], [tA], 5)[0][0]
    print("  DMD input after interpolation back to 5 points:", [frac(v) for v in grid])

    # Even removal of 2 of 5 points: keep 0, 2, 4 -> A and B become equal.
    ve, te = drop_points(np.stack([A[None], B[None]]), 0.4, removal="even")
    print("  even removal keeps times", [frac(t) for t in te[0]], "A ->", ve[0][0], "B ->", ve[1][0])


def make_data(n, rng):
    """n series of length T: one bump, early (class 0) or late (class 1)."""
    t = np.linspace(0, 1, T)
    y = np.arange(n) % 2
    centre = np.where(y == 0, rng.uniform(0.15, 0.40, n), rng.uniform(0.60, 0.85, n))
    height = rng.uniform(1.0, 2.0, n)
    width = rng.uniform(0.05, 0.10, n)
    x = height[:, None] * np.exp(-((t[None] - centre[:, None]) ** 2) / (2 * width[:, None] ** 2))
    x += rng.normal(0, 0.2, x.shape)
    return x[:, None, :], y          # (n, 1 channel, T)


def features(method, values, times):
    if method == "Summary statistics":
        return extract(values, summary_stats)
    if method == "Signature depth 2":
        return extract(values, signature_features, times=times, depth=2)
    if method == "Signature depth 3":
        return extract(values, signature_features, times=times, depth=3)
    return extract(to_even_grid(values, times, T), dmd_features)


def part2():
    methods = ["Summary statistics", "Signature depth 2", "Signature depth 3", "DMD (Koopman)"]
    rows = []
    print("\nPart 2: early vs. late bump, 200 train / 200 test series, T =", T)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        Xtr, ytr = make_data(200, rng)
        Xte, yte = make_data(200, rng)
        for p in FRACS:      # the data differs per seed, so p = 0 is also run per seed
            vtr, ttr = drop_points(Xtr, p, seed=(seed, 0))
            vte, tte = drop_points(Xte, p, seed=(seed, 1))
            for m in methods:
                start = time.perf_counter()
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
                clf.fit(features(m, vtr, ttr), ytr)
                pred = clf.predict(features(m, vte, tte))
                rows.append({"seed": seed, "missing_frac": p, "method": m,
                             "accuracy": accuracy_score(yte, pred),
                             "macro_f1": f1_score(yte, pred, average="macro"),
                             "seconds": time.perf_counter() - start})
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.groupby(["method", "missing_frac"]).accuracy.agg(["mean", "std"]).unstack(1).round(3))
    print("written to", OUT)


if __name__ == "__main__":
    part1()
    part2()
