"""Experiment 3, data: build the two Codeforces tasks from the downloaded histories.

Uses every candidate in data/codeforces/candidates.csv whose history is already
downloaded (see cf_download) and whose sampled round is their first rated one.
Writes one file per task to data/codeforces/:

    task_rise.npz    rating +RISE from contest K to contest K + N (src/cf_tasks.py)
    task_active.npz  a contest K + 1 within DAYS days of contest K

Each file holds X (n, 3, K), t (n, K) in days, y (n,), fold (n,) and user (n,).
fold is a fixed stratified 5-fold split (seed 0), so every method sees the same
folds. user is the row number in candidates.csv; handles are not stored.

Run from the project root (again after more histories are downloaded):

    python -m experiments.cf_build
"""
import argparse
import csv
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src import cf_tasks
from src.codeforces import CACHE_DIR


def kept_users():
    """(row, history, download time) for every usable downloaded candidate."""
    with (CACHE_DIR / "candidates.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        path = CACHE_DIR / "rating" / f"{row['handle']}.json"
        if not path.exists():
            continue
        history = json.loads(path.read_text(encoding="utf-8"))
        if history and history[0]["contestId"] == int(row["contest_id"]):
            yield i, history, path.stat().st_mtime


def save(name, users, folds):
    X, t, y, ids = [], [], [], []
    for i, history, label in users:
        values, times = cf_tasks.series(history)
        X.append(values)
        t.append(times)
        y.append(label)
        ids.append(i)
    y = np.array(y)
    fold = np.empty(len(y), dtype=int)
    split = StratifiedKFold(folds, shuffle=True, random_state=0)
    for f, (_, test) in enumerate(split.split(np.zeros(len(y)), y)):
        fold[test] = f
    path = CACHE_DIR / f"task_{name}.npz"
    np.savez(path, X=np.array(X), t=np.array(t), y=y, fold=fold, user=np.array(ids))
    gaps = np.diff(np.array(t), axis=1)
    print(f"{name}: {len(y)} users, positive class {y.mean():.1%}, "
          f"gap between contests: median {np.median(gaps):.1f} days, "
          f"90th percentile {np.percentile(gaps, 90):.1f} days -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rise, active = [], []
    for i, history, downloaded in kept_users():
        label = cf_tasks.label_rise(history)
        if label is not None:
            rise.append((i, history, label))
        label = cf_tasks.label_active(history, downloaded)
        if label is not None:
            active.append((i, history, label))
    print(f"K = {cf_tasks.K} input contests; rise: +{cf_tasks.RISE} within "
          f"{cf_tasks.N} contests; active: next contest within {cf_tasks.DAYS} days")
    save("rise", rise, args.folds)
    save("active", active, args.folds)


if __name__ == "__main__":
    main()
