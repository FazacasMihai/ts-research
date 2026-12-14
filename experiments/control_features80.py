"""Control: the feature methods trained on the same 80% as the networks.

In exp02 the feature methods use the whole training set, while the networks
(exp03) keep 20% aside for validation and train on the other 80%. This
script removes that difference: the points are removed exactly as in exp02 /
exp03 (same seeds), then the same stratified 80% split as exp03 `prepare`
is taken, and only that part is used to fit the feature methods. Test set
and gaps are unchanged. Results: results/control_features80.csv.

    python -m experiments.control_features80
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from experiments.exp02_missing_data import FRACS, METHODS, SEEDS, run_one
from src.data import load_uea
from src.missing import drop_points, series_lengths

DATASETS = ["BasicMotions", "Libras", "NATOPS", "ArticularyWordRecognition",
            "CharacterTrajectories"]
FIELDS = ["dataset", "missing_frac", "seed", "method", "n_features", "n_train",
          "accuracy", "macro_f1", "seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", nargs="+", default=DATASETS)
    p.add_argument("--out", default="results/control_features80.csv")
    args = p.parse_args()

    out = Path(args.out)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for name in args.datasets:
            X_train, y_train, X_test, y_test = load_uea(name)
            labels = LabelEncoder().fit(y_train)
            y_train, y_test = labels.transform(y_train), labels.transform(y_test)
            len_train, len_test = series_lengths(X_train), series_lengths(X_test)
            span = max(len_train + len_test) - 1
            print(f"\n{name}")
            for frac in FRACS:
                for seed in (SEEDS[:1] if frac == 0 else SEEDS):
                    v_tr, t_tr = drop_points(X_train, frac, (seed, 0))
                    v_te, t_te = drop_points(X_test, frac, (seed, 1))
                    # The same split as exp03 prepare (fit = first part).
                    idx_fit, _ = train_test_split(range(len(X_train)), test_size=0.2,
                                                  stratify=y_train, random_state=seed)
                    train = ([v_tr[i] for i in idx_fit], [t_tr[i] for i in idx_fit],
                             [len_train[i] for i in idx_fit], span)
                    test = (v_te, t_te, len_test, span)
                    for method in METHODS:
                        row = {"dataset": name, "missing_frac": frac, "seed": seed,
                               "method": method, "n_train": len(idx_fit),
                               **run_one(method, train, test, y_train[idx_fit], y_test)}
                        w.writerow(row)
                        f.flush()
                        print(f"  p={frac:.1f} seed={seed} {method:<20} acc={row['accuracy']:.3f}")

    new = pd.read_csv(out)
    old = pd.concat([pd.read_csv("results/exp02_missing_features.csv"),
                     pd.read_csv("results/exp02_ct.csv")])
    keys = ["dataset", "method", "missing_frac"]
    a = new.groupby(keys).accuracy.mean().rename("80%")
    b = old.groupby(keys).accuracy.mean().rename("100%")
    t = pd.concat([b, a], axis=1).dropna()
    t["change"] = t["80%"] - t["100%"]
    print("\nMean accuracy with the whole training set (exp02) and with the networks' 80%:")
    print(t.round(3).to_string())
    print(f"\nmean change {t['change'].mean():+.3f}, largest drop {t['change'].min():+.3f}")


if __name__ == "__main__":
    main()
