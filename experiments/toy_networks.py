"""Sanity check: can every network learn the artificial early/late-bump task?

The task of toy_example.py (seed 0: 200 train / 200 test series, T = 50, one
bump early or late) is solved perfectly by the depth-3 signature with
logistic regression. A network that cannot learn it either has a bug or is
not trained properly. Each model is trained exactly as in exp03 (20%
validation split, early stopping on validation loss, patience 50, up to 500
epochs), clean and with half of the points removed, for each setting of a
small grid. Train (fit part), validation and test accuracy of the kept
epoch go to results/toy_networks.csv.

    python -m experiments.toy_networks --models GRU LTC --threads 4
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.exp03_neural import prepare
from experiments.toy_example import make_data
from src.models import CONTROL_MODELS, MODELS, build_model, count_params
from src.train import evaluate, set_seed, train_model

FIELDS = ["model", "missing_frac", "lr", "hidden", "n_params", "train_acc", "val_acc",
          "test_acc", "epochs", "best_epoch", "seconds"]


def acc(model, data):
    return float((evaluate(model, data)[1] == data.y.cpu().numpy()).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS + CONTROL_MODELS)
    p.add_argument("--fracs", nargs="+", type=float, default=[0.0, 0.5])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 1e-2])
    p.add_argument("--hiddens", nargs="+", type=int, default=[32])
    p.add_argument("--out", default="results/toy_networks.csv")
    p.add_argument("--threads", type=int)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    rng = np.random.default_rng(0)                 # the seed-0 data of toy_example
    X_train, y_train = make_data(200, rng)
    X_test, y_test = make_data(200, rng)

    out = Path(args.out)
    new = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for frac in args.fracs:
            fit, val, test = prepare(list(X_train), y_train, list(X_test), y_test, frac, 0)
            for model_name, lr, hidden in itertools.product(args.models, args.lrs, args.hiddens):
                set_seed(0)
                model = build_model(model_name, 1, 2, hidden)
                info = train_model(model, fit, val, lr=lr, seed=0)
                row = {"model": model_name, "missing_frac": frac, "lr": lr, "hidden": hidden,
                       "n_params": count_params(model), "train_acc": acc(model, fit),
                       "val_acc": acc(model, val), "test_acc": acc(model, test),
                       "epochs": info["epochs"], "best_epoch": info["best_epoch"],
                       "seconds": info["seconds"]}
                w.writerow(row)
                f.flush()
                print(f"p={frac:.1f} {model_name:<9} lr={lr:<6g} h={hidden}  "
                      f"train {row['train_acc']:.3f}  val {row['val_acc']:.3f}  "
                      f"test {row['test_acc']:.3f}  epochs {info['epochs']} "
                      f"(best {info['best_epoch']})  {info['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
