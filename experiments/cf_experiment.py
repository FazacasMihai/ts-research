"""Experiment 3: all methods on the Codeforces tasks, with 5-fold cross-validation.

Uses data/codeforces/task_rise.npz and task_active.npz (see cf_build). The folds
are stored in those files, so every method sees the same splits. For fold f, the
other four folds are the training data and fold f is the test data; the neural
models keep 20% of the training data aside for early stopping.

Methods:
    Majority class        always predicts the most common training label
    feature methods       as in exp02 (summary statistics, signatures, DMD)
                          + logistic regression
    neural models         GRU, LSTM, CfC, NeuralCDE, LTC (+ GRU_noDT, the control
                          without time gaps)

Times: the series keep their real times. For the networks one time unit is one
week (the median gap between contests is about 6 days), like one original step
= 1 for the UEA data. DMD needs an even grid, so it interpolates each series onto
K evenly spaced points.

Tuning (--tune): the same grid as tune_neural, on fold 0 only, with the
validation part of its training data (the test fold is not used). It writes
results/cf_tune.csv and results/cf_tune_best.json; the main run loads them with
--params. Runs already in an output file are skipped, so a stopped run can be
started again with the same command.

Run from the project root:

    python -m experiments.cf_experiment --methods "Majority class" "Signature depth 3"
    python -m experiments.cf_experiment --tune --threads 4
    python -m experiments.cf_experiment --params results/cf_tune_best.json --threads 4
"""
import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.tune_neural import HIDDENS, LRS, best_settings
from src.codeforces import CACHE_DIR
from src.features import dmd_features, extract, signature_features, summary_stats
from src.missing import to_even_grid
from src.models import CONTROL_MODELS, MODELS, TUNED_AS, build_model, count_params
from src.prep import Normaliser, to_tensors
from src.train import evaluate, set_seed, train_model

TASKS = ["rise", "active"]
FEATURE_METHODS = ["Majority class", "Summary statistics", "Signature depth 2",
                   "Signature depth 3", "DMD (Koopman)"]
NEURAL = MODELS + CONTROL_MODELS
WEEK = 7.0           # days per time unit for the networks
LTC_MIN_GAP = 0.01   # in weeks; the smallest real gap is ~0.013, so only t = 0 is changed
FIELDS = ["task", "fold", "seed", "method", "lr", "hidden", "size", "accuracy",
          "macro_f1", "seconds", "epochs", "best_epoch", "device"]
TUNE_FIELDS = ["dataset", "method", "lr", "hidden", "seed", "n_params", "val_loss",
               "val_accuracy", "seconds", "epochs", "best_epoch", "device"]


def load_task(name):
    """values: list of (3, K) arrays, times in days, labels, folds."""
    d = np.load(CACHE_DIR / f"task_{name}.npz")
    return list(d["X"]), list(d["t"]), d["y"], d["fold"]


def features(method, values, times):
    """Feature matrix for one feature method (times in days)."""
    if method == "Summary statistics":
        return extract(values, summary_stats)
    if method == "Signature depth 2":
        return extract(values, signature_features, times=times, depth=2)
    if method == "Signature depth 3":
        return extract(values, signature_features, times=times, depth=3)
    if method == "DMD (Koopman)":
        unit = [t / t[-1] for t in times]  # [0, 1] per series, then an even grid
        return extract(to_even_grid(values, unit, values[0].shape[1]), dmd_features)
    raise ValueError(method)


def run_features(method, data, train, test):
    values, times, y = data
    pick = lambda idx: ([values[i] for i in idx], [times[i] for i in idx])
    start = time.perf_counter()
    if method == "Majority class":
        majority = np.bincount(y[train]).argmax()
        pred, size = np.full(len(test), majority), 0
    else:
        F_train, F_test = features(method, *pick(train)), features(method, *pick(test))
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        clf.fit(F_train, y[train])
        pred, size = clf.predict(F_test), F_train.shape[1]
    return pred, {"size": size, "seconds": time.perf_counter() - start}


def neural_split(data, train, test, seed):
    """Normalise with the training data, split off 20% for validation."""
    values, times, y = data
    norm = Normaliser().fit([values[i] for i in train])
    tensors = lambda idx: to_tensors(norm.transform([values[i] for i in idx]),
                                     [times[i] for i in idx], y[idx], 1 / WEEK)
    fit_idx, val_idx = train_test_split(train, test_size=0.2, stratify=y[train],
                                        random_state=seed)
    return tensors(fit_idx), tensors(val_idx), tensors(test)


def make_model(method, hidden):
    model = build_model(method, n_channels=3, n_classes=2, hidden=hidden)
    if method == "LTC":
        model.min_gap = LTC_MIN_GAP
    return model


def done_runs(path, keys):
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        return set(zip(*(old[k] for k in keys)))
    return set()


def tune(args, device):
    """Grid search on fold 0 (validation part of its training data only)."""
    out = Path(args.tune_out)
    done = done_runs(out, ["dataset", "method", "lr", "hidden", "seed"])
    models = [m for m in args.methods if m in MODELS]
    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TUNE_FIELDS)
        if not done:
            writer.writeheader()
        for task in args.tasks:
            values, times, y, fold = load_task(task)
            train, test = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
            name = f"codeforces_{task}"
            for seed in args.seeds:
                fit, val, _ = neural_split((values, times, y), train, test, seed)
                fit, val = fit.to(device), val.to(device)
                for method, lr, hidden in itertools.product(models, LRS, HIDDENS):
                    if (name, method, lr, hidden, seed) in done:
                        continue
                    set_seed(seed)
                    model = make_model(method, hidden).to(device)
                    info = train_model(model, fit, val, epochs=args.epochs,
                                       patience=args.patience, lr=lr, seed=seed)
                    _, pred = evaluate(model, val)
                    row = {"dataset": name, "method": method, "lr": lr, "hidden": hidden,
                           "seed": seed, "n_params": count_params(model),
                           "val_loss": info["val_loss"],
                           "val_accuracy": accuracy_score(val.y.cpu().numpy(), pred),
                           "seconds": info["seconds"], "epochs": info["epochs"],
                           "best_epoch": info["best_epoch"], "device": device}
                    writer.writerow(row)
                    f.flush()
                    print(f"  {task} seed={seed} {method:<9} lr={lr:<6g} hidden={hidden:<3} "
                          f"val_loss={row['val_loss']:.3f} val_acc={row['val_accuracy']:.3f} "
                          f"epochs={info['epochs']:>3} (best {info['best_epoch']}) "
                          f"time={info['seconds']:.1f}s")
    best = best_settings(pd.read_csv(out))
    Path(args.tune_best).write_text(json.dumps(best, indent=2))
    print(f"\nAll tuning runs in {out}, chosen settings in {args.tune_best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--methods", nargs="+", default=FEATURE_METHODS + NEURAL,
                        choices=FEATURE_METHODS + NEURAL)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0],
                        help="seeds for the networks (validation split and weights)")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--params", help="JSON from --tune (overrides --hidden, --lr)")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--out", default="results/cf_results.csv")
    parser.add_argument("--tune", action="store_true", help="run the tuning grid instead")
    parser.add_argument("--tune-out", default="results/cf_tune.csv")
    parser.add_argument("--tune-best", default="results/cf_tune_best.json")
    parser.add_argument("--threads", type=int,
                        help="CPU threads for PyTorch (e.g. 4 when running 4 jobs at once)")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    Path("results").mkdir(exist_ok=True)
    if args.tune:
        tune(args, device)
        return

    params = json.loads(Path(args.params).read_text()) if args.params else {}
    out = Path(args.out)
    done = done_runs(out, ["task", "fold", "seed", "method"])
    if done:
        print(f"{len(done)} runs already in {out}, skipping them")

    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for task in args.tasks:
            values, times, y, fold = load_task(task)
            data = (values, times, y)
            print(f"\n{task}: {len(y)} users, {y.mean():.1%} positive")
            for k in args.folds:
                train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                for method in args.methods:
                    seeds = args.seeds if method in NEURAL else [0]  # features: no randomness
                    for seed in seeds:
                        if (task, k, seed, method) in done:
                            continue
                        row = {"task": task, "fold": k, "seed": seed, "method": method,
                               "device": device if method in NEURAL else "cpu"}
                        if method in NEURAL:
                            tuned = params.get(f"codeforces_{task}", {})
                            chosen = tuned.get(method) or tuned.get(TUNED_AS.get(method), {})
                            if params and not chosen:
                                print(f"  no tuned settings for {task} {method}, using defaults")
                            lr = chosen.get("lr", args.lr)
                            hidden = chosen.get("hidden", args.hidden)
                            fit, val, te = (d.to(device) for d in
                                            neural_split(data, train, test, seed))
                            set_seed(seed)
                            model = make_model(method, hidden).to(device)
                            info = train_model(model, fit, val, epochs=args.epochs,
                                               patience=args.patience, lr=lr, seed=seed)
                            _, pred = evaluate(model, te)
                            row.update(lr=lr, hidden=hidden, size=count_params(model), **info)
                            del row["val_loss"]
                        else:
                            pred, info = run_features(method, data, train, test)
                            row.update(info)
                        row["accuracy"] = accuracy_score(y[test], pred)
                        row["macro_f1"] = f1_score(y[test], pred, average="macro")
                        writer.writerow(row)
                        f.flush()
                        print(f"  fold={k} seed={seed} {method:<20} size={row['size']:>6}  "
                              f"acc={row['accuracy']:.3f}  macroF1={row['macro_f1']:.3f}  "
                              f"time={row['seconds']:.1f}s")

    df = pd.read_csv(out)
    table = df.groupby(["task", "method"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    print("\nMean (std) over folds:")
    print(table.round(3).to_string())
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
