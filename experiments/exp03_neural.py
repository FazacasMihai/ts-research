"""Experiments 1 + 2, neural models: clean data and missing time points.

Uses the same datasets, gaps and seeds as exp02. 20% of the train split is
kept aside for early stopping; the test split is used once at the end.
One CSV row per run. --params loads the settings chosen by tune_neural.
Runs already in the --out file are skipped, so a stopped run can be started
again with the same command.

Run from the project root:

    python -m experiments.exp03_neural --datasets BasicMotions --fracs 0 --seeds 0
    python -m experiments.exp03_neural --params results/tune_neural_best.json
    # several jobs side by side on one CPU: give each its own --out and --threads 4
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data import load_uea
from src.missing import drop_points, series_lengths
from src.models import CONTROL_MODELS, MODELS, TUNED_AS, build_model, count_params
from src.prep import Normaliser, rescale_time, to_tensors
from src.train import evaluate, set_seed, train_model

DATASETS = ["BasicMotions", "Libras", "NATOPS", "ArticularyWordRecognition"]
FRACS = [0.0, 0.3, 0.5, 0.7]
SEEDS = [0, 1, 2]
FIELDS = ["dataset", "missing_frac", "seed", "method", "lr", "hidden", "time_scale", "n_params",
          "accuracy", "macro_f1", "seconds", "epochs", "best_epoch", "device"]


def prepare(X_train, y_train, X_test, y_test, frac, seed, removal="random"):
    """Remove points, normalise, and split off a validation set.

    drop_points scales the times of each series to [0, 1]; multiplying by the
    series' own length - 1 gives back original steps (one step = 1), also when
    the series have different lengths.
    """
    scale_train = np.array(series_lengths(X_train)) - 1
    scale_test = np.array(series_lengths(X_test)) - 1
    v_train, t_train = drop_points(X_train, frac, seed=(seed, 0), removal=removal)
    v_test, t_test = drop_points(X_test, frac, seed=(seed, 1), removal=removal)

    norm = Normaliser().fit(v_train)
    train = to_tensors(norm.transform(v_train), t_train, y_train, scale_train)
    test = to_tensors(norm.transform(v_test), t_test, y_test, scale_test)

    idx_fit, idx_val = train_test_split(range(len(train)), test_size=0.2,
                                        stratify=y_train, random_state=seed)
    return train.subset(idx_fit), train.subset(idx_val), test


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--fracs", nargs="+", type=float, default=FRACS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--models", nargs="+", default=MODELS,
                        choices=MODELS + CONTROL_MODELS)
    parser.add_argument("--removal", default="random", choices=["random", "even"],
                        help="'even' keeps evenly spaced points (control experiment)")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="time unit: 1 = one original step per unit, 0.1 = ten steps")
    parser.add_argument("--params", help="JSON from tune_neural (overrides --hidden, --lr, "
                        "--time-scale)")
    # Small datasets give only 1-2 updates per epoch, so allow many epochs.
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="same for every model; larger only for big datasets on a GPU")
    parser.add_argument("--out", help="default results/exp03_neural.csv, or "
                        "results/control_even_neural.csv with --removal even")
    parser.add_argument("--threads", type=int,
                        help="CPU threads for PyTorch (e.g. 4 when running 4 jobs at once)")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    params = json.loads(Path(args.params).read_text()) if args.params else {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    out = Path(args.out or ("results/exp03_neural.csv" if args.removal == "random"
                            else "results/control_even_neural.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)

    done, fields = set(), FIELDS
    if out.exists() and out.stat().st_size > 0:
        old = pd.read_csv(out)
        done = set(zip(old.dataset, old.missing_frac, old.seed, old.method))
        fields = list(old.columns)  # keep the file's own columns (older files: no time_scale)
        print(f"{len(done)} runs already in {out}, skipping them")

    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:  # new or empty file
            writer.writeheader()

        for name in args.datasets:
            X_train, y_train, X_test, y_test = load_uea(name)
            labels = LabelEncoder().fit(y_train)
            y_train, y_test = labels.transform(y_train), labels.transform(y_test)
            n_channels, n_classes = X_train[0].shape[0], len(labels.classes_)
            print(f"\n{name}: {len(X_train)} train / {len(X_test)} test, "
                  f"{n_channels} channels, {n_classes} classes")

            for frac in args.fracs:
                seeds = args.seeds[:1] if frac == 0 else args.seeds
                for seed in seeds:
                    todo = [m for m in args.models if (name, frac, seed, m) not in done]
                    if not todo:
                        continue
                    fit, val, test = prepare(X_train, y_train, X_test, y_test, frac, seed,
                                            args.removal)
                    fit, val, test = fit.to(device), val.to(device), test.to(device)
                    for method in todo:
                        tuned = params.get(name, {})
                        chosen = tuned.get(method) or tuned.get(TUNED_AS.get(method), {})
                        if params and not chosen:
                            print(f"  no tuned settings for {name} {method}, using defaults")
                        lr = chosen.get("lr", args.lr)
                        hidden = chosen.get("hidden", args.hidden)
                        ts = chosen.get("time_scale", args.time_scale)
                        fit_s, val_s, test_s = (rescale_time(d, ts) for d in (fit, val, test))
                        set_seed(seed)
                        model = build_model(method, n_channels, n_classes, hidden,
                                            time_scale=ts).to(device)
                        info = train_model(model, fit_s, val_s, epochs=args.epochs,
                                           patience=args.patience, lr=lr, seed=seed,
                                           batch_size=args.batch_size)
                        _, pred = evaluate(model, test_s)
                        y_true = test.y.cpu().numpy()
                        row = {"dataset": name, "missing_frac": frac, "seed": seed,
                               "method": method, "lr": lr, "hidden": hidden,
                               "time_scale": ts, "n_params": count_params(model),
                               "accuracy": accuracy_score(y_true, pred),
                               "macro_f1": f1_score(y_true, pred, average="macro"),
                               "seconds": info["seconds"], "epochs": info["epochs"],
                               "best_epoch": info["best_epoch"], "device": device}
                        writer.writerow(row)
                        f.flush()
                        print(f"  missing={frac:.0%} seed={seed} {method:<6} "
                              f"params={row['n_params']:>6}  acc={row['accuracy']:.3f}  "
                              f"macroF1={row['macro_f1']:.3f}  "
                              f"epochs={info['epochs']:>3} (best {info['best_epoch']})  "
                              f"time={info['seconds']:.1f}s")

    df = pd.read_csv(out)
    table = df.pivot_table(index=["dataset", "method"], columns="missing_frac",
                           values="accuracy", aggfunc="mean")
    print("\nMean accuracy (columns = fraction of points removed):")
    print(table.round(3).to_string())
    print(f"\nAll runs saved to {out}")


if __name__ == "__main__":
    main()
