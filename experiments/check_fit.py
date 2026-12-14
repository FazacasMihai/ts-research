"""Diagnostic: can a model fit its own training data?

Trains one model on clean data with its tuned settings for a fixed number
of epochs (no early stopping) and records, after every epoch, the loss and
accuracy on the training part, the validation part and the test set. If a
model cannot even fit the training data, its low test accuracy is an
optimisation problem (under-fitting), not a lack of generalisation.
The epoch with the lowest validation loss is the one the main experiment
would have kept (with patience 50, as long as it comes before the end).

One CSV row per epoch in --out (default results/check_fit.csv); the summary
at the end compares the kept epoch with the best training accuracy.

    python -m experiments.check_fit --dataset NATOPS --model CfC --epochs 300 --threads 4
    python -m experiments.check_fit --model LTC --time-scale 0.1 --out results/check_fit_ltc_ts01.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import LabelEncoder

from experiments.exp03_neural import prepare
from src.data import load_uea
from src.models import build_model, count_params
from src.prep import rescale_time
from src.train import evaluate, set_seed

FIELDS = ["dataset", "model", "lr", "hidden", "clip", "time_scale", "epoch", "train_loss", "train_acc",
          "val_loss", "val_acc", "test_loss", "test_acc", "seconds"]


def accuracy(model, data):
    loss, pred = evaluate(model, data)
    return loss, float((pred == data.y.cpu().numpy()).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", default="NATOPS")
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--params", default="results/tune_neural_best.json")
    p.add_argument("--lr", type=float, help="override the tuned learning rate")
    p.add_argument("--clip", type=float, default=0.0,
                   help="gradient-norm clipping (0 = none, as in the main runs)")
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="multiply all times by this (1 = one original step is one time "
                        "unit, as in the main runs; 0.1 = ten steps per unit)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/check_fit.csv")
    p.add_argument("--threads", type=int)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    chosen = json.loads(Path(args.params).read_text())[args.dataset][args.model]
    lr, hidden = args.lr or chosen["lr"], chosen["hidden"]

    X_train, y_train, X_test, y_test = load_uea(args.dataset)
    labels = LabelEncoder().fit(y_train)
    y_train, y_test = labels.transform(y_train), labels.transform(y_test)
    fit, val, test = prepare(X_train, y_train, X_test, y_test, 0.0, args.seed)
    fit, val, test = (rescale_time(d, args.time_scale) for d in (fit, val, test))

    set_seed(args.seed)
    model = build_model(args.model, X_train[0].shape[0], len(labels.classes_), hidden,
                        time_scale=args.time_scale)
    print(f"{args.dataset} {args.model} lr={lr} hidden={hidden} clip={args.clip} "
          f"time_scale={args.time_scale} "
          f"params={count_params(model)}  fit/val/test = {len(fit)}/{len(val)}/{len(test)}")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(args.seed)

    out = Path(args.out)
    new = not out.exists() or out.stat().st_size == 0
    start = time.perf_counter()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = torch.randperm(len(fit), generator=gen)
            for i in range(0, len(fit), 32):
                b = fit.subset(order[i:i + 32])
                opt.zero_grad()
                loss = loss_fn(model(b.x, b.t, b.lengths), b.y)
                loss.backward()
                if args.clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
            row = {"dataset": args.dataset, "model": args.model, "lr": lr, "hidden": hidden,
                   "clip": args.clip, "time_scale": args.time_scale, "epoch": epoch}
            for name, data in (("train", fit), ("val", val), ("test", test)):
                row[f"{name}_loss"], row[f"{name}_acc"] = accuracy(model, data)
            row["seconds"] = time.perf_counter() - start
            w.writerow(row)
            f.flush()
            if epoch % 10 == 0 or epoch == 1:
                print(f"  epoch {epoch:3d}  train {row['train_loss']:.3f}/{row['train_acc']:.3f}"
                      f"  val {row['val_loss']:.3f}/{row['val_acc']:.3f}"
                      f"  test {row['test_acc']:.3f}  {row['seconds']:.0f}s", flush=True)

    d = pd.read_csv(out)
    d = d[(d["dataset"] == args.dataset) & (d["model"] == args.model)
          & np.isclose(d["lr"], lr) & np.isclose(d["clip"], args.clip)]
    if "time_scale" in d:
        d = d[np.isclose(d["time_scale"], args.time_scale)]
    kept = d.loc[d.val_loss.idxmin()]
    print(f"\nkept epoch {int(kept.epoch)}: train acc {kept.train_acc:.3f}, "
          f"val acc {kept.val_acc:.3f}, test acc {kept.test_acc:.3f}")
    print(f"best train acc {d.train_acc.max():.3f} (epoch {int(d.loc[d.train_acc.idxmax()].epoch)}), "
          f"lowest train loss {d.train_loss.min():.3f}")


if __name__ == "__main__":
    main()
