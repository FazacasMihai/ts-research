"""Tune the time unit of one model on CharacterTrajectories, several runs at once.

Search: learning rate x hidden size (the grid of tune_neural) x time unit 0.1 and
0.02, on clean data and the validation part only. The unit-1 runs are not repeated,
they come from results/ct_tune_<model>.csv. Then the test runs with the chosen
setting: clean once, and 30/50/70% of the points removed with seeds 0-2.

Every run is its own process with its own file in the --parts folder, so a stopped
job can be started again with the same command and only the missing runs are done.
With more than one GPU the processes are spread over them. Results:

    <out>/ct_tune_<model>_time.csv, ct_tune_<model>_time_best.json, ct_exp03_<model>_time.csv

Run from the project root:

    python -m experiments.ct_time_unit --model CfC --jobs 3 --threads 4     # laptop
    python -m experiments.ct_time_unit --model LTC --jobs 4 --threads 1 --hours 11 \
        --out /kaggle/working --parts /kaggle/working/ct_time_parts          # Kaggle
"""
import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import torch

from experiments.exp03_neural import FRACS, SEEDS
from experiments.tune_neural import HIDDENS, LRS, best_settings, with_time_scale
from src.data import load_uea

UNITS = [0.1, 0.02]


def finished(path):
    """True if the file of a run holds its result row."""
    return path.exists() and path.stat().st_size > 0 and len(pd.read_csv(path)) > 0


def run_all(tasks, jobs, deadline):
    """Run the commands, `jobs` at a time. tasks: list of (csv file, command).

    Returns True if every run has its result.
    """
    todo = queue.Queue()
    for path, cmd in tasks:
        if not finished(path):
            path.unlink(missing_ok=True)  # left over from a stopped run
            todo.put((path, cmd))
    print(f"{len(tasks) - todo.qsize()} of {len(tasks)} runs already done", flush=True)
    gpus = torch.cuda.device_count()

    def worker(slot):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(slot % gpus)
        while time.time() < deadline:
            try:
                path, cmd = todo.get_nowait()
            except queue.Empty:
                return
            start = time.time()
            with path.with_suffix(".log").open("w") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    process.wait(timeout=max(1, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    print(f"  {path.stem}: stopped, time is up", flush=True)
                    return
            minutes = (time.time() - start) / 60
            if finished(path):
                row = pd.read_csv(path).iloc[0]
                acc = row.get("val_accuracy", row.get("accuracy"))
                print(f"  {path.stem}: acc={acc:.3f}, {row.epochs} epochs, "
                      f"{minutes:.0f} min", flush=True)
            else:
                print(f"  {path.stem}: FAILED, see {path.with_suffix('.log')}", flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return all(finished(path) for path, _ in tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=["CfC", "LTC"])
    parser.add_argument("--dataset", default="CharacterTrajectories")
    parser.add_argument("--jobs", type=int, default=3, help="runs at the same time")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per run")
    parser.add_argument("--hours", type=float, default=1000,
                        help="stop cleanly after this time (finished runs are kept)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--out", default="results")
    parser.add_argument("--parts", default="out/ct_time_parts")
    args = parser.parse_args()

    deadline = time.time() + args.hours * 3600
    out, parts, key = Path(args.out), Path(args.parts), args.model.lower()
    out.mkdir(parents=True, exist_ok=True)
    parts.mkdir(parents=True, exist_ok=True)
    load_uea(args.dataset)  # download once, before the runs start side by side
    common = ["--datasets", args.dataset, "--models", args.model, "--batch-size",
              str(args.batch_size), "--epochs", str(args.epochs), "--threads", str(args.threads)]

    # 1. Search.
    tasks = []
    for unit, hidden, lr in itertools.product(UNITS, HIDDENS, LRS):
        path = parts / f"{key}_tune_u{unit:g}_h{hidden}_lr{lr:g}.csv"
        tasks.append((path, [sys.executable, "-m", "experiments.tune_neural", *common,
                             "--lrs", str(lr), "--hiddens", str(hidden), "--time-scales",
                             str(unit), "--out", str(path), "--best",
                             str(path.with_suffix(".json"))]))
    print(f"{args.model}, search:", flush=True)
    if not run_all(tasks, args.jobs, deadline):
        print("The search is not complete, so nothing is chosen yet. Start the same "
              "command again to do the missing runs.")
        return
    unit1 = with_time_scale(pd.read_csv(f"results/ct_tune_{key}.csv"))
    tune = pd.concat([unit1[unit1.dataset == args.dataset]]
                     + [pd.read_csv(path) for path, _ in tasks], ignore_index=True)
    tune.to_csv(out / f"ct_tune_{key}_time.csv", index=False)
    best = best_settings(tune)
    best_file = out / f"ct_tune_{key}_time_best.json"
    best_file.write_text(json.dumps(best, indent=2))
    chosen = best[args.dataset][args.model]
    print("Chosen:", chosen, flush=True)
    if chosen["time_scale"] == 1:
        print(f"Unit 1 is still the best: the test runs are those in results/ct_exp03_{key}.csv")
        return

    # 2. Test runs.
    tasks = []
    for frac in FRACS:
        for seed in SEEDS[:1] if frac == 0 else SEEDS:
            # The setting is part of the name: another choice never reuses old runs.
            path = parts / (f"{key}_test_u{chosen['time_scale']:g}_h{chosen['hidden']}"
                            f"_lr{chosen['lr']:g}_p{frac:g}_s{seed}.csv")
            tasks.append((path, [sys.executable, "-m", "experiments.exp03_neural", *common,
                                 "--params", str(best_file), "--fracs", str(frac),
                                 "--seeds", str(seed), "--out", str(path)]))
    print(f"{args.model}, test runs:", flush=True)
    complete = run_all(tasks, args.jobs, deadline)
    rows = [pd.read_csv(path) for path, _ in tasks if finished(path)]
    if rows:
        test = pd.concat(rows, ignore_index=True)
        test.to_csv(out / f"ct_exp03_{key}_time.csv", index=False)
        print(test.groupby("missing_frac").accuracy.agg(["mean", "std", "count"]).round(3))
    print("All runs done." if complete else
          "Some test runs are missing. Start the same command again to do them.")


if __name__ == "__main__":
    main()
