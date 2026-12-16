"""Recompute the result tables of the paper from the CSV files in results/.

Every number in the case-study tables comes from here: means and
standard deviations over seeds (sample standard deviation, n - 1), the
chosen hyperparameters and the costs. The two control experiments
(results/control_*.csv) and the Codeforces experiment (results/cf_results*.csv)
are printed too, once their files exist.

Run from the project root:

    python -m experiments.make_tables            # plain text
    python -m experiments.make_tables --latex    # rows to paste into LaTeX
"""
import argparse
from pathlib import Path

import pandas as pd

from experiments.tune_neural import best_settings

RESULTS = Path("results")
DATASETS = ["BasicMotions", "Libras", "NATOPS", "ArticularyWordRecognition"]
FRACS = [0.0, 0.3, 0.5, 0.7]
FEATURES = ["Summary statistics", "Signature depth 2", "Signature depth 3", "DMD (Koopman)"]
NEURAL = ["GRU", "LSTM", "CfC", "NeuralCDE", "LTC"]


def cell(values):
    """'mean' for one run, 'mean (std)' for several."""
    if len(values) == 0:
        return "--"
    if len(values) == 1:
        return f"{values.iloc[0]:.3f}"
    return f"{values.mean():.3f} ({values.std():.3f})"


def print_rows(title, rows, header, latex):
    print(f"\n{title}")
    if latex:
        for name, cells in rows:
            print(" & ".join([name] + cells) + r" \\")
        return
    width = max(len(name) for name, _ in rows) + 2
    print(" " * width + "".join(f"{h:>18}" for h in header))
    for name, cells in rows:
        print(f"{name:<{width}}" + "".join(f"{c:>18}" for c in cells))


def accuracy_by_frac(df, dataset, method):
    sub = df[(df.dataset == dataset) & (df.method == method)]
    return [cell(sub[sub.missing_frac == p].accuracy) for p in FRACS]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latex", action="store_true", help="print LaTeX table rows")
    args = parser.parse_args()
    header = [f"p = {p}" for p in FRACS]

    # Table 3: feature methods.
    feats = pd.read_csv(RESULTS / "exp02_missing_features.csv")
    for name in DATASETS:
        rows = [(m, accuracy_by_frac(feats, name, m)) for m in FEATURES]
        print_rows(f"Table 3, feature methods: {name}", rows, header, args.latex)

    # Table 4: first neural run (default settings, seed 0).
    prelim = pd.read_csv(RESULTS / "exp03_preliminary.csv")
    for name in prelim.dataset.unique():
        rows = [(m, accuracy_by_frac(prelim, name, m)) for m in NEURAL]
        print_rows(f"Table 4, first neural run: {name}", rows, header, args.latex)

    # Table 5: chosen settings (lowest mean validation loss) and their validation accuracy.
    tune = pd.read_csv(RESULTS / "tune_neural.csv")
    best = best_settings(tune)
    rows = []
    for method in NEURAL:
        cells = []
        for name in DATASETS:
            s = best.get(name, {}).get(method)
            if s is None:
                cells.append("--")
                continue
            runs = tune[(tune.dataset == name) & (tune.method == method)
                        & (tune.lr == s["lr"]) & (tune.hidden == s["hidden"])]
            cells.append(f"{runs.val_accuracy.mean():.3f} ({s['lr']:g}, {s['hidden']})")
        rows.append((method, cells))
    print_rows(f"Table 5, tuning ({len(tune)} runs, {tune.seconds.sum() / 3600:.1f} h)",
               rows, DATASETS, args.latex)
    print("mean seconds per tuning run:",
          tune.groupby("method").seconds.mean().round(0).to_dict())

    # Table 6: tuned neural models, every results/exp03_*.csv except the first run.
    files = [f for f in sorted(RESULTS.glob("exp03_*.csv")) if f.name != "exp03_preliminary.csv"]
    tuned = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # Runs with another time unit (exp03_ltc_time.csv) are separate rows,
    # e.g. "LTC, s = 0.02"; without this they would be dropped as duplicates.
    ts = tuned["time_scale"].fillna(1.0) if "time_scale" in tuned else 1.0
    other = ts != 1.0
    tuned.loc[other, "method"] = [f"{m}, s = {x:g}" for m, x in
                                  zip(tuned.method[other], ts[other])]
    tuned = tuned.drop_duplicates(["dataset", "missing_frac", "seed", "method"])
    print("\nTable 6 uses:", ", ".join(f.name for f in files))
    order = NEURAL + sorted(set(tuned.method) - set(NEURAL))
    for name in DATASETS:
        rows = [(m, accuracy_by_frac(tuned, name, m)) for m in order
                if ((tuned.dataset == name) & (tuned.method == m)).any()]
        rows.append(("Signature depth 3", accuracy_by_frac(feats, name, "Signature depth 3")))
        print_rows(f"Table 6, tuned neural models: {name}", rows, header, args.latex)
    gap = (tuned.accuracy - tuned.macro_f1).abs().groupby(
        [tuned.dataset, tuned.method, tuned.missing_frac]).mean().max()
    print(f"largest gap between mean accuracy and mean macro-F1: {gap:.3f}")

    # Table 7: cost on BasicMotions, p = 0, laptop CPU (features and first neural run).
    rows = []
    for m in ["Summary statistics", "Signature depth 3", "DMD (Koopman)"]:
        r = feats[(feats.dataset == "BasicMotions") & (feats.missing_frac == 0)
                  & (feats.method == m)].iloc[0]
        rows.append((m, [f"{r.n_features}", f"{r.seconds:.2f}", "--"]))
    for m in NEURAL:
        r = prelim[(prelim.dataset == "BasicMotions") & (prelim.missing_frac == 0)
                   & (prelim.method == m)].iloc[0]
        rows.append((m, [f"{r.n_params}", f"{r.seconds:.1f}", f"{r.seconds / r.epochs:.2f}"]))
    print_rows("Table 7, cost on BasicMotions (p = 0)", rows,
               ["size", "time (s)", "per epoch (s)"], args.latex)

    # Time unit for LTC: best setting per unit, on the validation set (seed 0).
    if (RESULTS / "tune_ltc_time.csv").exists():
        lt = pd.read_csv(RESULTS / "tune_ltc_time.csv")
        rows = []
        for name in DATASETS:
            sub = lt[lt.dataset == name]
            if sub.empty:
                continue
            cells = []
            for s_ in sorted(sub.time_scale.unique(), reverse=True):
                best = sub[sub.time_scale == s_].sort_values("val_loss").iloc[0]
                cells += [f"{best.val_accuracy:.3f}", f"{best.val_loss:.3f}"]
            rows.append((name, cells))
        units = sorted(lt.time_scale.unique(), reverse=True)
        print_rows("Time unit for LTC (validation acc. and loss of the best setting)", rows,
                   [f"s={u:g} {k}" for u in units for k in ("acc", "loss")], args.latex)

    # Control 1: the same number of points removed at random or evenly spaced.
    random_runs = pd.concat([tuned, feats[feats.method == "Signature depth 3"]])
    even_files = sorted(RESULTS.glob("control_even_*.csv"))  # features + one per neural job
    if even_files:
        even = pd.concat([pd.read_csv(f) for f in even_files], ignore_index=True)
        for name in DATASETS:
            rows = []
            for m in NEURAL + ["Signature depth 3"]:
                if ((even.dataset == name) & (even.method == m)).any():
                    rows.append((f"{m}, random", accuracy_by_frac(random_runs, name, m)))
                    rows.append((f"{m}, even", accuracy_by_frac(even, name, m)))
            if rows:
                print_rows(f"Control, random vs even removal: {name}", rows, header, args.latex)

    # Control 2: GRU with and without the time-gap channel (random removal).
    if (RESULTS / "control_nodt.csv").exists():
        nodt = pd.read_csv(RESULTS / "control_nodt.csv")
        for name in DATASETS:
            if (nodt.dataset == name).any():
                rows = [("GRU (with gaps)", accuracy_by_frac(tuned, name, "GRU")),
                        ("GRU, no gaps", accuracy_by_frac(nodt, name, "GRU_noDT"))]
                print_rows(f"Control, GRU without time gaps: {name}", rows, header, args.latex)

    # Codeforces (experiment 3): mean (std) over the 5 folds.
    cf_files = sorted(RESULTS.glob("cf_results*.csv"))
    if cf_files:
        cf = pd.concat([pd.read_csv(f) for f in cf_files], ignore_index=True)
        cf = cf.drop_duplicates(["task", "fold", "seed", "method"])
        order = ["Majority class"] + FEATURES + NEURAL + ["GRU_noDT"]
        tasks = [t for t in ["rise", "active"] if (cf.task == t).any()]
        rows = []
        for m in order:
            if not (cf.method == m).any():
                continue
            cells = []
            for t in tasks:
                sub = cf[(cf.task == t) & (cf.method == m)]
                cells += [cell(sub.accuracy), cell(sub.macro_f1)]
            rows.append((m, cells))
        header_cf = [f"{t} {s}" for t in tasks for s in ("acc", "macro-F1")]
        print_rows("Codeforces, 5-fold CV (uses " + ", ".join(f.name for f in cf_files) + ")",
                   rows, header_cf, args.latex)
        for f in sorted(RESULTS.glob("cf_tune*best.json")):  # one file per tuning job
            print(f"chosen settings ({f.name}):", f.read_text())


if __name__ == "__main__":
    main()
