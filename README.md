# Continuous-time models vs. mathematical features for time series classification

Research project code.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install numpy scipy scikit-learn aeon
```

The neural-network libraries in `requirements.txt` are only needed from experiment 1 on.

## Run the tests and experiments

Always run from the project root (so `src` can be imported):

```bash
python tests_signature.py
python tests_missing.py
python tests_neural.py
python -m experiments.exp01_first_test
python -m experiments.exp02_missing_data
python -m experiments.tune_neural
python -m experiments.exp03_neural --params results/tune_neural_best.json
```

`tune_neural` gives every neural model the same small grid (learning rate 1e-3, 3e-3,
1e-2; hidden size 32, 64) on clean data and the validation split only. It writes every
run to `results/tune_neural.csv` and the setting with the lowest validation loss per
dataset and model to `results/tune_neural_best.json`. Finished runs are skipped, so a
stopped search can be started again. Quick check:

```bash
python -m experiments.tune_neural --datasets BasicMotions --models GRU
```

`exp03_neural` trains the neural models (GRU, LSTM, CfC, Neural CDE, LTC) on the same
datasets and the same gaps as `exp02`, and writes to `results/exp03_neural.csv`
(or `--out`). Runs already in the output file are skipped, so a stopped run can be
started again with the same command. Quick check:

```bash
python -m experiments.exp03_neural --datasets BasicMotions --fracs 0 --seeds 0
```

CfC, LTC and the Neural CDE loop over the time steps in Python, so a GPU helps them
little. On a laptop CPU it is faster to run several jobs side by side, each with its
own `--out` file and `--threads 4` (both scripts accept `--threads`).

`make_tables` recomputes every result table of the paper (means, standard deviations
over seeds, chosen settings, costs) from the CSV files:

```bash
python -m experiments.make_tables          # add --latex for LaTeX rows
```

`toy_example` prints the small worked example of the paper (two short series that
differ only in their order, their signatures step by step, and what each model sees
when points are removed) and runs the feature methods on an artificial early-bump /
late-bump dataset, clean and with points removed (`results/toy_example.csv`, a few
seconds):

```bash
python -m experiments.toy_example
```

`exp02_missing_data` removes 0/30/50/70% of the time points of every series and
writes one row per run to `results/exp02_missing_features.csv`. Datasets are
downloaded once into `data/uea/`. For a quick run:

```bash
python -m experiments.exp02_missing_data --datasets BasicMotions --seeds 0
```

## Control experiments

Two checks that explain the missing-data results:

1. **Random vs. even removal** (`--removal even`): the same number of points is
   removed, but the kept points are evenly spaced. If a model does as well with even
   removal as with random removal, its result depends on the series getting shorter,
   not on the uneven time steps.
2. **GRU without the time-gap channel** (model `GRU_noDT`, with the settings tuned for
   GRU): shows whether the time information is what keeps GRU robust.

```bash
python -m experiments.exp02_missing_data --removal even --fracs 0.3 0.5 0.7
python -m experiments.exp03_neural --params results/tune_neural_best.json \
    --models GRU_noDT --threads 4 --out results/control_nodt.csv
# even removal for the networks, e.g. 4 jobs side by side:
python -m experiments.exp03_neural --params results/tune_neural_best.json --removal even \
    --fracs 0.3 0.5 0.7 --models GRU LSTM CfC --threads 4 --out results/control_even_fast.csv
python -m experiments.exp03_neural --params results/tune_neural_best.json --removal even \
    --fracs 0.3 0.5 0.7 --models NeuralCDE --datasets BasicMotions Libras NATOPS \
    --threads 4 --out results/control_even_ncde.csv
python -m experiments.exp03_neural --params results/tune_neural_best.json --removal even \
    --fracs 0.3 0.5 0.7 --models NeuralCDE --datasets ArticularyWordRecognition \
    --threads 4 --out results/control_even_ncde_awr.csv
python -m experiments.exp03_neural --params results/tune_neural_best.json --removal even \
    --fracs 0.3 0.5 0.7 --models LTC --datasets BasicMotions Libras NATOPS \
    --threads 4 --out results/control_even_ltc.csv
```

`make_tables` prints both controls next to the random-removal results.

## A larger dataset: CharacterTrajectories

1,422 train / 1,436 test series, 3 channels, 20 classes, lengths 60 to 182 (the
series have different lengths; times are kept in original steps for the networks and
on one common scale for the signatures). Same protocol as the other datasets, but
batch size 128 for every model. The cheap methods run on the laptop, the Neural CDE
(and LTC if time is left) on a Kaggle GPU with
`notebooks/kaggle_character_trajectories.ipynb` (it clones this repository, so push
the code first; instructions are in the notebook).

```bash
python -m experiments.exp02_missing_data --datasets CharacterTrajectories --out results/exp02_ct.csv
# one job per model (GRU, LSTM, CfC), side by side:
python -m experiments.tune_neural --datasets CharacterTrajectories --models GRU --batch-size 128 --threads 4 --out results/ct_tune_gru.csv --best results/ct_tune_gru_best.json
python -m experiments.exp03_neural --datasets CharacterTrajectories --models GRU --params results/ct_tune_gru_best.json --batch-size 128 --threads 4 --out results/ct_exp03_gru.csv
```

CPU time per epoch here (4 threads, batch 128): GRU 2.2 s, CfC 4.1 s, Neural CDE 10.4 s,
LTC 46 s (hidden 32) to 128 s (hidden 64).

`experiments/check_fit.py` trains one model for a fixed number of epochs and records
train / validation / test accuracy after every epoch (does the model fit its own
training data?); results in `results/check_fit_*.csv`.

## The time unit (LTC)

By default one original time step is one model time unit. `--time-scale` (exp03,
check_fit) and `--time-scales` (tune_neural) change this: 0.1 means ten steps per
unit. GRU/LSTM only see the gaps as an input number, but the LTC state decays with
elapsed time, so with long series and unit 1 it forgets the start of the series
(clean NATOPS: test 0.244 at unit 1, 0.911 at unit 0.02). LTC's gap clamp follows
the unit. Tuning with the unit as a third setting, on top of the old unit-1 runs:

```
python -m experiments.tune_neural --datasets NATOPS --models LTC --time-scales 0.1 0.02 --out results/tune_ltc_time.csv --best results/tune_ltc_time_best.json
python -m experiments.exp03_neural --datasets NATOPS --models LTC --params results/tune_ltc_time_best.json --out results/exp03_ltc_time.csv
```

`results/tune_ltc_time.csv` holds the unit-1 LTC rows from `tune_neural.csv` plus the
new runs (BasicMotions, Libras, NATOPS); `results/exp03_ltc_time.csv` the test runs.

On CharacterTrajectories the same search is done by `experiments/ct_time_unit.py`, which
runs several settings side by side and only does the missing runs when started again.
LTC runs on Kaggle (`notebooks/kaggle_time_unit.ipynb`, push the code first), CfC on the
laptop:

```bash
python -m experiments.ct_time_unit --model CfC --jobs 3 --threads 4
```

## Codeforces data (experiment 3)

`cf_download` samples new Codeforces users (rating 0 before a randomly chosen Div. 2/3/4
or Educational round of 2021-2023) and downloads their rating histories through the
public API, one request every ~2 s. Everything is cached in `data/codeforces/`, so the
command can be stopped and started again:

```bash
python -m experiments.cf_download --users 100     # pilot
python -m experiments.cf_download --target 1000   # until 1000 users have 30+ contests
```

The input is a user's first 20 rated contests, and the label looks at the next 10,
so `--target` counts users with at least 30 rated contests (`--min-contests`).

`cf_build` turns the downloaded histories into two tasks (definitions in
`src/cf_tasks.py`, checked by `tests_codeforces.py`). Input: the first 20 contests,
channels rating, rating change and log(1 + place), times in days. Labels: `rise`
(rating +100 from contest 20 to contest 30) and `active` (a 21st contest within 30 days
of the 20th). Each task is saved to `data/codeforces/task_*.npz` with a fixed
stratified 5-fold split; handles are not stored there.

```bash
python tests_codeforces.py
python -m experiments.cf_build
```

`cf_experiment` runs every method on both tasks with the stored 5 folds (train on four
folds, test on the fifth; the networks keep 20% of the training folds for early
stopping) and writes one row per run to `results/cf_results.csv` (or `--out`).
Methods: a majority-class baseline, the feature methods with logistic regression, and
the networks (plus `GRU_noDT`). For the networks one time unit is one week. `--tune`
runs the same grid as `tune_neural`, on fold 0 only (validation part), and writes
`results/cf_tune.csv` and `results/cf_tune_best.json`. Runs already in an output file
are skipped.

```bash
python -m experiments.cf_experiment --methods "Majority class" "Summary statistics"     "Signature depth 2" "Signature depth 3" "DMD (Koopman)"          # ~1 min
python -m experiments.cf_experiment --tune --threads 4
python -m experiments.cf_experiment --params results/cf_tune_best.json --threads 4
```

On a laptop CPU, Neural CDE and LTC take about 20 s per epoch here (GRU/LSTM/CfC
under 1.5 s), so run them as separate jobs with their own `--methods`, `--tune-out`
and `--out` files.

## Results

| File | Contents |
|---|---|
| `results/exp02_missing_features.csv` | feature methods, all datasets, 0/30/50/70% removed, seeds 0-2 |
| `results/exp03_preliminary.csv` | first neural run, default settings, seed 0 |
| `results/tune_neural.csv` | hyperparameter search (114 of 120 runs; LTC on ArticularyWordRecognition not run) |
| `results/tune_neural_best.json` | chosen settings per dataset and model |
| `results/exp03_clean.csv` | tuned GRU, LSTM, CfC, Neural CDE on clean data, seed 0 |
| `results/exp03_missing_fast.csv` | tuned GRU, LSTM, CfC with 30/50/70% removed, seeds 0-2 |

Further `results/exp03_*.csv` files (one per job) are picked up by `make_tables`.
The tuning and the first tuned runs were made on a Colab GPU, for example:

```bash
python -m experiments.exp03_neural --params results/tune_neural_best.json \
    --models GRU LSTM CfC NeuralCDE --fracs 0 --seeds 0 --out results/exp03_clean.csv
```

## Paper

`paper/main.tex` (amsart) includes the chapters in `paper/sections/`; the bibliography is
`paper/references.bib`, printed with biblatex in the author-year style of Springer
journals (`biblatex-spbasic`, run with biber). Inside `paper/`:

```bash
pdflatex main && biber main && pdflatex main && pdflatex main
```

or `latexmk -pdf main.tex`, or upload the folder to Overleaf.
