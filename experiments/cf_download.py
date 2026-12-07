"""Experiment 3, data: sample Codeforces newcomers and download their rating histories.

Sampling (a cohort of new users, so people who stopped early are included too):
  1. take the finished Div. 2 / Div. 3 / Div. 4 / Educational rounds that started
     between --start and --end (they are the rounds newcomers can enter);
  2. pick --contests of them at random (fixed --seed), skipping rounds that were
     not rated;
  3. every user whose rating before that round was 0 is a candidate;
  4. the candidates are shuffled with the same seed and saved to
     data/codeforces/candidates.csv (contest id, contest time, handle).
Then the rating histories of the first --users candidates are downloaded
(one request every ~2 s, cached in data/codeforces/rating/). A candidate is
kept only if the round really is the first one in their history.

Everything is cached, so the command can be stopped and run again, and a larger
--users downloads only the new histories. Handles stay in data/ (not in git).

Run from the project root:

    python -m experiments.cf_download --users 100      # pilot, ~4 minutes
    python -m experiments.cf_download --target 1000    # full download, ~4 hours
"""
import argparse
import csv
import datetime as dt
import random
from collections import Counter
from pathlib import Path

from src.codeforces import CACHE_DIR, contest_list, newcomers, rating_history

ROUND_TYPES = ("Div. 2", "Div. 3", "Div. 4", "Educational")


def unix(date):
    return int(dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc).timestamp())


def sample_candidates(start, end, n_contests, seed):
    """Shuffled (contest_id, contest_time, handle) of newcomers in random rounds."""
    rounds = [c for c in contest_list()
              if c["phase"] == "FINISHED" and unix(start) <= c["startTimeSeconds"] < unix(end)
              and any(t in c["name"] for t in ROUND_TYPES)]
    rng = random.Random(seed)
    rng.shuffle(rounds)
    print(f"{len(rounds)} rounds between {start} and {end}, using {n_contests} rated ones")
    rows, used = [], 0
    for c in rounds:            # in random order, skipping rounds that were not rated
        if used == n_contests:
            break
        info = newcomers(c["id"])
        if info["n_rated"] == 0:
            print(f"  skipped (not rated): {c['name']}")
            continue
        used += 1
        print(f"  [{used}/{n_contests}] {c['name']}: {info['n_rated']} rated, "
              f"{len(info['newcomers'])} newcomers")
        rows += [(c["id"], c["startTimeSeconds"], h) for h in info["newcomers"]]
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--contests", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--users", type=int, default=0,
                        help="download the histories of the first USERS candidates")
    parser.add_argument("--target", type=int, default=0,
                        help="instead of --users: go on until TARGET kept users have "
                             "at least --min-contests rated contests")
    parser.add_argument("--min-contests", type=int, default=30,
                        help="K + N: 20 input contests + 10 for the label")
    args = parser.parse_args()

    rows = sample_candidates(args.start, args.end, args.contests, args.seed)
    out = CACHE_DIR / "candidates.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["contest_id", "contest_time", "handle"])
        writer.writerows(rows)
    print(f"{len(rows)} candidates saved to {out}")

    if args.users or args.target:
        todo = rows if args.target else rows[:args.users]
        lengths, problems, enough = [], Counter(), 0
        for i, (contest_id, _, handle) in enumerate(todo, 1):
            if args.target and enough >= args.target:
                break
            try:
                history = rating_history(handle)
            except RuntimeError as err:      # e.g. renamed or deleted account
                problems["not found"] += 1
                print(f"  skipped: {err}")
                continue
            if not history or history[0]["contestId"] != contest_id:
                problems["round is not their first"] += 1
                continue
            lengths.append(len(history))
            enough += len(history) >= args.min_contests
            if i % 100 == 0:
                print(f"  {i} histories, {enough} with at least {args.min_contests} contests")
        seen = len(lengths) + sum(problems.values())
        print(f"\n{len(lengths)} of {seen} candidates kept; dropped: {dict(problems)}")
        for k in (1, 5, 10, 20, 30, 50):
            n = sum(x >= k for x in lengths)
            print(f"  at least {k:>2} rated contests: {n:>5} ({n / max(len(lengths), 1):.0%})")


if __name__ == "__main__":
    main()
