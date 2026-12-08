"""Experiment 3: turn Codeforces rating histories into classification series.

Input of every task: a user's first K rated contests as a series with
3 channels and uneven times (days since their first rated contest):
    rating after the contest, rating change in the contest, log(1 + place).

Two labels, both decided only by what happens after contest K:
    rise:   rating after contest K + N minus rating after contest K >= RISE
            (needs at least K + N contests);
    active: a (K+1)-th rated contest within DAYS days of contest K.
            Users with no such contest whose K-th contest is less than DAYS
            days before their history was downloaded are left out, because
            their label cannot be known yet.
"""
import numpy as np

K = 20          # input contests
N = 10          # contests looked at for the 'rise' label
RISE = 100      # rating points
DAYS = 30       # window for the 'active' label (90 at first: only 8.7% inactive)
DAY = 86400     # seconds


def series(history, k=K):
    """Values (3, k) and times (k,) in days since the first contest."""
    first = history[:k]
    rating = [r["newRating"] for r in first]
    change = [r["newRating"] - r["oldRating"] for r in first]
    place = [np.log1p(r["rank"]) for r in first]
    t = np.array([r["ratingUpdateTimeSeconds"] for r in first], dtype=float)
    return np.array([rating, change, place], dtype=float), (t - t[0]) / DAY


def label_rise(history, k=K, n=N, rise=RISE):
    """1 if the rating went up by at least `rise` from contest k to contest k + n,
    None if the user has fewer than k + n contests."""
    if len(history) < k + n:
        return None
    return int(history[k + n - 1]["newRating"] - history[k - 1]["newRating"] >= rise)


def label_active(history, observed_until, k=K, days=DAYS):
    """1 if contest k + 1 came within `days` days of contest k, 0 if not, None if
    the user has fewer than k contests or the window was not over at download time.
    observed_until: unix time when the history was downloaded."""
    if len(history) < k:
        return None
    end = history[k - 1]["ratingUpdateTimeSeconds"] + days * DAY
    if len(history) > k and history[k]["ratingUpdateTimeSeconds"] <= end:
        return 1
    if observed_until < end:
        return None
    return 0
