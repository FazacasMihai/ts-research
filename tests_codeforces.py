"""Checks for src/cf_tasks.py on small made-up rating histories (no download)."""
import numpy as np

from src.cf_tasks import DAY, label_active, label_rise, series


def history(ratings, days):
    """Made-up history: rating after each contest, day of each contest."""
    rows, old = [], 0
    for i, (r, d) in enumerate(zip(ratings, days)):
        rows.append({"contestId": i, "rank": 10 * (i + 1), "oldRating": old,
                     "newRating": r, "ratingUpdateTimeSeconds": 1_600_000_000 + d * DAY})
        old = r
    return rows


# Series: 3 channels, times in days from the first contest, values from the first k only.
h = history([500, 800, 900, 850, 1000], [0, 3, 10, 30, 31])
values, t = series(h, k=4)
assert values.shape == (3, 4) and t.shape == (4,)
assert np.allclose(t, [0, 3, 10, 30])
assert np.allclose(values[0], [500, 800, 900, 850])        # rating after
assert np.allclose(values[1], [500, 300, 100, -50])        # change
assert np.allclose(values[2], np.log1p([10, 20, 30, 40]))  # log(1 + place)

# Rise: compares contest k with contest k + n, needs k + n contests.
h = history([1000, 1100, 1050, 1150, 1200], range(5))
assert label_rise(h, k=2, n=3) == 1        # 1100 -> 1200: +100
assert label_rise(h, k=1, n=3) == 1        # 1000 -> 1150
assert label_rise(h, k=3, n=2) == 1        # 1050 -> 1200: +150
assert label_rise(h, k=3, n=2, rise=200) == 0
assert label_rise(h, k=3, n=3) is None     # only 5 contests
h2 = history([1000, 1100, 1150, 1199], range(4))
assert label_rise(h2, k=2, n=2) == 0       # 1100 -> 1199: +99

# Active: next contest within `days` days of contest k.
h = history([1, 2, 3, 4], [0, 10, 20, 100])
late = 1_600_000_000 + 1000 * DAY            # downloaded long after
assert label_active(h, late, k=2, days=90) == 1          # day 10 -> day 20
assert label_active(h, late, k=3, days=90) == 1          # day 20 -> day 100 (80 days)
assert label_active(h, late, k=3, days=60) == 0          # 80 > 60
assert label_active(h, late, k=4, days=90) == 0          # no more contests
assert label_active(h, late, k=5, days=90) is None       # too few contests
early = 1_600_000_000 + 150 * DAY            # downloaded 50 days after the last one
assert label_active(h, early, k=4, days=90) is None      # cannot know yet
assert label_active(h, early, k=4, days=40) == 0         # window already over
assert label_active(h, early, k=2, days=90) == 1         # known even if recent
assert label_active(h, late, k=3) == 0                   # default window: 30 days < 80

print("All Codeforces task checks passed.")
