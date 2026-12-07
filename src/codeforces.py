"""Download Codeforces rating histories (experiment 3), cached in data/codeforces/.

The public API allows at most one request every two seconds
(https://codeforces.com/apiHelp), so every call waits for its turn and each
history is saved to disk the first time it is downloaded. A stopped download
can simply be started again.

One rating history is a list of RatingChange objects, one per rated contest:
contestId, contestName, handle, rank (place in the contest),
ratingUpdateTimeSeconds (unix time), oldRating, newRating.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://codeforces.com/api/"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "codeforces"
MIN_GAP = 2.1        # seconds between requests (the limit is 1 per 2 s)
RETRIES = 5

_last_call = 0.0


def api_call(method, **params):
    """Call one API method and return its 'result' field."""
    global _last_call
    url = API + method + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(RETRIES):
        wait = _last_call + MIN_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        request = urllib.request.Request(url, headers={"User-Agent": "ts-research-script"})
        try:
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    data = json.load(response)
            except urllib.error.HTTPError as err:
                # Failed calls (e.g. unknown handle) come back as HTTP 400 with a JSON body.
                data = json.load(err)
        except (OSError, ValueError) as err:
            # Network trouble (timeout, dropped connection, an HTML error page): retry.
            if attempt == RETRIES - 1:
                raise
            print(f"  {method}: {type(err).__name__}, retrying")
            time.sleep(10 * (attempt + 1))
            continue
        if data.get("status") == "OK":
            return data["result"]
        comment = data.get("comment", "")
        if "limit exceeded" not in comment.lower() or attempt == RETRIES - 1:
            raise RuntimeError(f"{method} {params}: {comment}")
        time.sleep(5 * (attempt + 1))      # called too often: back off and retry


def contest_list(cache_dir=CACHE_DIR):
    """All non-gym contests (saved once, so the sample stays the same later)."""
    path = Path(cache_dir) / "contests.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    contests = api_call("contest.list", gym="false")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contests), encoding="utf-8")
    return contests


def newcomers(contest_id, cache_dir=CACHE_DIR):
    """Users whose rating before this contest was 0, i.e. (almost always) their first
    rated contest. Holds for newcomers since 2020; before that they started at 1500."""
    path = Path(cache_dir) / "contests" / f"{contest_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        changes = api_call("contest.ratingChanges", contestId=contest_id)
    except RuntimeError as err:
        if "unavailable" not in str(err):
            raise
        changes = []            # the round was not rated (e.g. declared unrated)
    rows = {"n_rated": len(changes),
            "newcomers": [r["handle"] for r in changes if r["oldRating"] == 0]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def rating_history(handle, cache_dir=CACHE_DIR):
    """The user's rated contests, oldest first (downloaded once, then read from disk)."""
    path = Path(cache_dir) / "rating" / f"{handle}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    history = api_call("user.rating", handle=handle)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history), encoding="utf-8")
    return history
