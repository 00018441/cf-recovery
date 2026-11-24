"""Download the coursework dataset from the official Codeforces API

Handles are replaced by integer user_id values; the handle -> user_id mapping goes to data/private/
"""

import csv
import gzip
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://codeforces.com/api/"
WINDOW_START = "2025-10-01"
WINDOW_END = "2026-10-12"  # exclusive
KEEP_TYPES = {"CONTESTANT", "OUT_OF_COMPETITION"}
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PRIVATE = ROOT / "data" / "private"
CACHE = ROOT / "data" / "cache"


def call(method, **params):
    """Returns (result, None) on success or (None, error) on failure."""
    url = API + method + ("?" + urllib.parse.urlencode(params) if params else "")
    error = None

    for _ in range(3):
        # the API allows one request per 2 seconds
        time.sleep(2)

        try:
            with urllib.request.urlopen(url, timeout=300) as resp:
                return json.load(resp)["result"], None
        except Exception as e:
            error = str(e)

    return None, error


def epoch(day):
    return datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def select_contests():
    contests, error = call("contest.list", gym="false")
    if contests is None:
        raise SystemExit(f"contest.list failed: {error}")

    lo, hi = epoch(WINDOW_START), epoch(WINDOW_END)
    picked = [
        c
        for c in contests
        if c["phase"] == "FINISHED"
        and c["type"] == "CF"
        and "Div. 2" in c["name"]
        and "Div. 1" not in c["name"]
        and lo <= c.get("startTimeSeconds", 0) < hi
    ]

    return sorted(picked, key=lambda c: (c["startTimeSeconds"], c["id"]))


def party(author):
    return "+".join(sorted(m["handle"] for m in author["members"]))


def download_round(cid):
    changes, reason = call("contest.ratingChanges", contestId=cid)
    if not changes:
        return {"skipped": reason or "no rating changes (unrated round)"}

    status, reason = call("contest.status", contestId=cid)
    if status is None:
        return {"skipped": f"contest.status: {reason}"}

    problems, subs = {}, []
    for s in status:
        author = s["author"]
        if author["participantType"] not in KEEP_TYPES:
            continue

        p = s["problem"]
        problems.setdefault(
            p["index"],
            [
                p.get("name"),
                p.get("rating"),
                p.get("points"),
                ";".join(p.get("tags", [])),
            ],
        )
        subs.append(
            [
                s["id"],
                party(author),
                author["participantType"],
                p["index"],
                s["relativeTimeSeconds"],
                s["creationTimeSeconds"],
                s.get("verdict"),
                s.get("testset"),
                s.get("passedTestCount"),
                s.get("timeConsumedMillis"),
                s.get("memoryConsumedBytes"),
                s["programmingLanguage"],
            ]
        )
    subs.sort(key=lambda r: r[0])

    return {
        "problems": problems,
        "submissions": subs,
        "rating_changes": [
            [
                r["handle"],
                r["rank"],
                r["oldRating"],
                r["newRating"],
                r["ratingUpdateTimeSeconds"],
            ]
            for r in changes
        ],
    }


def fetch_round(contest):
    """Download one round, or read it from the cache if exists."""
    path = CACHE / f"{contest['id']}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)

    out = download_round(contest["id"])
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    tmp.replace(path)

    return out


class Table:
    def __init__(self, path, header):
        self.path, self.rows = path, 0
        if path.suffix == ".gz":
            self._file = open(
                path, "wb"
            )  # GzipFile does not close a file object it was given
            self._f = io.TextIOWrapper(
                gzip.GzipFile(filename="", fileobj=self._file, mode="wb", mtime=0),
                encoding="utf-8",
                newline="",
            )
        else:
            self._file, self._f = None, open(path, "w", encoding="utf-8", newline="")
        self._w = csv.writer(self._f, lineterminator="\n")
        self._w.writerow(header)

    def write(self, row):
        self._w.writerow(["" if v is None else v for v in row])
        self.rows += 1

    def close(self):
        self._f.close()
        if self._file is not None:
            self._file.close()
        return {
            "rows": self.rows,
            "bytes": self.path.stat().st_size,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
        }


def main():
    for d in (RAW, PRIVATE, CACHE):
        d.mkdir(parents=True, exist_ok=True)

    contests = select_contests()
    print(f"{len(contests)} candidate rounds in [{WINDOW_START}, {WINDOW_END})")

    rounds, skipped = [], {}
    for c in contests:
        data = fetch_round(c)
        if "skipped" in data:
            skipped[c["id"]] = {"name": c["name"], "reason": data["skipped"]}
            print(f"  {c['id']} skipped: {data['skipped']}")
        else:
            rounds.append((c, data))
            print(
                f"  {c['id']} {time.strftime('%Y-%m-%d', time.gmtime(c['startTimeSeconds']))} "
                f"{len(data['submissions'])} submissions, {len(data['rating_changes'])} rated"
            )

    user_ids = {}
    uid = lambda handle: user_ids.setdefault(handle, len(user_ids) + 1)
    t_contests = Table(
        RAW / "contests.csv", ["contest_id", "name", "start_time", "duration_s"]
    )
    t_problems = Table(
        RAW / "problems.csv",
        ["contest_id", "problem_index", "name", "rating", "points", "tags"],
    )
    t_changes = Table(
        RAW / "rating_changes.csv.gz",
        [
            "contest_id",
            "user_id",
            "rank",
            "old_rating",
            "new_rating",
            "rating_update_time",
        ],
    )
    t_subs = Table(
        RAW / "submissions.csv.gz",
        [
            "submission_id",
            "contest_id",
            "user_id",
            "participant_type",
            "problem_index",
            "relative_time_s",
            "creation_time",
            "verdict",
            "testset",
            "passed_test_count",
            "time_ms",
            "memory_bytes",
            "language",
        ],
    )
    for c, data in rounds:
        cid = c["id"]
        t_contests.write([cid, c["name"], c["startTimeSeconds"], c["durationSeconds"]])
        for index in sorted(data["problems"]):
            t_problems.write([cid, index, *data["problems"][index]])
        for handle, *rest in data["rating_changes"]:
            t_changes.write([cid, uid(handle), *rest])
        for sid, handle, *rest in data["submissions"]:
            t_subs.write([sid, cid, uid(handle), *rest])

    manifest = {
        "source": "Codeforces API, https://codeforces.com/apiHelp",
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": [WINDOW_START, WINDOW_END],
        "rounds": len(rounds),
        "users": len(user_ids),
        "skipped_rounds": skipped,
        "files": {
            t.path.name: t.close() for t in (t_contests, t_problems, t_changes, t_subs)
        },
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with open(PRIVATE / "handle_map.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["user_id", "handle"])
        w.writerows((i, h) for h, i in user_ids.items())

    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    for name, info in manifest["files"].items():
        print(f"{name}: {info['rows']} rows, {info['bytes']} bytes")


if __name__ == "__main__":
    main()
