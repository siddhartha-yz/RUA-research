"""Check the public snapshot offline using only Python's standard library."""
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def check(value, expected, label):
    if value != expected:
        raise ValueError(f"{label} expected {expected} but found {value}")


def successes(data):
    return [row for row in data if row["success"] == "True"]


def select(data, **filters):
    return [r for r in data if all(r[key] == value for key, value in filters.items())]


def unique(data, *keys):
    index = {tuple(r[k] for k in keys): r for r in data}
    check(len(index), len(data), "unique " + ", ".join(keys))
    return index


def total(data, field):
    return round(sum(float(row[field]) for row in data), 2)


def verify_files(video_dir):
    manifest = (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        digest, name = line.split("  ", 1)
        path = (HERE / name).resolve()
        if HERE not in path.parents:
            raise ValueError("unexpected file location")
        check(sha(path), digest, name)
    videos = rows("videos.csv")
    check(len(unique(videos, "name")), 33, "video list")
    if video_dir:
        for item in videos:
            name = item["name"]
            check(Path(name).name, name, "video basename")
            path = Path(video_dir) / name
            check(path.stat().st_size, int(item["bytes"]), name)
            check(sha(path), item["sha256"], name)
    print(len(manifest), "artifacts verified,", len(videos),
          "video hashes verified" if video_dir else "videos listed, binaries not checked")


def early():
    episodes = rows("early/episodes.csv")
    actions = rows("early/actions.csv")
    check(len(episodes), 44, "including development")
    for name, counts in [("paired", (10, 8, 71)), ("confirm", (10, 9, 73))]:
        ok = successes(select(episodes, cohort=name))
        actions_used = select(actions, cohort=name, reused="False")
        check((len(select(ok, mode="base")), len(select(ok, mode="redirect")),
               len(actions_used)), counts, name)
    for folder, n, n_ok, n_requests in [("response", 300, 263, 9721), ("branch", 192, 104, 2696)]:
        data = rows(folder + "/episodes.csv")
        unique(data, "config", "seed")
        events = rows(folder + "/events.csv")
        check((len(data), len(successes(data)), len(select(events, event="request"))),
              (n, n_ok, n_requests), folder)
        if folder == "branch":
            for mode, hits in [("anticipate", (11, 14)), ("on_demand", (1, 17))]:
                batch = select(data, config=mode, family="switch")
                check(len(batch), 48, "switch")
                check(tuple(sum(r[k] == "True" for r in batch)
                            for k in ("within_300ms", "within_500ms")), hits, mode)
    subset = rows("response/fixed-subset.csv")
    check(len(subset), 60, "fixed subset")
    print("Early paired batches, 300 response runs and 192 branch runs verified")


def sequence():
    data = rows("sequence/episodes.csv")
    unique(data, "config", "seed")
    check(len(data), 192, "sequence episodes")
    check(len(rows("sequence/steps.csv")), 768, "sequence steps")
    calls = rows("sequence/calls.csv")
    check((len(calls), len(select(calls, status="accepted"))), (825, 758), "calls")
    solved = {}
    for mode, n, wall in [("serial", 47, 612.06), ("ahead1", 45, 562.59),
                          ("ahead4", 47, 544.84), ("fast", 46, 440.60)]:
        group = select(data, config=mode)
        check((len(group), len(successes(group)), total(group, "attempt_s")), (48, n, wall), mode)
        solved[mode] = {r["seed"]: float(r["attempt_s"]) for r in successes(group)}
        print(mode, f"{n}/48", wall, "s across all attempts")
    common = set.intersection(*(set(x) for x in solved.values()))
    check(len(common), 44, "four-way overlap")
    for mode, expected in [("serial", (47, 1.335, 38)), ("ahead1", (45, 0.448, 22)),
                           ("fast", (46, -2.045, 0))]:
        ids = set(solved[mode]) & set(solved["ahead4"])
        diff = [solved[mode][s] - solved["ahead4"][s] for s in ids]
        observed = (len(diff), round(statistics.mean(diff), 3), sum(x > 0 for x in diff))
        check(observed, expected, mode + " vs ahead4")
        print(mode, "minus ahead4, matched successes, mean saved seconds, faster cases", observed)
    check(len(select(data, config="ahead4", A_before_last_initial="True")), 48, "early A")
    check(len(select(data, config="ahead4", kind="stack", C_repaired_D_first="True")),
          24, "stack repairs")


def libero():
    episodes = rows("libero/live-episodes.csv")
    by_id = unique(episodes, "kind", "trial_id")
    check(len(by_id), 87, "live episodes")
    for mode, expected in [("pi", (25, 14, 455.71, 16.05)), ("r1", (25, 20, 169.82, 4.70)),
                           ("qwen", (25, 1, 2141.85, 353.60)), ("pear", (12, 12, 3425.06, 263.10))]:
        batch = select(episodes, kind=mode)
        ok = successes(batch)
        middle = statistics.median(float(r["wall"]) for r in ok)
        result = (len(batch), len(ok), total(batch, "wall"), round(middle, 2))
        check(result, expected, mode)
        print(mode, "attempts, successes, total seconds, successful median", result)
    qwen = select(episodes, kind="qwen", reason="parse_error")
    check((len(qwen), len(select(qwen, dispatches="0"))), (20, 19), "parse failures")
    keys = ("kind", "trial_id", "turn")
    requests = unique(rows("libero/live-requests.csv"), *keys)
    check(len(requests), 2301, "requests")
    check(set(requests), set(unique(rows("libero/live-control-inputs.csv"), *keys)), "input joins")
    counts, active = Counter(), Counter()
    with gzip.open(HERE / "libero/live-controls.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["kind"], r["trial_id"])
            check(int(r["step"]), counts[key], "step index")
            counts[key] += 1
            active[key] += int(float(r["moving"]))
    check(sum(counts.values()), 123848, "control steps")
    check(set(counts), set(by_id), "episode keys")
    for k, v in by_id.items():
        check((counts[k], active[k]), (int(v["all_steps"]), int(v["active"])), "control totals")
    pairs = rows("libero/sync-paired.csv")
    check(len(pairs), 25, "sync subset")
    for key, med in [("pi_wall", 7.88), ("pear_wall", 245.77)]:
        check(round(statistics.median(float(r[key]) for r in pairs), 2), med, key)
    contacts = rows("libero/verified-contacts.csv")
    ok = successes(contacts)
    check((len(contacts), len(ok), len(select(ok, goal_gripper_contact="True"))),
          (160, 119, 115), "contact coverage")
    print("Joined 2,301 requests and 123,848 control steps. Sync and contact subsets verified.")


if __name__ == "__main__":
    verify_files(sys.argv[1] if len(sys.argv) > 1 else None)
    early()
    sequence()
    libero()
