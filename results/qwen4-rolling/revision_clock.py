"""First-block wall clock only. Never block a command on a pending replacement."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from revision_run import H, Worker, alarm, checksum, displacement, read, when, write


def wait_to(target):
    while True:
        left = target - time.perf_counter_ns()
        if left <= 0:
            return
        time.sleep(left / 1e9)


def predict(w, t, raw, pose, previous, last):
    begin = time.perf_counter_ns()
    h = w.picture(raw, w.row)
    read_done = time.perf_counter_ns()
    result = w.head(w.net, h, pose, previous, last, 0.0, t)
    return result, h, begin, read_done


def timed(w, pool, k, folder):
    _, prev, last, mask, blocked, raw, pose, s = w.msg(
        "start", w.row["i"], displacement(k)
    )
    assert not mask and not blocked
    cmd = []
    action_sources = []
    states = [s]
    got = [pose]
    digests = [checksum(raw)]
    samples = []
    issued = []
    acquired = []
    pending = None
    requested = None
    completed = []
    t0 = time.perf_counter_ns() + 20_000_000
    spacing = 100_000_000
    for t in range(H):
        # The raw observation from the previous step can be computed faster
        # than real time. It is not inspected by the model until this deadline.
        wait_to(t0 + t * spacing)
        if pending is None and when(alarm(samples, w.first)) == t:
            requested = time.perf_counter_ns()
            submit = t
            pending = pool.submit(predict, w, t, raw, pose, prev, last)
            pending.add_done_callback(
                lambda job: completed.append(time.perf_counter_ns())
            )
        from_new = bool(completed)
        if from_new:
            # Callback runs only after completion. No waiting on the critical path.
            assert pending.done()
            action = pending.result()[0][t - submit]
        else:
            action = w.first[t]
        action_sources.append(from_new)
        u = action.copy()
        issued.append(time.perf_counter_ns())
        raw, x, s, bits = w.msg("act", u)
        acquired.append(time.perf_counter_ns())
        cmd.append(u)
        samples.append(bits)
        states.append(s)
        got.append(x)
        digests.append(checksum(raw))
        prev, pose, last = pose, x, u

    wait_to(t0 + H * spacing)
    finished = time.perf_counter_ns()
    assert pending is not None
    y, h, begin, reading = pending.result(timeout=120)
    # Callbacks on a finished Future might still be running at result().
    pool.submit(lambda: None).result(timeout=5)
    assert len(completed) == 1
    event = alarm(samples, w.first)
    assert when(event) == submit and event == read(folder / "keep.json")["event"]
    first = action_sources.index(True) if True in action_sources else H
    assert action_sources == [False] * first + [True] * (H - first)
    assert first >= submit
    with np.load(folder / "fresh.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(h, z["extra"])
        np.testing.assert_array_equal(y, z["plans"][1])
        assert digests[submit] == z["hashes"][submit]
    with np.load(folder / "keep.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(states[: first + 1], ref["states"][: first + 1])
        np.testing.assert_array_equal(cmd[:first], ref["actions"][:first])
        np.testing.assert_array_equal(got[: first + 1], ref["poses"][: first + 1])
        np.testing.assert_array_equal(digests[: first + 1], ref["hashes"][: first + 1])
        if first < H:
            np.testing.assert_array_equal(cmd[first:], y[first - submit : H - submit])
    matched = None
    if first == H:
        matched = "keep"
    elif first == submit + 2:
        matched = "late2"
    elif first == submit:
        matched = "fresh"
    if matched is not None:
        with np.load(folder / (matched + ".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(cmd, z["actions"][:10])
            np.testing.assert_array_equal(states, z["states"][:11])
            np.testing.assert_array_equal(got, z["poses"][:11])
            np.testing.assert_array_equal(digests, z["hashes"][:11])
            np.testing.assert_array_equal(
                np.frombuffer(b"".join(samples), np.uint8), z["switches"][:10].ravel()
            )

    def stamp(t):
        return round((t - t0) / 1e6, 5)

    return {
        "event": event,
        "submit": submit,
        "first": first,
        "request_ms": stamp(requested),
        "begin_ms": stamp(begin),
        "read_ms": stamp(reading),
        "ready_ms": stamp(completed[0]),
        "sent_ms": list(map(stamp, issued)),
        "observed_ms": list(map(stamp, acquired)),
        "end_ms": stamp(finished),
        "match": matched,
    }


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    rows = [r for r in read(a.base / "input/pairs.json") if r["division"] != "train"]
    a.dest.mkdir(parents=True, exist_ok=True)
    w = Worker(a)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda: torch.cuda.current_device()).result()
            for i, r in enumerate(rows):
                root = a.check / f"{r['i']:03d}"
                selected = [
                    k
                    for k in range(8)
                    if read(root / f"{k:02d}/keep.json").get("event") is not None
                ]
                if not selected:
                    continue
                w.prepare(r, a.tag, a.check)
                for k in selected:
                    dest = a.dest / f"{i:02d}-{k}.json"
                    if dest.exists():
                        continue
                    v = timed(w, pool, k, root / f"{k:02d}")
                    write(dest, {"source": i, "trial": k, **v})
                    print(
                        i,
                        k,
                        v["submit"],
                        v["first"],
                        round(v["ready_ms"] - v["request_ms"], 3),
                        flush=True,
                    )
    finally:
        w.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for f in ["base", "check", "dest"]:
        p.add_argument(f, type=Path)
    p.add_argument("--tag", default="w8")
    p.add_argument("--lead", type=int, default=6)
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--simulator", type=Path, default=os.getenv("LP"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    main(p.parse_args())
