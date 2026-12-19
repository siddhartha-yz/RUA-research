"""Audit the closed-loop run *after* execution. Never read reference actions in control."""

import argparse
import json
from pathlib import Path

import numpy as np

from same_h_report import choice, dump, load


def check(out, capture, baseline, tables):
    d = load(tables)
    recs = [json.loads(r) for r in (out / "monitor.jsonl").read_text().splitlines()]
    assert len(recs) == len(d["milk"]) == 130
    check = {}
    with (
        np.load(out / "sim.npz", allow_pickle=False) as actual,
        np.load(baseline / "016_now.npz", allow_pickle=False) as expected,
    ):
        assert (
            set(actual.files)
            == set(expected.files)
            == {"poses", "motion", "physics_dt", "dt"}
        )
        for k in actual.files:
            assert np.array_equal(actual[k], expected[k]), k
        check["sim_states_exact"] = len(actual["motion"])
        check["robot_states_including_final_exact"] = len(actual["poses"])
    with (
        np.load(out / "policy.npz", allow_pickle=False) as actual,
        np.load(baseline / "016_now_policy.npz", allow_pickle=False) as expected,
    ):
        for k in ("actions", "states", "last", "digests"):
            assert np.array_equal(actual[k], expected[k]), k
            check[k + "_exact"] = len(actual[k])
        assert expected["words"].all() and expected["actions"].shape == (130, 7)
        original = expected["first"]
        last = actual["last"]
    sample_count = 0
    for j, (m, r) in enumerate(zip(d["milk"], recs, strict=True)):
        tag = f"live_{j:03d}"
        assert r["tag"] == tag and r["j"] == m["j"] == j
        assert r["mode"] == "name" and r["forced"] == 9 and 0 < r["generated"] <= 4
        assert r["exact_logits"]
        with np.load(capture / (tag + ".npz"), allow_pickle=False) as z:
            assert z["mismatched"] == z["max_error"] == 0
            assert z["n"] == r["n"] and z["top"] == z["alt_top"] == m["top"]
            if j == 0:
                assert np.array_equal(z["h"], original)
            assert np.array_equal(z["h"][0], last[j])
            if "answer" in m:
                sample_count += 1
                previous = "name_016_1" if not j else f"milk_{j:03d}"
                with np.load(
                    capture / (previous + ".npz"), allow_pickle=False
                ) as offline:
                    assert np.array_equal(z["h"], offline["h"])
        assert r["start_ns"] <= r["ready_ns"] <= r["sent_ns"]
        if j:
            assert r["start_ns"] >= recs[j - 1]["received_ns"]
        m["live_answer"] = choice(r["text"], ("milk", "cream cheese"))
        m["command_ms"] = round((r["sent_ns"] - r["start_ns"]) * 1e-6, 3)
        m["response_ms"] = round((r["received_ns"] - r["start_ns"]) * 1e-6, 3)
        m["before_response"] = r["sent_ns"] < r["received_ns"]
    assert sample_count == 20
    check["sampled_full_feature_matches"] = sample_count
    check["exact_native_logits"] = len(recs)
    d["control"] = check
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "capture", "baseline", "tables", "save"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    args = p.parse_args()
    obj = check(args.out, args.capture, args.baseline, args.tables)
    print(obj["control"])
    dump(args.save, obj)
