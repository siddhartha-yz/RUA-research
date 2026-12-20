"""Derive signed value targets from actual simulator outcomes, not the size of a disturbance."""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get
from scene import frozen

from extract import read, save


def utility(b):
    # One stable delivery is worth 1. Saving one second is worth .025.
    return float(1 + (200 - b["steps"]) / 800) if b["success"] else 0.0


def collect(root, folder, count=144, path=None):
    rows = []
    thumbnail, observations, delta = [], [], []
    for layout in range(21500, 21500 + count):
        for item in (0, 2, 4, 6):
            for case in range(7):
                rel = Path(folder) / str(layout) / f"{item}-{case}"
                f = root / rel
                spec = read(f.with_suffix(".json"))
                audit = read((root / "baudit" / rel).with_suffix(".json"))
                assert (spec["layout"], spec["target"], spec["case"]) == (
                    layout,
                    item,
                    case,
                )
                assert audit["verified"] and audit["tag"] == spec["tag"]
                assert audit["actions"] == [b["control"] for b in spec["branches"]]
                assert spec["held_out"] == (layout >= 21628)
                event = spec["event"]
                with np.load(f.with_suffix(".npz")) as z:
                    a, b = z["images"], z["vectors"]
                    assert a.shape == (2, 3, 2, 32, 32, 3) and b.shape == (2, 149)
                    raw = z["actions0"]
                    before = spec["branches"][0]
                    assert frozen(raw)[:16] == before["control"]
                    for i, t in enumerate(spec["points"]):
                        new = z["actions" + str(i + 1)]
                        after = spec["branches"][i + 1]
                        assert frozen(new)[:16] == after["control"]
                        assert after["at"] == t and before["at"] is None
                        np.testing.assert_array_equal(raw[: t + 1], new[: t + 1])
                        # At t the current command has just been chosen, but
                        # the new prediction will arrive only at t+1.
                        np.testing.assert_array_equal(b[i, 75:82], raw[t])
                        np.testing.assert_array_equal(b[i, 82:89], raw[t + 1])
                        age = (t - spec["lag"]) % 7
                        assert 1 <= age <= 6 and b[i, -6:].argmax() == age - 1
                        difference = new[t + 1] - raw[t + 1]
                        rows.append(
                            {
                                "layout": layout,
                                "item": item,
                                "case": case,
                                "held_out": spec["held_out"],
                                "index": i,
                                "at": t,
                                "age": age,
                                "tag": spec["tag"],
                                "initial": spec["source"],
                                "later": t > event["tick"],
                                "moved": event["item"],
                                "side": event["direction"],
                                "onset": event["tick"],
                                "blocked": bool(
                                    event["contact"]
                                    or event["lift"]
                                    or event["overlap"]
                                ),
                                "base": before["success"],
                                "replan": after["success"],
                                "base_steps": before["steps"],
                                "replan_steps": after["steps"],
                                "base_actions": before["control"],
                                "replan_actions": after["control"],
                                "value": round(utility(after) - utility(before), 7),
                                "movement_change": round(
                                    float(np.linalg.norm(difference[:6])), 6
                                ),
                                "grip_change": bool(difference[6] != 0),
                            }
                        )
                        if path:
                            thumbnail.append(a[i])
                            observations.append(b[i])
                            delta.append(difference)
    assert len(rows) == count * 56 and len({r["tag"] for r in rows}) == 1
    if path:
        np.savez(
            path,
            images=np.stack(thumbnail),
            vectors=np.stack(observations),
            delta=np.stack(delta).astype("f"),
            reward=np.array([r["value"] for r in rows], "f"),
            tune=np.array([r["held_out"] for r in rows], bool),
            clean=np.array([not r["blocked"] for r in rows], bool),
        )
    return rows


def summarize(group):
    assert group and len(group) % 2 == 0
    pairs = list(zip(group[::2], group[1::2], strict=True))
    for x, y in pairs:
        assert (x["layout"], x["item"], x["case"], x["base_actions"]) == (
            y["layout"],
            y["item"],
            y["case"],
            y["base_actions"],
        )
        assert x["index"] == 0 and y["index"] == 1
    return {
        "n": len(pairs),
        "original": sum(x["base"] for x, _ in pairs),
        "first_time": sum(x["replan"] for x, _ in pairs),
        "second_time": sum(y["replan"] for _, y in pairs),
        "possible_gains": sum(
            not x["base"] and (x["replan"] or y["replan"]) for x, y in pairs
        ),
        "possible_losses": sum(
            x["base"] and (not x["replan"] or not y["replan"]) for x, y in pairs
        ),
        "improve": sum(not x["base"] and x["replan"] for x in group),
        "hurt": sum(x["base"] and not x["replan"] for x in group),
        "grip": sum(x["grip_change"] for x in group),
        "mean_gain": round(float(np.mean([x["value"] for x in group])), 5),
        "blocked": sum(x["blocked"] for x, _ in pairs),
    }


def report(rows):
    out = {}
    for field, value in (("train", False), ("tune", True)):
        group = [r for r in rows if r["held_out"] == value]
        if not group:
            continue
        out[field] = {}
        for key, chosen in (
            ("all", group),
            ("no_contact", [r for r in group if not r["blocked"]]),
            ("moved", [r for r in group if r["moved"] == r["item"] and r["side"] >= 0]),
            ("other", [r for r in group if r["moved"] != r["item"]]),
            ("still", [r for r in group if r["side"] < 0]),
        ):
            if chosen:
                out[field][key] = summarize(chosen)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", default="trustPairs")
    p.add_argument("--cache", type=Path)
    p.add_argument("--count", type=int, default=144)
    a = p.parse_args()
    if a.root:
        save(a.results, collect(a.root, a.folder, a.count, a.cache))
    else:
        print(
            json.dumps(
                report(get(a.results)), indent=2, sort_keys=True, allow_nan=False
            )
        )
