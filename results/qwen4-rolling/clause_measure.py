"""Offline contact and control checks for table edits. No model calls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from clause import BOTH, CASES, EDITS, PLAN_SHA
from contact import free_joints
from reaction_measure import compare, trial
from tail_contacts import inspect
from tail_goals import BOWL
from world import make_env


def run(a):
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    plan = json.loads(a.plan.read_text())
    records = {}
    for folder, names in [(a.folder, EDITS), (a.baseline, ("keep", "now"))]:
        for line in (folder / "episodes.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = r["index"], r["arm"]
            if key[0] not in CASES or key[1] not in names:
                continue
            assert key not in records
            records[key] = folder, r
    assert len(records) == len(CASES) * len(BOTH)
    values = []
    for i in CASES:
        item = plan[i]
        with np.load(
            a.data / item["folder"] / "physics" / (item["key"] + "_physics.npz"),
            allow_pickle=False,
        ) as z:
            init = z["sim"][-1]
        with Image.open(a.frames / f"{i:03d}.png") as im:
            digest = hashlib.sha256(im.tobytes()).hexdigest()
        env = make_env(item["task"], 10, False)
        traces = {}
        try:
            q = free_joints(env)[BOWL + "_joint0"]
            for name in BOTH:
                folder, r = records[i, name]
                data, report = trial(env, i, r, folder, digest, init)
                traces[name] = data
                assert report["second_sentence"] == (
                    None if name in ("keep", "alone") else 0
                )
                assert len(set(data["positions"])) == 1
                report["positions"] = int(data["positions"][0])
                if name != "keep":
                    report["comparison"] = compare(traces["keep"], data, 0)
                with np.load(folder / f"{i:03d}_{name}.npz", allow_pickle=False) as z:
                    motion = z["motion"]
                event = inspect(env, i, motion)
                pos = motion[:, q][:, :3]
                report["contact"] = event
                report.pop("contacts", None)
                report["peak_displacement_mm"] = round(
                    float(np.linalg.norm(pos - pos[0], axis=1).max() * 1000), 3
                )
                report["max_lift_mm"] = round(
                    float((pos[:, 2] - pos[0, 2]).max() * 1000), 3
                )
                values.append(report)
            print("SCORED", i, len(traces), flush=True)
        finally:
            env.close()
    a.out.write_text(
        json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "plan": "plan.json",
        "frames": "observe_frames",
        "folder": "clause_motion",
        "baseline": "reaction",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
