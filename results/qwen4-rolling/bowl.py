"""Trace the table-set-down intervention, identified from the earlier public film."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contact", type=Path, default=Path("contact.json"))
    p.add_argument("--restored", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert (
        json.loads((a.restored / "settings.json").read_text())["gripper"] == "history"
    )
    branches = json.loads(a.contact.read_text())["branches"]
    result = {}
    for r in branches:
        if r["index"] == 2 and r["branch"] == 1:
            key = r["commands"] + "_" + r["gripper"]
            result[key] = {
                k: r[k] for k in ["bowl_xyz_mm", "bowl_z_mm", "gap_mm", "grip_cmd"]
            }
            if key == "recorded_reset":
                assert r["max_abs_state_delta_vs_film"] < 1.0e-8
    for row in map(json.loads, (a.restored / "live.jsonl").read_text().splitlines()):
        if row["index"] != 2 or row["branch"] != 1:
            continue
        tag = row["mode"].replace("/", "_")
        assert row["label"] == "002_" + tag + "_1"
        with np.load(a.restored / (row["label"] + ".npz")) as z:
            m = z["motion"]
        assert m.shape == (51, 51) and np.isclose(
            m[0, 12] * 1e3, result["expert_history"]["bowl_z_mm"][0]
        )
        result[tag] = {
            "bowl_xyz_mm": (m[::5, 10:13] * 1e3).round(4).tolist(),
            "bowl_z_mm": (m[:, 12] * 1e3).round(4).tolist(),
            "gap_mm": ((m[:, 8] - m[:, 9]) * 1e3).round(4).tolist(),
            "grip_cmd": np.round([s["action"][6] for s in row["steps"]], 5).tolist(),
            "applied_ms": next(
                (
                    s["applied"]
                    for s, d in zip(row["steps"], row["compute"], strict=True)
                    if d["version"] >= 0 and not s["missed"]
                ),
                None,
            ),
        }
    zero = result["expert_history"]["bowl_z_mm"][0]
    for k, r in result.items():
        xyz = np.array(r["bowl_xyz_mm"])
        assert len(r["bowl_z_mm"]) == 51 and len(r["gap_mm"]) == 51
        assert np.isclose(zero, xyz[0, 2])
        r["dz_100_mm"] = round(xyz[1, 2] - xyz[0, 2], 4)
        r["dxyz_1000_mm"] = (xyz[-1] - xyz[0]).round(4).tolist()
        print(k, r["dz_100_mm"], r["dxyz_1000_mm"], min(r["grip_cmd"]))
    for mode in ["recorded", "expert"]:
        assert (
            result[mode + "_reset"]["grip_cmd"] == result[mode + "_history"]["grip_cmd"]
        )
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
