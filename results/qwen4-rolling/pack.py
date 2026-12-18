"""Pack only the trained subset. Only the observations/ subdirectory goes to encode."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=24)
    a = ap.parse_args()
    for i in range(a.start, a.end):
        sub = f"train-{i:05d}"
        root = a.source / sub
        obs = json.loads((root / "inputs.json").read_text())
        labels = json.loads((root / "labels.json").read_text())
        dst = a.dest / sub
        dst.mkdir(exist_ok=True, parents=True)
        for name in ("observations", "targets", "physics"):
            (dst / name).mkdir(exist_ok=True)
        records = []
        for row, lab in zip(obs, labels, strict=True):
            if lab["kind"] != "direct_switch":
                continue
            key = row["id"]
            assert key == lab["id"] and len(row["new"]) == 2
            assert (
                not row["new"][0] and len(row["new"][1]) == 1 and len(row["prior"]) == 1
            )
            assert lab["determinations"][0] <= lab["tick"] * 2400
            assert lab["old_tick"] * 2400 <= lab["audio_fork"]
            for tag in ("current", "prior"):
                src = root / (key + "_" + tag + ".png")
                shutil.copyfile(src, dst / "observations" / src.name)
            phys = root / (key + "_physics.npz")
            with np.load(phys) as z:
                assert np.allclose(lab["state"], z["paths"][0, 0])
                assert np.allclose(lab["past"], z["pre_actions"][-10:])
                assert np.allclose(z["paths"][0, 0], z["paths"][1, 0])
                n = 19
                target = np.zeros((2, n, 7), np.float32)
                valid = np.zeros((2, n), bool)
                for j in range(2):
                    m = min(n, len(lab["future"][j]))
                    target[j, :m] = lab["future"][j][:m]
                    valid[j, :m] = lab["masks"][j][:m]
                assert valid[:, :10].all() and np.allclose(
                    target[:, :10], lab["actions"]
                )
                np.savez_compressed(
                    dst / "targets" / (key + ".npz"),
                    target=target,
                    valid=valid,
                    task=lab["task"],
                    demo=lab["demo"],
                    paths=z["paths"],
                    past=z["pre_actions"],
                    past_state=z["pre_state"],
                    actual=z["actual"],
                    ktick=lab["tick"],
                    btick=lab["old_tick"],
                )
            shutil.copyfile(phys, dst / "physics" / phys.name)
            records.append(
                {"id": key, "initial": row["prior"][0], "new": row["new"][1][0]}
            )
        (dst / "observations" / "inputs.json").write_text(
            json.dumps(records, sort_keys=True)
        )
        print(sub, len(records), flush=True)


if __name__ == "__main__":
    main()
