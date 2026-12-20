"""Verified film source, including the 50 neutral ticks *after* the timed trial."""

import argparse
import json
from pathlib import Path

import numpy as np
from demos import store
from PIL import Image
from pulse_audit import Check
from replay import observer, play
from scene import NEUTRAL


def run(a):
    table = Check(True)
    table.sample_times = (0, 10, 20, 30, 40)
    table.see = True
    try:
        for j, f in enumerate(a.sources):
            if j % a.workers != a.rank:
                continue
            assert not f.is_absolute() and ".." not in f.parts
            row = json.loads(f.with_suffix(".json").read_bytes())
            audit = json.loads((a.audit / f).with_suffix(".json").read_bytes())
            assert not row["overruns"] and row["goal"] in (3, 4)
            table.configure(row["windows"], row["colors"], row["tint"])
            dest = a.out / f
            r = play(table, f, 0, dest, 736, record_pixels=True, overview="front")
            with np.load(f.with_suffix(".npz")) as z:
                if "samples" in z:
                    np.testing.assert_array_equal(z["samples"], np.array(table.pics))
                u = NEUTRAL.copy()
                u[-1] = z["actions"][-1, -1]
            start = table.xyz()[1]
            extra = []
            if r["success"]:
                for _ in range(50):
                    _, flags = table.step(u)
                    pos = table.xyz()[1]
                    extra.append(
                        [
                            int(flags[9 + r["goal"]]),
                            int(flags[4 + r["goal"]]),
                            round(1000 * float(np.linalg.norm(pos - start)), 3),
                            round(1000 * float(pos[2] - start[2]), 3),
                        ]
                    )
                    frame = observer(table.sim, 736, front=True)
                    Image.fromarray(frame[::-1].copy()).save(
                        dest / f"{table.n:04d}.jpg", quality=94, subsampling=0
                    )
            assert sum(x[0] for x in extra) == audit["still"]
            r.update(
                extra=extra,
                more=len(extra),
                still=audit["still"],
                max_drift_mm=audit["max_drift_mm"],
                last=audit["last"],
            )
            store(dest, r, None)
            print(
                f,
                r["camera_differences"],
                r["motor_differences"],
                r["still"],
                extra[-1:] if extra else [],
                flush=True,
            )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--audit", type=Path, default=Path("audit"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
