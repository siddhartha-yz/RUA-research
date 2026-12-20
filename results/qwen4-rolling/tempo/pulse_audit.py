"""Independent re-execution and optional camera verification at the five fixed times."""

import argparse
import json
from pathlib import Path

import numpy as np
from demos import pixels
from pulse_task import Display
from replay import play


class Check(Display):
    def record(self, observation):
        if self.see and self.n in self.sample_times:
            self.pics.append(np.concatenate(pixels(observation), axis=1))

    def reset(self, initial):
        self.pics = []
        obs = super().reset(initial)
        self.record(obs)
        return obs

    def step(self, u):
        obs, flags = super().step(u)
        self.record(obs)
        return obs, flags


def run(a):
    rows = []
    for p in a.sources:
        if p.is_dir():
            rows += sorted(
                q.with_suffix("")
                for q in p.rglob("*.json")
                if q.with_suffix(".npz").exists()
            )
        else:
            rows += [p.with_suffix("")]
    assert rows
    table = Check(a.movie or a.rgb)
    table.see = a.movie or a.rgb
    table.sample_times = (0, 40) if a.two_views else (0, 10, 20, 30, 40)
    try:
        for j, src in enumerate(rows):
            if j % a.workers != a.rank:
                continue
            dest = a.out / src
            assert not src.is_absolute() and ".." not in src.parts
            if dest.with_suffix(".json").is_file():
                continue
            r = json.loads(src.with_suffix(".json").read_bytes())
            table.configure(r["windows"], r["colors"], r["tint"])
            # Counterfactual replays contain physical states and actions,
            # but no live RGB archive or real-time query schedule.
            score = play(
                table,
                src,
                50,
                dest if a.movie else None,
                a.size,
                record_pixels=a.movie and "method" not in r,
                overview=a.overview,
            )
            if table.see and "views" in r:
                with np.load(src.with_suffix(".npz")) as f:
                    ref = f["samples"]
                assert len(table.pics) == len(ref) == len(table.sample_times)
                score["sample_errors"] = [
                    int(np.count_nonzero(x != y))
                    for x, y in zip(table.pics, ref, strict=True)
                ]
            score.update(windows=r["windows"], colors=r["colors"], tint=r["tint"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.with_suffix(".tmp").write_text(json.dumps(score) + "\n")
            dest.with_suffix(".tmp").replace(dest.with_suffix(".json"))
            print(
                j,
                src,
                score["success"],
                score["still"],
                score.get("sample_errors"),
                flush=True,
            )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--movie", action="store_true")
    p.add_argument("--overview", action="store_true")
    p.add_argument("--two-views", action="store_true")
    p.add_argument("--rgb", action="store_true")
    p.add_argument("--size", type=int, default=704)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
