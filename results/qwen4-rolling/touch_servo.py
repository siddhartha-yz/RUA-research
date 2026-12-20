"""Add a single optional change to the simulator's position target while a command is in progress."""

import argparse
import json
from pathlib import Path

import numpy as np

from touch_branch import modify, placements, simulate
from touch_replay import digest, instruments
from world import make_env


class Servo:
    def __init__(self, change, *, fraction=1.0):
        assert fraction in (0.5, 1.0)
        self.fraction = fraction
        self.change = change
        self.started = False
        self.offset = 0.0
        self.done = False
        self.obs = {}

    def arm(self, env, osc, count, issue, direction):
        assert not self.started and osc.interpolator_pos is None
        self.started = True
        self.sig = count
        waiting = issue * 50 - count
        assert 0 <= waiting < 50
        self.obs["wait"] = waiting * 2
        self.state = env.get_sim_state().tobytes()
        self.orientation = osc.goal_ori.tobytes()
        self.initial_goal = osc.goal_pos.tobytes()
        if waiting == 0:
            self.done = True
            return
        run = osc.run_controller

        def once():
            assert not self.done and osc.new_update
            assert (
                self.orientation == osc.goal_ori.tobytes()
                and self.initial_goal == osc.goal_pos.tobytes()
            )
            osc.run_controller = run
            # Same update as the first line of the original method.
            # Controller.update() consumes new_update and is otherwise a no-op.
            osc.update()
            assert not osc.new_update and self.state == env.get_sim_state().tobytes()
            vec = osc.goal_pos - osc.ee_pos
            length = np.linalg.norm(direction)
            if length > 1e-8:
                n = direction / length
                self.offset = max(float(vec @ n), 0.0)
                if self.change and self.offset > 0:
                    osc.goal_pos = osc.goal_pos - self.fraction * self.offset * n
                    assert (
                        abs(
                            (osc.goal_pos - osc.ee_pos) @ n
                            - (1.0 - self.fraction) * self.offset
                        )
                        < 1e-9
                    )
            assert self.orientation == osc.goal_ori.tobytes()
            self.done = True
            return run()

        osc.run_controller = once

    def finish(self, readings, commands, issue, style, direction):
        assert self.started and self.done
        self.obs["offset_mm"] = round(1000 * self.offset, 8)
        cmd = commands.astype(float)
        cmd[issue] = modify(cmd[issue], style, direction)
        self.plan = digest(cmd[issue:])
        self.before = digest(readings[: self.sig + 1])
        for key, n in (
            ("until", self.obs["wait"] // 2),
            ("i20", 10),
            ("i100", 50),
            ("i500", 250),
        ):
            a = readings[self.sig + 1 : self.sig + n + 1]
            assert len(a) == n
            self.obs[key] = round(float(a.sum() * 0.002), 9)

    def same(self, other):
        for k in (
            "state",
            "orientation",
            "initial_goal",
            "plan",
            "before",
            "sig",
            "offset",
        ):
            assert getattr(self, k) == getattr(other, k), k


def case(env, row, pair, bits, shift, prior):
    slow = Servo(False)
    fast = Servo(True)
    x, v, old = simulate(env, row, pair, bits, shift, "normal", slow)
    y, w, new = simulate(env, row, pair, bits, shift, "normal", fast)
    assert x[0] == y[0] == prior["alarm"] and x[1] == y[1] and x[3] == y[3]
    assert v == prior["normal"] and v["delta"] == w["delta"]
    slow.same(fast)
    if not slow.offset:
        assert v == w and old == new and slow.obs == fast.obs
    out = {"source": prior["source"], "trial": prior["trial"]}
    for label, t, a in [("wait", slow, v), ("now", fast, w)]:
        out[label] = {"first": a["first"], "second": a["second"], **t.obs}
    return out


def main(a):
    rows = json.loads((a.base / "pairs.json").read_text())
    idx = list(enumerate(r for r in rows if r["division"] != "train"))
    assert len(idx) == 13
    a.dest.mkdir(exist_ok=True, parents=True)
    env = task = None
    try:
        for j, row in sorted(idx, key=lambda it: (it[1]["task"], it[0])):
            path = a.dest / f"{j:02d}.json"
            if j % a.workers != a.rank or path.exists():
                continue
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
                bits = instruments(env)
            d = json.loads((a.study / f"{j:02d}.json").read_text())
            trials = []
            with np.load(
                a.base / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
            ) as pair:
                for t, prior in enumerate(d):
                    if "normal" not in prior:
                        continue
                    z = case(env, row, pair, bits, list(placements())[t], prior)
                    trials.append(z)
                    print(j, t, flush=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(trials, allow_nan=False))
            tmp.replace(path)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for name in ("base", "study", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.rank < args.workers
    main(args)
