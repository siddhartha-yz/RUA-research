"""How much is still changeable after the first sample? Do not change even one high-level action."""

import argparse
import json
from pathlib import Path

import numpy as np

from touch_branch import placements, simulate
from touch_replay import digest, instruments
from touch_servo import Servo
from world import make_env


class Measure(Servo):
    def finish(self, readings, commands, issue, style, direction):
        assert style == "keep"
        assert self.started == self.done == (issue is not None)
        self.readings = readings
        self.plan = digest(commands)
        if self.started:
            self.before = digest(readings[: self.sig + 1])
            self.obs["offset_mm"] = round(float(self.offset * 1000), 8)

    def outcome(self, v, start):
        assert v["first"] and v["delta"] == 0
        # Include the triggering step when measuring peak. Exclude it from the 100 ms that follow.
        window = self.readings[start : start + 50]
        after = self.readings[start + 1 : start + 51]
        assert len(window) == len(after) == 50
        return {
            "success": v["second"],
            "peak": round(float(window.max()), 9),
            "peak_at": 2 * int(window.argmax()),
            "i100": round(float(after.sum() * 0.002), 9),
        }


def trial(env, row, pair, bits, d, prior):
    assert prior["mm"] == d[0] and not prior["excluded"]
    out = {k: prior[k] for k in ("source", "trial", "mm")}
    same_plan = digest(pair["a1"])
    index = None
    for steps, label in [(1, "single"), (10, "sustained")]:
        ref = Measure(False)
        signal, v, key = simulate(
            env, row, pair, bits, d, "keep", ref, confirm_steps=steps
        )
        assert ref.plan == same_plan
        assert all(v[k] == prior["keep"][k] for k in ("first", "second"))
        if steps == 1:
            out["first"] = signal[0] if ref.started else None
            if not ref.started:
                assert prior["alarm"] is None or prior["alarm"] > 0
                out["keep"] = {"success": v["second"]}
                return out
            index = ref.sig
            out["keep"] = ref.outcome(v, index)
            original = key
            raw = ref.readings
        else:
            assert (
                signal[0] == prior["alarm"] and v == prior["keep"] and key == original
            )
            np.testing.assert_array_equal(raw, ref.readings)
            if not ref.started:
                return out
            assert ref.sig >= index + 9
        assert index is not None
        result = {"alarm": signal[0], **ref.obs}
        assert result["wait"] == (-signal[0]) % 100
        for fraction, k in [(0.5, "half"), (1.0, "full")]:
            changed = Measure(True, fraction=fraction)
            sig, w, new = simulate(
                env, row, pair, bits, d, "keep", changed, confirm_steps=steps
            )
            # At this point the paths may have diverged inside a command period.
            assert sig[:2] == signal[:2] and sig[3] == signal[3]
            ref.same(changed)
            assert ref.obs == changed.obs
            if not ref.offset:
                assert new == key and v == w
                np.testing.assert_array_equal(ref.readings, changed.readings)
            result[k] = changed.outcome(w, index)
            if changed.sig - index >= 50:
                assert out["keep"] == result[k]
        out[label] = result
    return out


def main(a):
    rows = json.loads((a.base / "pairs.json").read_text())
    idx = list(enumerate(r for r in rows if r["division"] != "train"))
    assert len(idx) == 13
    a.dest.mkdir(exist_ok=True, parents=True)
    env = task = None
    try:
        for j, row in sorted(idx, key=lambda it: (it[1]["task"], it[0])):
            target = a.dest / f"{j:02d}.json"
            if j % a.workers != a.rank or target.exists():
                continue
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
                bits = instruments(env)
            reference = json.loads((a.diag / f"{j:02d}.json").read_text())
            output = []
            with np.load(
                a.base / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
            ) as pair:
                for k, d in enumerate(placements()):
                    assert (reference[k]["source"], reference[k]["trial"]) == (j, k)
                    output.append(trial(env, row, pair, bits, d, reference[k]))
                    print(j, k, output[-1]["first"], flush=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(output, allow_nan=False))
            tmp.replace(target)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for name in ("base", "diag", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    args = p.parse_args()
    assert 0 <= args.rank < args.workers
    main(args)
