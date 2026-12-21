"""Move one real final hidden state across paired questions, never the timing or pixels.

The original session and the motor run are both required. In particular the
operation never uses a donor's early arm decision or its candidate trajectory.
A swap is a causal diagnostic, not an online policy.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from motor_map import Latent
from pulse_task import Display
from scene import NEUTRAL, frozen

from extract import read

MODES = ("identical", "first_light", "second_light", "numbers", "both_lights", "drop")


def donor(pair, method):
    k = pair % 5
    if method in ("identical", "drop"):
        return pair
    if method == "numbers":
        return (pair + 5) % 10
    assert k < 4
    return (
        pair - k + (k ^ {"first_light": 2, "second_light": 1, "both_lights": 3}[method])
    )


def load(path, head):
    r = read(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz")) as z:
        hs = z["activations"]
    signals = {}
    for x, h in zip(r["signals"], hs, strict=True):
        kind = x["stage"]
        v, s = head(kind, h)
        np.testing.assert_array_equal(v, x["value"])
        assert abs(s - x["score"]) < 0.0001
        if x["active"]:
            assert kind not in signals and x["tick"] < r["steps"]
            signals[kind] = (x["tick"], h, v)
    assert r["chunk"] == 4 and r["limit"] == 240
    return r, signals


def play(t, net, head, f, info, other, mode):
    r, ev = info
    alt, d = other
    if mode != "identical" and ("dest" not in ev or "dest" not in d):
        return None, None
    assert all(
        r[k] == alt[k]
        for k in (
            "case",
            "layout",
            "split",
            "init",
            "start",
            "image",
            "spread",
            "weights",
            "readout",
            "windows",
            "tint",
            "seed",
            "kind",
        )
    )
    assert (r["goal"] == alt["goal"]) == (mode in ("identical", "drop", "both_lights"))
    assert alt["pair"] == donor(r["pair"], mode)
    assert r["views"][0] == alt["views"][0]
    used = {}
    if "pick" in ev:
        used[ev["pick"][0]] = ev["pick"][2]
    cut = ev["dest"][0] if "dest" in ev else r["steps"]
    sent = None
    if mode != "drop" and "dest" in d:
        # Reproject the other session's 2-by-2048 values locally.
        sent, _ = head("dest", d["dest"][1])
        np.testing.assert_array_equal(sent, d["dest"][2])
        assert cut > max(used, default=0)
        used[cut] = sent
    n = r["steps"]
    end = n if mode == "identical" else 240
    same = n if mode == "identical" else cut
    assert 40 <= same <= n
    return execute(t, net, f, r, alt, mode, used, sent, cut, same, end)


def execute(t, net, f, r, alt, mode, used, sent, cut, same, end, veto=None):
    """Replay one fixed delivery schedule. After the cut new motor requests
    use live images; a previously unobserved request takes one tick.
    """
    n = r["steps"]
    assert 0 <= same <= n <= end <= 240
    with np.load(f.with_suffix(".npz")) as z:
        init, poses, orig, trace, calls, rgb = [
            z[k]
            for k in ("initial", "states", "actions", "trace", "calls", "motor_rgb")
        ]
    assert n == len(orig) and len(rgb) == len(calls)
    schedule = {int(i): int(v - i) for i, v in calls[:, :2]}
    assert all(v >= 1 for v in schedule.values())
    t.configure(r["windows"], r["colors"], r["tint"])
    obs = t.reset(init)
    past = None
    prev = NEUTRAL.copy()
    queue = []
    pending = None
    generation = -1
    x = None
    j = 0
    states = [t.snapshot()]
    flags = []
    cmds = []
    restored = []
    g, y = r["goal"], alt["goal"]
    for i in range(end):
        if i in used:
            queue.clear()
            generation += 1
            x = used[i]
        if pending and pending[0] <= i:
            if pending[1] == generation:
                queue.extend(pending[2])
            pending = None
        packet, past = form(obs, past, prev, x if x is not None else np.zeros(7, "f"))
        if x is not None and len(queue) <= 1 and not pending:
            if i < same:
                assert j < len(calls) and calls[j, 0] == i
            if i <= same and i < n and j < len(calls) and calls[j, 0] == i:
                np.testing.assert_array_equal(states[-1], poses[i])
                if not np.array_equal(rgb[j], packet[0]):
                    packet = (rgb[j], packet[1], packet[2])
                    restored.append(i)
            a = net.predict(packet)
            offset = len(queue)
            pending = (
                i + schedule.get(i, 1),
                generation,
                [(j, h, a[h]) for h in range(offset, offset + 4)],
            )
            j += 1
        if queue and veto is not None and veto(i, queue[0][2]):
            # Mirror Arm.action after sending any new request on this tick.
            # The in-flight result will be ignored even if the stream resumes.
            queue.clear()
            generation += 1
            x = None
        if queue:
            ref, offset, u = queue.pop(0)
        else:
            ref = offset = -1
            u = NEUTRAL.copy()
            u[-1] = prev[-1]
        if i < same:
            assert (ref, offset) == tuple(trace[i, :2])
            np.testing.assert_array_equal(orig[i], u)
        obs, flag = t.step(u)
        flags.append(flag)
        cmds.append(u.copy())
        prev = u.copy()
        states.append(t.snapshot())
        if mode != "identical" and (t.end[g] > 0 or t.end[y] > 0):
            break
    if mode == "identical":
        assert j == len(calls) and t.end.tolist() == r["stable"]
    np.testing.assert_array_equal(states[: same + 1], poses[: same + 1])
    assert len(cmds) >= same
    both = min(len(cmds), len(orig))
    diff = np.flatnonzero((np.asarray(cmds[:both]) != orig[:both]).any(1))
    first = int(diff[0]) if len(diff) else (both if n != len(cmds) else None)
    assert first is None or first >= same
    meta = {
        k: r[k]
        for k in (
            "family",
            "layout",
            "case",
            "pair",
            "goal",
            "windows",
            "colors",
            "tint",
            "init",
            "start",
            "kind",
            "split",
        )
    }
    meta.update(
        **t.outcome(),
        method=mode,
        cut=cut,
        common=same,
        other=alt["pair"],
        alternate=y,
        input=sent.tolist() if sent is not None else None,
        success=bool(t.end[g] > 0),
        opposite=bool(t.end[y] > 0),
        changed=first,
        restored=restored,
        prefix=frozen(states[: same + 1])[:16],
    )
    return meta, {"initial": init, "states": states, "actions": cmds, "checks": flags}


def run(a):
    h = Latent(a.readout, factor=True)
    net = Infer(a.weights)
    weights, reader = [
        hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (a.weights, a.readout)
    ]
    t = Display()
    try:
        for j in range(a.start, a.start + a.count):
            if (j - a.start) % a.workers != a.rank:
                continue
            group = a.source / "till" / f"{j:03d}"
            batch = {k: load(group / str(k), h) for k in range(a.pairs)}
            for k, info in batch.items():
                r = info[0]
                assert (r["weights"], r["readout"]) == (weights, reader)
                assert r["case"] == j and r["pair"] == k
                for m in a.methods:
                    if m != "identical" and k % 5 == 4:
                        continue
                    if m == "numbers" and a.pairs == 5:
                        continue
                    name = a.out / m / f"{j:03d}" / str(k)
                    if name.with_suffix(".json").exists():
                        continue
                    row, z = play(
                        t, net, h, group / str(k), info, batch[donor(k, m)], m
                    )
                    if row is not None:
                        store(name, row, z)
                        print(
                            j,
                            k,
                            m,
                            row["steps"],
                            row["success"],
                            row["opposite"],
                            len(row["restored"]),
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--pairs", type=int, choices=(5, 10), default=10)
    p.add_argument("--methods", nargs="+", choices=MODES, default=list(MODES))
    run(p.parse_args())
