"""Build target-relative supervised motor examples and a past-only memory of the hand.

Every trajectory with a retained (task, demo) evaluation identity is excluded.
Only target localization training and motor calibration use simulator labels.
"""

import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from selection import split
from commands import NAMES, object_id
from cases import read


def ranges(g):
    active = (g > 0).astype(int)
    return zip(
        np.flatnonzero(np.diff(np.r_[0, active]) == 1),
        np.flatnonzero(np.diff(np.r_[active, 0]) == -1) + 1,
        strict=True,
    )


def key(r):
    return r["task"], r["demo"]


def segments(row, file, lookup):
    with np.load(file, allow_pickle=False) as z:
        sim, state, cmd = z["sim"], z["state"], z["past"]
    assert len(state) == len(sim) == len(cmd) + 1
    previous = 0
    for t, u in ranges(cmd[:, 6]):
        start = previous
        previous = u + 3
        if u >= len(cmd) - 1 or u - t < 5 or start >= t - 3:
            continue
        names = Counter(n for v in row["held"][t:u] for n in v)
        if not names:
            continue
        name, n = names.most_common(1)[0]
        if n < 5 or not name.endswith("_1") or name[:-2] not in NAMES:
            continue
        j = object_id(name)
        origin = lookup[name + "_joint0"]
        basket = lookup["basket_1_joint0"]
        src = sim[t, origin : origin + 3].copy()
        # Require a genuine grasp near the named object and descent towards it.
        if np.linalg.norm(src[:2] - state[t, :2]) > 0.036 or state[t, 2] > 0.2:
            continue
        dist = 1000 * np.linalg.norm(state[u, :2] - state[t, :2])
        pot = sim[t, basket : basket + 3].copy()
        inside = (
            1000 * np.linalg.norm(state[u, :2] - pot[:2]) < 36 and state[u, 2] > 0.115
        )
        back = dist < 26 and abs(state[u, 2] - state[t, 2]) < 0.045
        segments = [(0, max(start, t - 45), t)]
        if inside:
            segments.append((2, t + 4, u))
        elif back:
            segments.append((1, t + 4, u))
        # A scripted pause or long idle tail is not a servo velocity target.
        for op, l, r in segments:
            if r - l < 3:
                continue
            h = state[l : r + 1]
            a = cmd[l : r + 1]
            if op == 1:
                # Keep the last stretch back from the basket. Earlier movement
                # towards a now superseded destination is a different decision.
                z = np.linalg.norm(h[:, :2] - h[-1:, :2], axis=1)
                j0 = int(z.argmax())
                h = h[j0:]
                a = a[j0:]
                if len(h) < 7 or z.max() < 0.11:
                    continue
            if len(h) < 6:
                continue
            xy = h[:, :2] * 1000
            if np.linalg.norm(xy[0] - xy[-1]) < 60:
                continue
            if not np.isfinite(h).all():
                continue
            yield dict(
                op=op,
                who=j,
                src=src,
                release=state[u],
                pick=state[t],
                basket=pot,
                hand=h,
                act=a,
            )


def training(a, out):
    pairs = read(a.root / "input/pairs.json")
    src = read(a.session / "changed/manifest.json")["pairs"]
    direct = {
        hashlib.sha256(q["family_id"].encode()).hexdigest()[:24]: q
        for q in src
        if q["paradigm"] == "direct_switch"
    }
    files = sorted(a.archive.glob("*/events.json"))
    records = {
        r["eid"]: (r, f.parent / (r["tag"] + ".npz")) for f in files for r in read(f)
    }
    assert len(records) == 1500
    # Exclude all multibranch source keys from motion fitting so even "absent"
    # sources in the previously used 48 pairs remain outside motor training.
    blocked = {key(r) for r, _ in records.values() if "multibranch_switch" in r["type"]}
    post = []
    for r in pairs:
        item = direct[r["id"]]
        k = item["fork"]["physics_fork_tick"]
        ref, file = records[item["branches"]["reference"]]
        assert split(*key(ref)) == r["division"]
        if not r["division"] == "train":
            blocked.add(key(ref))
        i = r["i"]
        with np.load(file, allow_pickle=False) as z:
            h = z["state"][: k + 1]
            cmd = z["past"][:k]
            init = z["sim"][k]
        with np.load(a.root / f"input/pairs/{i:03d}.npz") as check:
            assert np.allclose(h[-21:], check["hist"])
            assert np.array_equal(check["sim"][-1], init)
            assert np.allclose(cmd[-20:], check["pre"])
        assert cmd[-1, 6] > 0
        closure = int(
            np.flatnonzero(np.diff(np.r_[0, cmd[:, 6] > 0].astype(int)) == 1)[-1]
        )
        assert 0 < closure < k
        # This small archive contains no label, no future and no object positions.
        np.savez(out / "history" / f"{i:03d}.npz", hand=h, issued=cmd)
        post.append((r, key(ref)))
    train = {
        q for q in [key(r) for r, _ in records.values()] if split(*q) == "train"
    } - blocked
    assert not train.intersection(blocked)
    assert all(k not in train for r, k in post if r["division"] != "train")
    lookup = read(a.root / "locations.json")
    used = set()
    gather = defaultdict(list)
    keys = set()
    ops = Counter()
    branches = 0
    for row, f in records.values():
        if key(row) not in train:
            continue
        branches += 1
        for m in segments(row, f, lookup[row["task"]]):
            # Shared prefixes occur repeatedly among branches. Deduplicate exact controls and poses.
            sig = hashlib.sha256(m["hand"].tobytes() + m["act"].tobytes()).hexdigest()
            if sig in keys:
                continue
            keys.add(sig)
            used.add(key(row))
            ops[m["op"]] += 1
            for k, v in m.items():
                gather[k].append(v)
    data = {k: np.array(v) for k, v in gather.items() if k not in ("hand", "act")}
    T = np.array([len(h) for h in gather["hand"]])
    data["length"] = T
    data["hand"] = np.concatenate(gather["hand"])
    data["act"] = np.concatenate(gather["act"])
    np.savez_compressed(out / "samples.npz", **data)
    stats = dict(
        available_sources=len(train),
        used_sources=len(used),
        blocked=len(blocked),
        eligible_episodes=branches,
        pick=ops[0],
        back=ops[1],
        basket=ops[2],
        frames=int(T.sum()),
        new_items=np.bincount(data["who"][data["op"] == 0]).tolist(),
        history_holdouts=sum(1 for r, k in post if r["division"] != "train"),
    )
    (out / "counts.json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "root", "archive", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    (a.dest / "history").mkdir(parents=True, exist_ok=True)
    training(a, a.dest)
