"""From private recordings to numeric diagnostics. Do not copy pixels, transcripts,
hidden states, simulator states, control trajectories or model parameters.
"""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def read(f):
    return json.loads(f.read_text())


def write_records(path, x):
    b = json.dumps(x, allow_nan=False, separators=(",", ":")).encode()
    with (
        path.open("xb") as f,
        gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as output,
    ):
        output.write(b)


def lines(f):
    return [json.loads(x) for x in f.read_text().splitlines()]


def word(s):
    s = " ".join(s.lower().strip().split()).lstrip("_*#\\\"'")
    s = re.sub(r"^(?:the|a|an) +", "", s)
    labels = {
        "milk": "milk",
        "butter": "butter",
        "cream_cheese": "cream cheese",
        "ketchup": "ketchup",
        "tomato_sauce": "tomato sauce",
        "salad_dressing": "salad dressing",
        "bbq_sauce": "(?:barbecue|bbq) sauce",
        "alphabet_soup": "(?:alphabet soup(?: can)?|soup can)",
        "chocolate_pudding": "(?:chocolate )?pudding",
    }
    return next((k for k, p in labels.items() if re.match(p + r"\b", s)), None)


def items(pack, row):
    with np.load(
        pack / row["base"] / "rollouts" / (row["id"] + "_1.npz"), allow_pickle=False
    ) as z:
        names = list(dict.fromkeys(n for l in z["held"] for n in json.loads(l)))
    assert len(names) in [1, 2] and names[0] == row["object"]
    return [n.removesuffix("_1") for n in names]


def category(text, names):
    w = word(text)
    return names.index(w) if w in names else -1


def interval(vals):
    return np.round(np.quantile(vals, [0.5, 0.95, 0.99]), 4).tolist()


class Inputs:
    def __init__(self, p, logfile="records.jsonl", *, single=None):
        self.p = p
        self.tally = Counter()
        self.runtime = {}
        self.raw = {}
        self.raw_first = {}
        self.answers = {}
        self.n_equal = 0
        self.n_cross = 0
        for d in (p / single,) if single is not None else (p, p / "step", p / "direct"):
            pool = {}
            for r in lines(d / logfile):
                k = r["name"]
                assert k not in pool
                pool[k] = r
                path = d / "capture"
                h = np.load(path / (k + ".npy"), allow_pickle=False)
                assert (
                    h.shape == (9, 2048)
                    and np.isfinite(h).all()
                    and h.dtype == np.float32
                )
                stem, tail = k.rsplit("_", 1)
                if tail == "raw":
                    assert not r["forced"]
                    if stem in self.raw:
                        assert np.array_equal(
                            h, np.load(self.raw[stem], allow_pickle=False)
                        )
                        self.n_cross += 1
                    self.raw[stem] = path / (k + ".npy")
                    self.raw_first[stem] = r["first"]
                    kind = "raw"
                else:
                    assert stem + "_raw" in pool
                    base = np.load(path / (stem + "_raw.npy"), allow_pickle=False)
                    assert np.count_nonzero(h != base) == r["diff"]
                    with np.load(path / (k + "_word.npz"), allow_pickle=False) as z:
                        assert np.array_equal(z["scores"], r["scores"])
                        assert int(z["highest"]) == r["native"] == r["first"]
                        assert float(z["mass"]) == r["mass"] and 0 <= r["mass"] <= 1
                        opts = z["ids"].tolist()
                        assert (
                            opts.index(r["first"]) if r["first"] in opts else -1
                        ) == r["picked"]
                        assert (
                            z["query"].shape == (2048,)
                            and np.isfinite(z["query"]).all()
                        )
                    if not r["forced"]:
                        assert k.startswith("m004_")
                        self.tally["initial_mismatch"] += int(r["diff"] > 0)
                        kind = "initial"
                    else:
                        assert tail.endswith("c") and r["diff"] == 0 and r["err"] == 0
                        assert k not in self.answers
                        self.answers[k] = r
                        self.n_equal += 1
                        kind = (
                            "free"
                            if "text" in r
                            else "prefix"
                            if tail.startswith("post")
                            else "AB"
                        )
                self.tally[kind] += 1
                self.runtime.setdefault(kind, []).append(float(r["ms"]))

    def summary(self):
        return {
            "n": dict(self.tally),
            "forced_equal": self.n_equal,
            "repeat_raw_equal": self.n_cross,
            "wall_ms": {k: interval(v) for k, v in self.runtime.items()},
        }

    def two(self, base, key):
        out = []
        for b in range(2):
            r = self.answers[base + "_" + key + str(b) + "c"]
            assert r["len"] == 1 and "text" not in r
            out.append([*r["scores"], round(r["mass"], 8), r["picked"]])
        return out


def matrix(ids, arr, i, start=0):
    idx = (ids[:, 0] == i) & (ids[:, 2] // 2 == start // 2)
    assert np.array_equal(
        ids[idx, 1:], np.array([[0, start], [0, start + 1], [1, start], [1, start + 1]])
    )
    return arr[:, idx, :]


def encode_action(old, new, mode, i, start):
    v = matrix(old["ids"], old[mode][..., 6], i, start)
    w = matrix(new["ids"], new[mode], i, start)
    assert v.shape == (3, 4, 4) and w.shape == (3, 4, 128)
    avg = v.mean(axis=2, dtype=np.float64)
    assert not (avg.mean(0) == 0).any()
    return {"four": avg.round(9).tolist(), "nopen": (w < 0).sum(2).tolist()}


def order_counts(order, panel, i, start):
    index = order["ids"]
    sel = (index[:, 0] == i) & (index[:, 2] // 2 == start // 2)
    assert np.array_equal(
        index[sel, 1:], [[s, t] for s in (0, 1) for t in (start, start + 1)]
    )
    v = order["values"][:, sel]
    assert v.shape == (3, 4, 2, 4, 128)
    counts = (v < 0).sum(-1)
    assert np.array_equal(counts[:, :, 0, 0], panel["aligned"]["nopen"])
    assert np.array_equal(counts[:, :, 1, 3], panel["roll"]["nopen"])
    return counts.tolist()


def hidden_counts(hidden, panel, i, start):
    index = hidden["ids"]
    sel = (index[:, 0] == i) & (index[:, 2] == start)
    assert np.array_equal(index[sel, 1], [0, 1])
    v = hidden["values"][:, sel]
    assert v.shape == (3, 2, 12, 128)
    n = (v < 0).sum(-1)
    control = np.array(panel["roll"]["nopen"]).reshape(3, 2, 2)
    assert np.array_equal(n[:, :, [0, 3]], control)
    return n.tolist()


def feedback(i, x, y, z):
    part = z["cross_ids"][:, 0] == i
    assert np.array_equal(
        z["cross_ids"][part, 1:], np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    )
    obs = z["cross"][:, part, :, :]
    assert obs.shape == (3, 4, 6, 128)
    four = x["values"][..., 6][:, x["ids"][:, 0] == i].reshape(3, 4, 4, 4)
    more = y["cross"][:, y["cids"][:, 0] == i].reshape(3, 4, 4, 128)
    assert np.max(abs(obs[:, :, [0, 3]] - more[:, :, [0, 1]])) < 0.001
    return {
        "four": four.mean(axis=3, dtype=np.float64).round(9).tolist(),
        "counts": (more < 0).sum(3).tolist(),
        "separated": (obs < 0).sum(3).tolist(),
    }


def milk(a, inputs, many, scale):
    trace = read(a.root / "trace_final.json")
    assert trace["steps"] == trace["exact"] == 130 and trace["max_error"] == 0
    # Only the gripper component of the specified decision is retained.
    clean = {
        "exact": trace["exact"],
        "factors": trace["factors"],
        "feedback": trace["feedback"],
        "fixed": [r["freeze"] for r in trace["trace"]],
        "text": [
            [r[k][6] for k in ("from_zero", "last_only", "cold")]
            for r in trace["alternatives"]
        ],
    }
    assert np.array_equal(many["mids"], [[t, v] for t in range(4) for v in range(4)])
    clean["draws"] = (many["milk"].reshape(3, 4, 4, 128) < 0).sum(3).tolist()
    clean["separated"] = (scale["milk"] < 0).sum(3).tolist()
    clean["cases"] = read(a.root / "step/second.json")
    assert len(clean["cases"]) == 17
    clean["queries"] = []
    for j in (0, 3, 4, 6, 7, 10, 129):
        with np.load(
            a.reference / "capture" / f"live_{j:03d}.npz", allow_pickle=False
        ) as z:
            assert np.array_equal(
                z["h"], np.load(inputs.raw[f"m{j:03d}_1"], allow_pickle=False)
            )
        for t in range(2):
            tag = f"m{j:03d}_{t}"
            r = {"tick": j, "text": t}
            if j <= 4:
                for key in ("act", "want", "land"):
                    r[key] = inputs.two(tag, key)
            for key in ("held", "target"):
                r[key] = category(
                    inputs.answers[tag + "_" + key + "c"]["text"],
                    ["milk", "cream_cheese"],
                )
            clean["queries"].append(r)
    return clean


def arrays(file):
    with np.load(file, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def movement_response(p, i):
    tag = f"{i:03d}"
    base = p / "step/grid" / tag
    x, y = [arrays(base / k / "policy.npz") for k in ("keep", "baseline")]
    q, r = [
        np.load(p / "step/capture" / f"grid{tag}_{k}_000.npy", allow_pickle=False)
        for k in ("keep", "baseline")
    ]
    assert q.shape == r.shape == (9, 2048)
    assert np.array_equal(x["last"][0], q[0]) and np.array_equal(y["last"][0], r[0])
    assert (
        np.array_equal(x["states"][0], y["states"][0])
        and x["digests"][0] == y["digests"][0]
    )
    with (
        np.load(p / "frames" / f"{tag}_0.npz", allow_pickle=False) as a,
        np.load(p / "frames" / f"{tag}_1.npz", allow_pickle=False) as b,
    ):
        old, new = a["poses"], b["poses"]
    assert np.array_equal(x["states"][0], old[0]) and np.array_equal(old[0], new[0])
    ticks = np.array([1, 4, 10])
    ref = 1000 * (new[ticks, :3] - old[ticks, :3])
    delta = 1000 * (y["states"][ticks, :3] - x["states"][ticks, :3])
    gap = np.linalg.norm(ref, axis=1)
    assert np.all(gap > 0)
    proj = (ref * delta).sum(1) / gap
    cmd0, cmd1 = x["actions"][0], y["actions"][0]
    return {
        "rows_changed": int((q != r).any(-1).sum()),
        "xyz_command_diff": float(np.linalg.norm(cmd0[:3] - cmd1[:3])),
        "close_both": bool(cmd0[6] > 0 and cmd1[6] > 0),
        "gap_mm": np.round(gap, 6).tolist(),
        "shift_mm": np.round(np.linalg.norm(delta, axis=1), 6).tolist(),
        "along_mm": np.round(proj, 6).tolist(),
    }


def compare_initial(p, i, words, group="words"):
    # Wording was run on an independent single-GPU instance. Verify identical
    # pre-change inputs and start states even across the two servers.
    tag = f"{i:03d}"
    a = p / "step/grid" / tag
    b = p / "step" / group / tag
    server = p / "direct" if group == "uniform" and i > 20 else p
    if group == "variant" and i >= 24:
        server = p / "step"
    for k in range(10):
        file = f"grid{tag}_past{k}.npy"
        x = np.load(server / "capture" / file, allow_pickle=False)
        assert x.shape == (9, 2048)
        assert np.array_equal(x, np.load(p / "step/capture" / file, allow_pickle=False))
    x, y = arrays(a / "init.npz"), arrays(b / "init.npz")
    assert all(np.array_equal(x[k], y[k]) for k in ("sim", "pre_actions"))
    before = arrays(a / "baseline/policy.npz")
    state = arrays(a / "baseline/sim.npz")["motion"][0]
    expected = (
        ["back", "backthen", "floor", "floorthen"]
        if group == "words"
        else ["compact", "inside", "outside"]
    )
    if group == "variant":
        expected = ["plainfloor", "shortin"]
        if "shortthen" in words:
            expected.append("shortthen")
    assert sorted(words) == expected
    for key in words:
        now = arrays(b / key / "policy.npz")
        assert np.array_equal(now["actions"], now["predictions"])
        assert np.array_equal(state, arrays(b / key / "sim.npz")["motion"][0])
        assert all(
            np.array_equal(now[k][0], before[k][0]) for k in ("digests", "states")
        )


def phrasing_motion(p, i):
    d = p / "step" / "uniform" / f"{i:03d}"
    server = p / "direct" if i > 20 else p
    names = ("inside", "outside", "compact")
    arrays_ = [arrays(d / k / "policy.npz") for k in names]
    hidden = [
        np.load(server / "capture" / f"grid{i:03d}_{k}_000.npy", allow_pickle=False)
        for k in names
    ]
    assert all(
        np.array_equal(v["last"][0], h[0]) for v, h in zip(arrays_, hidden, strict=True)
    )
    out = []
    for first, second in ((0, 1), (1, 2)):
        a, b = arrays_[first], arrays_[second]
        out.append(
            [
                int((hidden[first] != hidden[second]).any(1).sum()),
                float(np.linalg.norm(a["actions"][0, :3] - b["actions"][0, :3])),
                round(
                    float(np.linalg.norm(a["states"][10, :3] - b["states"][10, :3]))
                    * 1000,
                    6,
                ),
            ]
        )
    return out


def repeated_commands(p, q):
    i = q["i"]
    if re.search(r"\b(back|return)\b", q["new"], re.IGNORECASE):
        old, src, before, now = "words", p, "floor", "outside"
    elif q["new"] == "clear spot on the floor instead.":
        old, src, before, now = "grid", p / "step", "baseline", "compact"
    else:
        return None
    tag = f"{i:03d}"
    a = p / "step" / old / tag / before
    b = p / "step/uniform" / tag / now
    x, y = arrays(a / "policy.npz"), arrays(b / "policy.npz")
    assert all(
        np.array_equal(x[k], y[k])
        for k in ("digests", "states", "actions", "predictions", "last")
    )
    assert np.array_equal(
        arrays(a / "sim.npz")["motion"], arrays(b / "sim.npz")["motion"]
    )
    dst = p / "direct" if i > 20 else p
    for j in range(60):
        left = src / "capture" / f"grid{tag}_{before}_{j:03d}.npy"
        right = dst / "capture" / f"grid{tag}_{now}_{j:03d}.npy"
        assert np.array_equal(
            np.load(left, allow_pickle=False), np.load(right, allow_pickle=False)
        )
    return now


def read_match(queries, original, stem):
    key = "z" + stem
    assert np.array_equal(
        np.load(queries.raw[key], allow_pickle=False),
        np.load(original.raw[stem], allow_pickle=False),
    )
    return queries.two(key, "match")


def monitor(p, rows, grid, checks, pack):
    inputs = Inputs(p, "watch_rows.jsonl")
    out = {}
    for row in rows:
        if row["suite"] != "libero_object":
            continue
        i = row["i"]
        events = []
        for b, arm in enumerate(("keep", "baseline", "read_10_old", "read_10")):
            stem = f"w{i:03d}_{b}"
            d = p / "step" / "watch"
            m = read(d / (stem + ".json"))
            t = m["open"]
            assert t == grid[str(i)][arm]["first_open"]
            if t is not None:
                m["outcome_1s"] = m.pop("land")
                m["first_token"] = inputs.raw_first[stem]
                assert m["first_token"] == checks.raw_first["z" + stem]
                assert m["outcome_1s"] in ("in", "out", "other")
                v = np.load(inputs.raw[stem], allow_pickle=False)
                assert np.array_equal(
                    v, np.load(d / (stem + ".npy"), allow_pickle=False)
                )
                archived = p / "step" / "capture" / f"grid{i:03d}_{arm}_{t:03d}.npy"
                assert np.array_equal(v, np.load(archived, allow_pickle=False))
                for k in ("act", "land", "want"):
                    m[k] = inputs.two(stem, k)
                    m[k + "_ms"] = [
                        inputs.answers[f"{stem}_{k}{order}c"]["ms"]
                        for order in range(2)
                    ]
                m["match"] = read_match(checks, inputs, stem)
                m["match_ms"] = [
                    checks.answers[f"z{stem}_match{order}c"]["ms"] for order in range(2)
                ]
                # Use held_name to distinguish generated nouns from actual
                # pre-release finger contact, which is stored as held.
                for k in ("held", "target"):
                    m[k + "_name"] = category(
                        checks.answers[f"z{stem}_{k}c"]["text"], items(pack, row)
                    )
            else:
                assert stem not in inputs.raw
            events.append(m)
        out[str(i)] = events
    assert len(inputs.raw) == sum(
        m["open"] is not None for ev in out.values() for m in ev
    )
    assert inputs.n_equal == len(inputs.raw) * 6
    return out, inputs.summary()


def projected(vocab, label, names):
    row = vocab["rows"][label["i"] - 10]
    assert row["i"] == label["i"] and len(row["runs"]) == 4
    assert label["two_objects"] == bool(row["names"])
    if row["names"]:
        assert [word(t) for t in row["names"]] == names
    result = []
    for b, run in enumerate(row["runs"]):
        assert len(run) == 60
        top = [v["id"] for v in run]
        assert all(0 <= n < 248320 and str(n) in vocab["tokens"] for n in top)
        event = label["watch"][b]
        t = event["open"]
        if t is not None:
            assert top[t] == event["first_token"]
        d = {"top": top}
        if row["names"] and b < 2:
            assert t is not None
            for k, j in (("start", 0), ("release", t)):
                rec = run[j]
                assert len(rec["score"]) == len(rec["rank"]) == 4
                d[k] = [rec["score"], rec["rank"]]
        result.append(d)
    return result


def picture_groups(rows, pack, inputs):
    pairs = {
        v["i"]: x
        for v in rows
        if v["suite"] == "libero_object" and len(x := items(pack, v)) == 2
    }
    ids = sorted(pairs)
    assert len(ids) == 13
    rotations = [
        k
        for k in range(1, 13)
        if all(pairs[ids[(j + k) % 13]][0] not in pairs[i] for j, i in enumerate(ids))
    ]
    assert rotations == [6, 7]
    out = {}
    for j, i in enumerate(ids):
        tags = inputs.answers
        plain = category(tags[f"v{i:03d}_0_heldc"]["text"], [pairs[i][0]])
        x = {"neutral": plain, "swaps": []}
        for k in rotations:
            donor = ids[(j + k) % 13]
            labels = [*pairs[i], pairs[donor][0]]
            assert len(set(labels)) == 3
            pair = [
                category(tags[f"v{i:03d}_{k}_{q}c"]["text"], labels)
                for q in ("held", "target")
            ]
            x["swaps"].append([donor, *pair])
        out[i] = x
    return out


def repeat_details(p, inputs, label, names):
    """Map only noun classes and opaque equality groups. No vocabulary vectors leave disk."""
    i = label["i"]
    event = label["watch"][1]
    assert event["open"] is not None and len(names) == 2
    here = p / "step" / "capture"
    orig = np.load(p / "step" / "watch" / f"w{i:03d}_1.npy", allow_pickle=False)
    fixed = (here / f"u{i:03d}_0_input.sha256").read_text()
    assert re.fullmatch("[0-9a-f]{64}", fixed)
    group = {}
    vectors = {}
    measurements = []
    for t in range(8 if i == 23 else 2):
        k = f"u{i:03d}_{t}"
        assert (here / f"{k}_input.sha256").read_text() == fixed
        assert np.array_equal(np.load(inputs.raw[k], allow_pickle=False), orig)
        assert inputs.raw_first[k] == event["first_token"]
        m = {
            "names": [
                category(inputs.answers[f"{k}_{a}c"]["text"], names)
                for a in ("held", "target")
            ]
        }
        if i == 23:
            questions = ("act", "land", "want", "match")
            for key in questions:
                m[key] = inputs.two(k, key)
            order = ["post1", "post6", "held", "target"] + [
                f"{a}{b}" for a in questions for b in (0, 1)
            ]
            m["equivalence"] = []
            for a in order:
                tag = f"{k}_{a}c"
                with np.load(here / f"{tag}_word.npz", allow_pickle=False) as z:
                    q = z["query"].tobytes()
                    vectors.setdefault(a, []).append(z["query"].astype(np.float64))
                keys = group.setdefault(a, ({}, {}, {}))
                v = inputs.answers[tag]
                pair = []
                for table, value in zip(
                    keys, (q, v["first"], tuple(v["scores"])), strict=True
                ):
                    pair.append(table.setdefault(value, len(table)))
                m["equivalence"].append(pair)
        measurements.append(m)
    if i == 23:
        label["repeat_cosines"] = {}
        for name, values in vectors.items():
            x = np.stack(values)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            # Off-diagonal only. No raw vector is published.
            label["repeat_cosines"][name] = (
                (x @ x.T)[np.triu_indices(8, 1)].round(8).tolist()
            )
    return measurements


def training_words(session):
    """Count available training instructions, not samples drawn by SGD."""
    from selection import split

    output = []
    for file in sorted((session / "prepared").glob("train-*/observations/inputs.json")):
        for v in read(file):
            with np.load(
                file.parents[1] / "targets" / (v["id"] + ".npz"), allow_pickle=False
            ) as z:
                task, demo = str(z["task"]), int(z["demo"])
            if split(task, demo) != "train":
                continue
            s = v["new"]
            compact = "clear spot on the floor instead."
            output.append(
                [
                    task.startswith("libero_object/"),
                    s == compact,
                    s.casefold() == compact,
                    bool(re.search(r"\boutside\b", s, re.IGNORECASE)),
                    bool(re.search(r"\bfloor\b", s, re.IGNORECASE)),
                    bool(re.search(r"\bbasket\b", s, re.IGNORECASE)),
                    s.casefold() == "clear spot in the basket instead.",
                    s.casefold()
                    == "put the item currently in your gripper on the floor.",
                ]
            )
    assert len(output) == 453
    return sorted(output)


def later_readouts(p):
    records = {}
    for server in ["1", "2"]:
        for r in lines(p / "extended" / server / "names.jsonl"):
            assert r["name"] not in records
            records[r["name"]] = r
    assert len(records) == 104
    return records


def later_details(a, row, names, label, records, demo, measured):
    p = a.root
    i = row["i"]
    tag = f"{i:03d}"
    directory = p / "extended"
    worker = directory / ("1" if i <= 22 else "2") / "capture"
    with np.load(
        a.pack / row["base"] / "rollouts" / (row["id"] + "_1.npz"), allow_pickle=False
    ) as z:
        held = [j for j, k in enumerate(z["held"]) if names[1] + "_1" in json.loads(k)]
        assert len(held) > 0 and len(z["held"]) == demo["steps"] + 1
    result = {"demo": {**demo, "held_ms": [100 * held[0], 100 * held[-1]]}}
    for j in range(10):
        path = f"grid{tag}_past{j}.npy"
        assert np.array_equal(
            np.load(worker / path, allow_pickle=False),
            np.load(p / "step/capture" / path, allow_pickle=False),
        )
    for arm, group in [("baseline", "grid"), ("shortthen", "variant")]:
        current = directory / "results" / tag / arm
        old = p / "step" / group / tag / arm
        old_capture = (p / "step" if arm == "baseline" or i >= 24 else p) / "capture"
        base = arrays(old / "policy.npz")
        full = arrays(current / "policy.npz")
        assert full["actions"].shape == (140, 7) and np.array_equal(
            full["actions"], full["predictions"]
        )
        for k in ("actions", "predictions", "states", "digests", "last"):
            assert np.array_equal(base[k], full[k][:60]), (tag, arm, k)
        orig = arrays(old / "sim.npz")
        sim = arrays(current / "sim.npz")
        assert np.array_equal(orig["motion"], sim["motion"][:301])
        assert np.array_equal(orig["poses"], sim["poses"][:61])
        assert np.array_equal(sim["poses"][:140], full["states"])
        for j in range(140):
            name = f"grid{tag}_{arm}_{j:03d}.npy"
            mat = np.load(worker / name, allow_pickle=False)
            assert mat.shape == (9, 2048) and np.array_equal(mat[0], full["last"][j])
            if j < 60:
                assert np.array_equal(
                    mat, np.load(old_capture / name, allow_pickle=False)
                ), (tag, arm, j)
        answers = []
        for j in (60, 139):
            key = f"e{tag}_{arm}_{j:03d}"
            h = np.load(worker / f"grid{key[1:]}.npy", allow_pickle=False)
            for suffix in ("raw", "target"):
                stem = f"{key}_{suffix}"
                record = records[stem]
                assert np.array_equal(
                    h, np.load(worker / (stem + ".npy"), allow_pickle=False)
                )
                assert record["forced"] == (suffix == "target")
            assert record["diff"] == 0 and record["err"] == 0
            answers.append(category(record["text"], names))
        stats = measured[arm]
        times = full["ticks"]
        assert times.shape == (140, 3) and np.all(np.diff(times.ravel()) >= 0)
        seconds = (int(full["finish"]) - times[0, 0]) * 1e-9
        assert abs(seconds - read(current / "complete.json")["seconds"]) < 1e-6
        assert stats["steps"] == 140
        initial = label["second_contact"][arm]
        assert sum(t <= 6000 for t in stats["contact_ms"]) == initial["count"]
        assert (
            sum(t <= 6000 for t in stats["contact_off_floor_ms"])
            == initial["contact_off_floor"]
        )
        result[arm] = {
            **stats,
            "names": answers,
            "elapsed_ms": round(float(seconds) * 1000, 3),
        }
    return result


def main(a):
    p = a.root
    rows = read(p / "input/pairs.json")
    audit = {(x["i"], x["side"]): x for x in lines(p / "frames/audit.jsonl")}
    grid = read(p / "step/grid_results.json")
    words = read(p / "step/words_results.json")
    second = read(p / "step/target_full.json")
    assert set(second) == set(words)
    later = later_readouts(p)
    demos = read(p / "extended/demos.json")
    long_scores = read(p / "extended/scored.json")
    assert set(demos) == set(words) == set(long_scores)
    assert len(words) == 13
    uniform = read(p / "step/uniform_results.json")
    variant = read(p / "step/variant_results.json")
    assert set(uniform) == set(grid)
    assert set(variant) == set(grid)
    assert len(rows) == 46 and len(audit) == 92 and len(grid) == 23
    checks_extra = Inputs(p, "match_rows.jsonl")
    assert checks_extra.n_equal == 720 and len(checks_extra.raw) == 272
    assert checks_extra.tally["AB"] == 544 and checks_extra.tally["free"] == 176
    events, checks_watch = monitor(p, rows, grid, checks_extra, a.pack)
    repeat = Inputs(p, "repeat_rows.jsonl", single="step")
    assert len(repeat.raw) == 32 and repeat.n_equal == 144
    assert (
        repeat.tally["prefix"] == 16
        and repeat.tally["free"] == repeat.tally["AB"] == 64
    )
    pictures = Inputs(p, "picture_rows.jsonl", single=".")
    assert len(pictures.raw) == 39 and pictures.tally["free"] == pictures.n_equal == 65
    picture_tests = picture_groups(rows, a.pack, pictures)
    vocab = read(p / "step/vocab.json")
    features = Inputs(p)
    assert features.n_equal == 1560 and features.n_cross == 196, features.summary()
    cold, cross, many, scale = [
        arrays(p / (z + ".npz")) for z in ("action_readouts", "cross", "noise", "scale")
    ]
    hidden = arrays(p / "hidden.npz")
    assert np.array_equal(
        hidden["masks"], [0, 1, 510, 511, 2, 4, 8, 16, 32, 64, 128, 256]
    )
    assert np.array_equal(hidden["noise"], many["noise"])
    order = arrays(p / "order.npz")
    assert np.array_equal(order["noise"], many["noise"])
    for z in (cold, cross, many, scale, hidden, order):
        assert np.array_equal(z["seeds"], [20261219, 20261220, 20261221])
    assert np.array_equal(cold["ids"], many["ids"]) and np.array_equal(
        cross["ids"], many["cids"]
    )
    assert np.array_equal(cold["noise"], cross["noise"]) and np.array_equal(
        many["noise"], scale["noise"]
    )
    assert np.array_equal(
        cold["noise"], [18031, 62193, 72247, 91214]
    ) and np.array_equal(many["noise"], np.arange(850000, 850128))
    out = []
    unique = {}
    for q in rows:
        i = q["i"]
        with np.load(p / "input/pairs" / f"{i:03d}.npz", allow_pickle=False) as initial:
            state = initial["sim"][-1].tobytes()
            start_group = unique.setdefault(state, i)
            if start_group != i:
                with np.load(
                    p / "input/pairs" / f"{start_group:03d}.npz", allow_pickle=False
                ) as first:
                    assert all(
                        np.array_equal(first[k], initial[k])
                        for k in ("sim", "pre", "hist", "a0", "a1", "s0", "s1")
                    )
                assert rows[start_group]["source"] == q["source"]
                assert rows[start_group]["initial"] == q["initial"]
                assert rows[start_group]["new"].casefold() == q["new"].casefold()
                assert rows[start_group]["id"] != q["id"]
        basket = q["suite"] == "libero_object"
        checks = [audit[i, j] for j in range(2)]
        assert all(x["hold"] for x in checks)
        label = {
            "i": i,
            "source": q["source"],
            "start_group": start_group,
            "basket": basket,
            "novel": q["division"] == "novel",
            "check": [
                [
                    r["gone"],
                    r["expected_site"],
                    round(r["opening_position_error_mm"], 5),
                ]
                for r in checks
            ],
        }
        for channel, start in (
            [("natural", 0), ("direct", 2)] if basket else [("natural", 0)]
        ):
            cells = [f"p{i:03d}_{s}_{t}" for s in range(2) for t in (start, start + 1)]
            panel = {
                k: [features.two(tag, k) for tag in cells]
                for k in (("act", "land", "want") if basket else ("act",))
            }
            for mode in ("now", "roll", "aligned"):
                panel[mode] = encode_action(cold, many, mode, i, start)
            if basket:
                panel["hidden"] = hidden_counts(hidden, panel, i, start)
                panel["order"] = order_counts(order, panel, i, start)
                panel["match"] = [
                    read_match(checks_extra, features, tag) for tag in cells
                ]
            if basket and not start:
                names = items(a.pack, q)
                label["two_objects"] = len(names) == 2
                for key in ("held", "target"):
                    panel[key] = [
                        category(features.answers[tag + "_" + key + "c"]["text"], names)
                        for tag in cells
                    ]
            label[channel] = panel
        if basket:
            label["response"] = movement_response(p, i)
            label["feedback"] = feedback(i, cross, many, scale)
            label["world"] = grid[str(i)]
            label["watch"] = events[str(i)]
            label["vocab"] = projected(vocab, label, names)
            label["uniform"] = uniform[str(i)]
            label["phrasing_motion"] = phrasing_motion(p, i)
            label["variant"] = variant[str(i)]
            assert ("shortthen" in label["variant"]) == label["two_objects"]
            compare_initial(p, i, label["variant"], "variant")
            compare_initial(p, i, uniform[str(i)], "uniform")
            label["uniform_repeat"] = repeated_commands(p, q)
            assert (str(i) in words) == label["two_objects"]
            if label["two_objects"]:
                assert second[str(i)]["target"] == names[1] + "_1"
                label["second_contact"] = second[str(i)]["entries"]
                label["later"] = later_details(
                    a, q, names, label, later, demos[str(i)], long_scores[str(i)]
                )
                label["repeat"] = repeat_details(p, repeat, label, names)
                label["picture"] = picture_tests[i]
                compare_initial(p, i, words[str(i)])
                label["wording"] = words[str(i)]
        out.append(label)
    assert sum(bool(x.get("two_objects")) for x in out) == 13
    assert sum(bool(x.get("uniform_repeat")) for x in out) == 17
    pub = {
        "version": 1,
        "check_watch": checks_watch,
        "check_repeat": repeat.summary(),
        "training_words": training_words(a.session),
        "check_picture": pictures.summary(),
        "check_match": checks_extra.summary(),
        "hidden_max_difference": float(hidden["max_difference"]),
        "order_max_difference": order["checks"].tolist(),
        "integrity": features.summary(),
        "milk": milk(a, features, many, scale),
        "rows": out,
    }
    write_records(a.out, pub)
    print(features.summary(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "session", "pack", "reference", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
