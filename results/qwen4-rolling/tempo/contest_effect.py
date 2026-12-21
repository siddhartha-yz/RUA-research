"""Verify each fixed-timing counterfactual, including attempts which never moved."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pulse_stats import ci, indexed
from report import get, q
from scene import frozen

from extract import checked, read, save

METHODS = ("identical", "wait", "early_swap", "flip_color", "flip_text", "swap_roles")


def pairing(block, k, method):
    rec = block[k]
    if method == "wait" or method == "identical":
        return rec
    if method == "early_swap":
        # Find the unique single-factor neighbor that changes the pickup.
        choices = [
            block[j]
            for j in (k ^ 1, k ^ 2)
            if int(block[j]["goal"] >= 3) != int(rec["goal"] >= 3)
        ]
        assert len(choices) == 1
        target = choices[0]
        return target if target.get("pick_active") and rec.get("pick_active") else None
    target = block[k ^ {"flip_color": 1, "flip_text": 2, "swap_roles": 4}[method]]
    return target if "choice" in rec and "choice" in target else None


def verify(root, folder, source, rows):
    groups = indexed(rows)
    out = defaultdict(list)
    for r in rows:
        i, k = r["case"], r["pair"]
        path = Path(r["family"]) / f"{i:03d}" / str(k)
        original = root / source / path
        obs = read(original.with_suffix(".json"))
        with np.load(original.with_suffix(".npz")) as b:
            u, states = b["actions"], b["states"]
        assert r["actions"] == frozen(u)[:16] and len(u) == r["steps"]
        at = r["pick_tick"] if r.get("pick_active") else len(u)
        last = r.get("choice_at", len(u))
        for method in METHODS:
            s = pairing(groups[r["layout"]], k, method)
            p = Path(folder) / method / f"{i:03d}" / str(k)
            if s is None:
                assert not (root / p).with_suffix(".json").exists()
                continue
            x = read((root / p).with_suffix(".json"))
            audit = read((root / "audit" / p).with_suffix(".json"))
            assert x["origin"] == s["pair"] and x["method"] == method
            assert (
                audit["verified"]
                and audit["steps"] == x["steps"]
                and audit["success"] == x["success"]
            )
            assert all(
                obs[name] == x[name]
                for name in (
                    "goal",
                    "layout",
                    "pair",
                    "windows",
                    "tint",
                    "colors",
                    "init",
                    "start",
                )
            )
            early = method in ("wait", "early_swap")
            n = len(u) if method == "identical" else (at if early else last)
            assert x["common"] == x["cut"] == n
            assert x["alternate"] == (r["goal"] if early else s["goal"])
            assert x["other"] == (k if early else s["pair"])
            if method == "wait" or at == len(u):
                assert x["pickup"] is None and x["pickup_tick"] is None
            else:
                assert (
                    x["pickup"] == (s["pick"] if method == "early_swap" else r["pick"])
                    and x["pickup_tick"] == at
                )
            if last == len(u):
                assert x["input"] is None and x["original_dest_tick"] is None
            else:
                assert x["original_dest_tick"] == last
                ref = (
                    obs
                    if early
                    else read(
                        (
                            root
                            / source
                            / Path(s["family"])
                            / f"{i:03d}"
                            / str(s["pair"])
                        ).with_suffix(".json")
                    )
                )
                (signal,) = [
                    a for a in ref["signals"] if a["active"] and a["stage"] == "dest"
                ]
                np.testing.assert_allclose(x["input"], signal["value"], atol=0.0001)
            z, d = checked(root / p, x)
            with z:
                a, b = z["actions"], z["states"]
                d["wrong_lift"] = bool(z["checks"][:, 3 - int(r["goal"] >= 3)].any())
                assert n <= len(a) <= 240 and (d["init"], d["reset"]) == (
                    r["init"],
                    r["reset"],
                )
                np.testing.assert_array_equal(u[:n], a[:n])
                np.testing.assert_array_equal(states[: n + 1], b[: n + 1])
                assert frozen(b[: n + 1])[:16] == x["prefix"]
                m = min(len(a), len(u))
                diff = np.flatnonzero((u[:m] != a[:m]).any(axis=1))
                changed = (
                    int(diff[0]) if diff.size else (None if len(a) == len(u) else m)
                )
                assert x["changed"] == changed and (changed is None or changed >= n)
                if method == "identical" or (method == "wait" and at == len(u)):
                    assert changed is None and d["actions"] == r["actions"]
                extended = False
                if method == "early_swap" and r["pick"] == s["pick"]:
                    donor = read(
                        (
                            root / source / s["family"] / f"{i:03d}" / str(s["pair"])
                        ).with_suffix(".json")
                    )
                    for src in [obs, donor]:
                        (issued,) = [
                            e["value"]
                            for e in src["signals"]
                            if e["active"] and e["stage"] == "latent"
                        ]
                        np.testing.assert_array_equal(issued, np.eye(7)[r["pick"]])
                    if changed is not None:
                        # A wall timeout may censor an otherwise unchanged
                        # rollout. Demand a bitwise-identical entire observed
                        # prefix before using its fixed-clock continuation.
                        assert not r["ok"] and r["elapsed"] > 12000
                        assert obs["stable"][r["goal"]] < 0 and last < len(u)
                        assert changed == len(u) < len(a) <= 240
                        np.testing.assert_array_equal(a[: len(u)], u)
                        np.testing.assert_array_equal(b[: len(u) + 1], states)
                        extended = True
            other = bool(x["stable"][x["alternate"]] > 0)
            assert other == x["opposite"]
            out[method].append(
                dict(
                    d,
                    layout=r["layout"],
                    pair=k,
                    origin=s["pair"],
                    alternate=x["alternate"],
                    other_ok=other,
                    sent=r.get("pick_active", False),
                    correct_pick=r.get("pick") == int(r["goal"] >= 3),
                    pre=r.get("pick_phase") == 0,
                    donor_pick=s.get("pick"),
                    pickup=x["pickup"],
                    original_pick=r.get("pick"),
                    live=r["ok"],
                    extended=extended,
                    changed=changed,
                    common=n,
                    prefix=x["prefix"],
                    restored=len(x["restored"]),
                    kept=audit["still"],
                )
            )
    return dict(out)


def seconds(r):
    return r["steps"] * 0.05 if r["ok"] else 12.0


def difference(pairs):
    by = defaultdict(list)
    for r, s in pairs:
        assert r["layout"] == s["layout"] and r["pair"] == s["pair"]
        by[r["layout"]].append((int(r["ok"]) - int(s["ok"]), seconds(r) - seconds(s)))
    n = len(pairs)
    if not n:
        return {"n": 0}
    sums = np.array([[len(g), *np.sum(g, axis=0).tolist()] for g in by.values()])
    vals = sums[
        np.random.default_rng(220087).integers(len(by), size=(10000, len(by)))
    ].sum(axis=1)
    total = sums.sum(axis=0)
    return {
        "n": n,
        "layouts": len(by),
        "before": sum(s["ok"] for r, s in pairs),
        "after": sum(r["ok"] for r, s in pairs),
        "gain": sum(r["ok"] and not s["ok"] for r, s in pairs),
        "loss": sum(s["ok"] and not r["ok"] for r, s in pairs),
        "pp": round(100 * total[1] / n, 4),
        "ci_pp": ci(100 * vals[:, 1] / vals[:, 0]),
        "cost_s": round(total[2] / n, 4),
        "ci_s": ci(vals[:, 2] / vals[:, 0]),
        "different": sum(r["actions"] != s["actions"] for r, s in pairs),
        "alternate_before": sum(
            r["alternate"] in s["wrong"]
            for r, s in pairs
            if r["goal"] != r["alternate"]
        ),
        "alternate_after": sum(
            r["other_ok"] for r, s in pairs if r["goal"] != r["alternate"]
        ),
        "lag": q(
            r["changed"] - r["common"] for r, s in pairs if r["changed"] is not None
        ),
    }


def fixed_reference(blob):
    # Keep identical as the strict recorded-length check. If a timeout
    # stopped the recipient early, recover only from a verified null swap.
    extensions = {
        (r["layout"], r["pair"]): r for r in blob["early_swap"] if r.get("extended")
    }
    fixed = []
    for r in blob["identical"]:
        key = r["layout"], r["pair"]
        if key in extensions:
            s = extensions.pop(key)
            assert s["changed"] == r["steps"] < s["steps"] and not r["ok"]
            assert all(
                s[k] == r[k] for k in ("init", "reset", "goal", "pickup", "live")
            )
            r = dict(s, origin=r["pair"], changed=None, common=s["steps"])
        fixed.append(r)
    assert not extensions
    return fixed


def recount(blob):
    reference = blob["identical"]
    assert Counter(x["layout"] for x in reference) == {
        x["layout"]: 8 for x in reference
    }
    fixed = fixed_reference(blob)
    original = {(x["layout"], x["pair"]): x for x in fixed}
    assert len(reference) == len(original)
    out = {
        "records": sum(map(len, blob.values())),
        "live": sum(x["live"] for x in reference),
        "n": len(reference),
        "ticks_only": sum(x["ok"] for x in reference),
        "fixed_ticks": sum(x["ok"] for x in fixed),
        "extended": sum(x.get("extended", False) for x in fixed),
    }
    for method in METHODS:
        g = blob.get(method, [])
        pairs = [
            (x, x if method == "identical" else original[x["layout"], x["pair"]])
            for x in g
        ]
        if method == "early_swap":
            pairs = [
                (dict(x, changed=None) if x.get("extended") else x, y) for x, y in pairs
            ]
        if method in ("identical", "wait"):
            assert len(g) == len(reference)
        signals = {
            "all": lambda x: True,
            "text_pick": lambda x: x["pair"] < 4,
            "image_pick": lambda x: x["pair"] >= 4,
            "correct": lambda x: x["sent"] and x["correct_pick"],
            "wrong": lambda x: x["sent"] and not x["correct_pick"],
            "before_photo": lambda x: x["pre"],
            "alternate": lambda x: x["goal"] != x["alternate"],
        }
        out[method] = {
            k: difference([(x, y) for x, y in pairs if test(x)])
            for k, test in signals.items()
        }
        out[method]["restored"] = sum(x["restored"] for x in g)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--folder")
    p.add_argument("--source")
    p.add_argument("--label", default="early")
    a = p.parse_args()
    if a.live:
        save(a.out, verify(a.root, a.folder, a.source, get(a.live)[a.label]))
    print(json.dumps(recount(get(a.out)), sort_keys=True, indent=1, allow_nan=False))
