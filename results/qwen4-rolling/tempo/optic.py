"""Recount the late-camera experiment. The optional source check reads raw physics and pixels locally."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import counter
import numpy as np
from beacon import orders
from report import get, key, q, summarize
from scene import frozen

from extract import export, read, save


def questions(split, n):
    jobs = {}
    for group in ("trade", "pass"):
        for item in orders(split, group, n, "compact"):
            jobs[key(item)] = item
            if item["pair"]:
                twin = jobs[(group, item["case"], 0)]
                for k in ("layout", "object", "question", "when", "palette"):
                    assert twin[k] == item[k]
                assert twin["goal"] != item["goal"]
    return jobs


def verify_picture(base, row, expected):
    file = (
        base
        / row["kind"]
        / row["family"]
        / f"{row['case']:03d}"
        / f"{row['pair']}.json"
    )
    r = read(file)
    for k in ("family", "case", "pair", "when", "palette", "layout", "split", "goal"):
        assert expected[k] == r[k]
    assert r["style"] == "compact" and r["spread"] == 0
    assert r["seed"] == 842723 + 13 * r["layout"]
    i = r["when"]
    with np.load(file.with_suffix(".npz")) as z:
        assert (
            i < len(z["actions"]) and r["reveal_ms"] >= z["trace"][i, 2] / 1e6 - 0.001
        )
        row.update(
            when=i,
            shade=r["palette"],
            scene=r["layout"],
            lamp_ms=r["reveal_ms"],
            before_actions=frozen(z["actions"][:i])[:16],
            before_states=frozen(z["states"][: i + 1])[:16],
            before_images=frozen(z["images"][:i])[:16],
        )
        if "language" not in r:
            return
        views = z["seen"]
        assert views.shape == (2, 128, 256, 3)
        assert list(map(frozen, views)) == r["views"]
        # Post-hoc positive control on the stored external-camera crop.
        # This does not determine the trigger or the actor input.
        diff = views[:, :, :128, 0].astype("i2") - views[:, :, :128, 2].astype("i2")
        sign = 1 - 2 * r["pair"]
        evidence = int((sign * (diff[1] - diff[0]) > 60).sum())
        opposite = int((sign * (diff[1] - diff[0]) < -60).sum())
        assert evidence > 100 and evidence > opposite
        row.update(
            views=[x[:16] for x in r["views"]],
            evidence=evidence,
            opposite=opposite,
        )
    assert r["tokens"] == 1536 and r["pre"] == 384 and r["frame"] == "brief"
    assert r["read_at"] == 1 and r["chunk"] == 4 and r["skip"] and r["flush"]
    assert r["prompt"] == ("base" if r["base"] == "ora" else "brief")
    a = r["language"]
    pre, post = a["turns"]
    assert pre["cached"] == pre["history"] == 0
    assert pre["written"] == a["pre_words"] and post["written"] == a["post_words"]
    assert a["words"] == pre["written"] + post["written"] <= 1536
    assert (
        r["reveal_ms"]
        <= a["update_sent"]
        <= a["arrived"]
        <= post["request"]
        <= post["first"]
        == a["first_after"]
    )
    assert pre["done"] <= post["request"]
    if "answer_ms" in row:
        assert a["first_after"] <= row["answer_ms"] <= post["done"]
    if a["active"]:
        assert r["kind"] in ("stream", "wait", "mask")
        assert a["interrupted"] and not a["pre_complete"]
        assert post["history"] == pre["added"] + pre["written"]
        assert post["cached"] == post["history"] - 1 > 0 and post["cached"] % 4 == 0
    else:
        assert post["cached"] == post["history"] == 0
    if a["interrupted"]:
        assert a["arrived"] <= a["notify"] <= a["interrupted"] <= post["request"]
    if r["kind"] in ("fresh", "off"):
        assert pre["written"] == 1
    row.update(
        continued=a["active"],
        pre_complete=a["pre_complete"],
        pre=pre["written"],
        post=post["written"],
        cache=post["cached"],
        added=post["added"],
        arrived=a["arrived"],
        interrupted=a["interrupted"],
        new_token_ms=post["first"],
        prompt_ms=round(post["first"] - post["request"], 4),
        used_new=r["kind"] != "mask",
    )


def build(root, dev=False):
    questions_by_id = questions("dev" if dev else "test", 5 if dev else 20)
    out = {}
    for name in ["glow1"] if dev else ["lightq", "lighto", "lightp"]:
        head = "orabase1.npz" if name == "lighto" else "read1.npz"
        trial = export(root, [name], head, True)[name]
        for r in trial:
            verify_picture(root / name, r, questions_by_id[key(r)])
        out[name] = trial
    sub = "glow1fx" if dev else "lightfx"
    fx = counter.extract(root / sub)
    counter.validate(fx)
    for r in fx:
        f = (
            Path(sub)
            / r["method"]
            / r["family"]
            / f"{r['case']:03d}"
            / f"{r['pair']}.json"
        )
        src = read(root / f)
        check = read(root / "audit" / f)
        question = questions_by_id[key(r)]
        assert src["when"] == question["when"] and src["palette"] == question["palette"]
        assert check["verified"] and check["goal"] == r["request"] == question["goal"]
        assert check["success"] == r["success"] and check["steps"] == r["steps"]
        if r["method"] == "identical":
            source = "glow1" if dev else "lightq"
            original = root / source / "stream" / Path(*f.parts[2:])
            with (
                np.load(original.with_suffix(".npz")) as old,
                np.load((root / f).with_suffix(".npz")) as new,
            ):
                for name in ("states", "actions", "checks"):
                    np.testing.assert_array_equal(old[name], new[name])
        r["replay"] = True
    return {"dev": dev, "runs": out, "interventions": fx}


def live(r):
    return r.get("choice_live", False) and r["choice"] == r["goal"]


def stats(rows):
    data = sorted(rows, key=key)
    n = len(data)
    pairs = list(zip(data[::2], data[1::2], strict=True))
    prekeys = ("before_states", "before_actions", "before_images")
    exactly = [(x, y) for x, y in pairs if all(x[k] == y[k] for k in prekeys)]
    ret = {
        "n": n,
        "passed": sum(x["ok"] for x in data),
        "same_state": sum(x["before_states"] == y["before_states"] for x, y in pairs),
        "same_pixels": sum(x["before_images"] == y["before_images"] for x, y in pairs),
        "same_action": sum(
            x["before_actions"] == y["before_actions"] for x, y in pairs
        ),
        "same_all": len(exactly),
        "same_all_both": sum(x["ok"] and y["ok"] for x, y in exactly),
        "started_before_light": sum(
            (x["motion_ms"] or 1e9) < x["lamp_ms"] for x in data
        ),
        "reveal_lag_max_ms": round(max(x["lamp_ms"] - 50 * x["when"] for x in data), 4),
    }
    if "base" not in data[0]:
        return ret
    active = [x for x in data if x["continued"]]
    both = [(x, y) for x, y in pairs if x["continued"] and y["continued"]]
    for x, y in pairs:
        assert x["views"][0] == y["views"][0] and x["views"][1] != y["views"][1]
    ret.update(
        selected=sum(live(x) for x in data),
        reached_given_correct=sum(live(x) and x["ok"] for x in data),
        both_live=sum(live(x) and live(y) for x, y in pairs),
        same_all_answered_both=sum(live(x) and live(y) for x, y in exactly),
        min_pixels=min(x["evidence"] for x in rows),
        max_opposite=max(x["opposite"] for x in rows),
        reused=len(active),
        reused_ok=sum(x["ok"] for x in active),
        reused_correct=sum(live(x) for x in active),
        reused_pairs=len(both),
        reused_both=sum(x["ok"] and y["ok"] for x, y in both),
        stop_before=sum(x["pre_complete"] for x in rows),
        cache_median=q(x["cache"] for x in active),
        median_pre=q(x["pre"] for x in data),
        median_post=q(x["post"] for x in data),
        prompt_ms=q(x["prompt_ms"] for x in rows),
        first_after_ms=q(x["new_token_ms"] - x["lamp_ms"] for x in data),
        first_after_95_ms=q((x["new_token_ms"] - x["lamp_ms"] for x in data), 0.95),
        to_readout_ms=q(
            x["accepted_ms"] - x["lamp_ms"] for x in rows if x.get("choice_live")
        ),
        to_readout_95_ms=q(
            (x["accepted_ms"] - x["lamp_ms"] for x in rows if x.get("choice_live")),
            0.95,
        ),
        late_or_absent=sum(not x.get("choice_live") for x in data),
        choice_motion_ms=q(
            x["accepted_ms"] - x["motion_ms"]
            for x in rows
            if x.get("choice_live") and x["motion_ms"]
        ),
    )
    return ret


def compare(rows, other):
    kv = {key(x): x for x in other}
    pairs = [(x, kv[key(x)]) for x in rows]
    valid = [(x, y) for x, y in pairs if x.get("choice_live") and y.get("choice_live")]
    return {
        "both_received": len(valid),
        "lag_delta_ms": q(
            (x["accepted_ms"] - x["lamp_ms"]) - (y["accepted_ms"] - y["lamp_ms"])
            for x, y in valid
        ),
        "first_delta_ms": q(
            (x["new_token_ms"] - x["lamp_ms"]) - (y["new_token_ms"] - y["lamp_ms"])
            for x, y in pairs
        ),
        "only_this": sum(x["ok"] and not y["ok"] for x, y in pairs),
        "only_other": sum(y["ok"] and not x["ok"] for x, y in pairs),
        "correct_only_this": sum(live(x) and not live(y) for x, y in pairs),
        "correct_only_other": sum(live(y) and not live(x) for x, y in pairs),
    }


def measure(d):
    dev = d["dev"]
    primary = "glow1" if dev else "lightq"
    qs = questions("dev" if dev else "test", 5 if dev else 20)
    initial = {}
    table = defaultdict(list)
    for name, rows in d["runs"].items():
        for r in rows:
            assert r["replay"] and r["deadline"] == 12000
            z = qs[key(r)]
            assert (
                r["goal"] == z["goal"]
                and z["layout"] == r["scene"]
                and z["when"] == r["when"]
            )
            sig = tuple(r[v] for v in ("init", "reset", "initial_view"))
            assert initial.setdefault((r["family"], r["case"]), sig) == sig
            if "base" in r:
                assert r["used_new"] == (r["kind"] != "mask")
            table[name + "/" + r["kind"]].append(r)
    assert len(set(initial.values())) == len(qs) // 2
    assert len(table) == (5 if dev else 10)
    assert all(
        len(g) == len(qs) and {key(x) for x in g} == set(qs) for g in table.values()
    )
    unique = primary + "/stream"
    baselines = [primary + "/" + k for k in ("cut", "fresh", "mask", "off")]
    if not dev:
        baselines += ["lightq/wait", "lightp/direct", "lightp/raw", "lighto/fresh"]
    out = summarize(
        d, unique if dev else "lightp/direct", [unique + "," + k for k in baselines]
    )
    out["visual"] = {k: stats(v) for k, v in table.items()}
    out["delays"] = {
        str(i): stats([x for x in table[unique] if x["when"] == i])
        for i in (15, 23, 31, 39)
    }
    out["pair_delta"] = {
        k: compare(table[unique], table[k]) for k in baselines if "base" in table[k][0]
    }
    bag = d["interventions"]
    counter.validate(bag)
    index = {key(x): x for x in table[unique]}
    assert len([r for r in bag if r["method"] == "identical"]) == len(index)
    for r in bag:
        a = index[key(r)]
        assert r["replay"] and r["request"] == a["goal"]
        if r["method"] == "identical":
            assert a["ok"] == r["success"] and a["steps"] == r["steps"]
        if r["method"] in ("flip", "mute"):
            assert r["same_steps"] == r["arrival"]
    out["swaps"] = counter.summarize(bag)
    out["changes"] = {
        k: sum(x["changed"] == x["arrival"] + 1 for x in bag if x["method"] == k)
        for k in ("flip", "mute")
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    if a.root:
        d = build(a.root, a.dev)
        measure(d)
        save(a.path, d)
    else:
        print(
            json.dumps(measure(get(a.path)), indent=2, sort_keys=True, allow_nan=False)
        )
