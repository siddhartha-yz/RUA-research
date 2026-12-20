"""Recompute the public results, or compact private files with --pack."""

import argparse
from collections import Counter, defaultdict
import gzip
from pathlib import Path
import json
import math
import numpy as np
import closed_score as closed
from causal_paths import summarize as transferred
from orders import orders, brief
from reach_score import report, other


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    with gzip.open(p, "wt") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)


def summary(v):
    return dict(
        zip(
            ("median", "p95", "p99", "max"),
            np.percentile(v, [50, 95, 99, 100]).round(4).tolist(),
        )
    )


def items(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def batch(p):
    return [v for f in sorted(p.glob("*.json")) for v in read(f)]


def export(p):
    test = {}
    for group in ("raw", "map"):
        tag = "adapter1" if group == "raw" else "adapter_map1"
        steps = read(p / tag / "train.json")
        assert steps["best"] == max(steps["runs"], key=lambda r: r["slot"])["step"]
        train = batch(p / "metadata" / (group + "train"))
        valid = batch(p / "metadata" / (group + "dev"))
        check = batch(p / "metadata" / (group + "check"))
        assert [r["sha"] for r in check] == [r["sha"] for r in valid]
        assert len(train) == steps["train_count"] and len(valid) == steps["dev_count"]
        prior = batch(p / (group + "prior"))
        assert len(prior) == 906
        all_cases = [batch(p / (group + kind)) for kind in ("plain", "base", "adapt")]
        for u in all_cases:
            assert len(u) == 1920
            assert not set(r["sha"] for r in u).intersection(
                r["sha"] for r in train + valid
            )
        assert all(
            len({r["sha"] for r in triple}) == 1
            for triple in zip(*all_cases, strict=True)
        )

        def compact(rows):
            return [
                {
                    k: v
                    for k, v in r.items()
                    if k
                    in (
                        "task",
                        "scene",
                        "family",
                        "j",
                        "labels",
                        "slots",
                        "code",
                        "action",
                        "unconstrained",
                        "elapsed_ms",
                        "api_ms",
                        "idx",
                        "source",
                        "side",
                        "tag",
                        "branch",
                    )
                }
                for r in rows
            ]

        test[group] = dict(
            training=steps,
            counts=dict(Counter(r["family"] for r in train)),
            dev=compact(valid),
            check=compact(check),
            prior=compact(prior),
            **{
                k: compact(d)
                for k, d in zip(("plain", "base", "adapt"), all_cases, strict=True)
            },
        )
    write(p / "choices.json.gz", test)
    order = items(p / "orders.jsonl")
    assert len(order) == 288
    hashes = defaultdict(set)
    for r in order:
        hashes[r["num"], r["branch"], r["words"]].add(r.pop("sha"))
    assert len(hashes) == 96 and all(len(h) == 1 for h in hashes.values())
    write(p / "orders.json.gz", order)
    old = items(p / "frozen.jsonl")
    repeat = items(p / "repeat.jsonl")
    fields = (
        "source",
        "idx",
        "tag",
        "side",
        "branch",
        "family",
        "y",
        "code",
        "unconstrained",
        "mass",
        "elapsed_ms",
        "api_ms",
        "length",
    )
    gray = [{k: r[k] for k in fields if k in r} for r in items(p / "gray.jsonl")]
    matched = {r["sha"]: r for r in old}
    assert len(repeat) == 332
    values = []
    for r in repeat:
        q = matched[r["sha"]]
        values.append(
            [
                q["code"],
                r["code"],
                q["unconstrained"],
                r["unconstrained"],
                q["mass"],
                r["mass"],
            ]
        )
    write(p / "checks.json.gz", dict(gray=gray, repeat=values))


def both(pairs):
    a, b, tie = 0, 0, 0
    for p, q in pairs:
        if p == q:
            tie += 1
        elif p:
            a += 1
        else:
            b += 1
    n = a + b
    return dict(
        first_only=a,
        second_only=b,
        ties=tie,
        sign_test=min(
            1.0, 2.0 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n
        ),
    )


def selections(xs, field="code"):
    flags = defaultdict(dict)
    for r in xs:
        i, j = r["task"], r["scene"]
        key = (i, j, r["family"])
        assert r["j"] not in flags[key]
        flags[key][r["j"]] = r[field] == r["labels"][-1]
    assert all(set(v) == {0, 1} for v in flags.values())
    return {k: all(v.values()) for k, v in flags.items()}


def accuracy(xs, field="code"):
    out = dict(n=len(xs), correct=sum(r[field] == r["labels"][-1] for r in xs))
    if "task" in xs[0]:
        x = selections(xs, field)
        out.update(
            pairs=len(x),
            both=sum(x.values()),
            held=sum(k[0] in (3, 7) for k in x),
            held_both=sum(v and k[0] in (3, 7) for k, v in x.items()),
        )
    if "slots" in xs[0]:
        out["per_slot"] = [
            sum(r["slots"][j] == r["labels"][j] for r in xs) for j in range(5)
        ]
    return out


def choices(data):
    out = {}
    for key, g in data.items():
        train = g["training"]
        assert sum(g["counts"].values()) == train["train_count"] == 2448
        fields = [
            ("plain", "code"),
            ("base", "code"),
            ("adapt", "code"),
            ("adapt", "action"),
        ]
        tab = dict(
            n_train=train["train_count"],
            by_kind=g["counts"],
            best=train["best"],
            dev_plain_slots=accuracy(g["dev"]),
            dev_trained_slots=accuracy(g["check"]),
        )
        for name, readout in fields:
            test = g[name]
            scores = {}
            for kind in ("direct", "omit", "spatial", "novel"):
                selected = [r for r in test if r["family"] == kind]
                scores[kind] = accuracy(selected, readout)
            tab[name if readout == "code" else "action"] = scores
        tab["prior"] = {
            k: accuracy([r for r in g["prior"] if r["family"] == k])
            for k in sorted({r["family"] for r in g["prior"]})
        }
        out[key] = tab
    for k in ("spatial", "novel", "direct", "omit"):
        v = {}
        for g in data:
            for method in ("plain", "base", "adapt"):
                v[g + "_" + method] = selections(
                    [q for q in data[g][method] if q["family"] == k]
                )

        def compare(a, b):
            assert v[a].keys() == v[b].keys()
            return both((v[a][z], v[b][z]) for z in v[a])

        out[k] = dict(
            plus_positions=compare("map_plain", "raw_plain"),
            raw_training=compare("raw_adapt", "raw_plain"),
            map_training=compare("map_adapt", "map_plain"),
        )
    return out


def reasoning(d):
    truth = {(p["num"], p["branch"]): p for p in orders()}
    assert len(d) == len(truth) * 6
    result = {"cases": brief()}
    for text in ("request", "direct"):
        groups = {}
        result[text] = {}
        for e in ("off", "low", "high"):
            xs = [q for q in d if q["effort"] == e and q["words"] == text]
            assert len(xs) == 48
            marks = {}
            for q in xs:
                key = (q["num"], q["branch"])
                assert key not in marks
                assert all(
                    truth[key][s] == q[s] for s in ("y", "sample", "scene", "family")
                )
                marks[key] = q["code"] == q["y"]
            group = [marks[j, 0] and marks[j, 1] for j in range(24)]
            groups[e] = group
            result[text][e] = dict(
                n=len(xs),
                correct=sum(marks.values()),
                both=sum(group),
                exchange=sum(group[:12]),
                relay=sum(group[12:]),
                sample=sum(q["code"] == q["y"] and q["sample"] for q in xs),
                invalid=sum(q["code"] < 0 for q in xs),
                no_end=sum(not q["finished"] for q in xs),
                ms=summary([q["ms"] for q in xs]),
                tokens=summary([q["total"] for q in xs]),
                thoughts=summary([q["reason_tokens"] for q in xs]),
            )
        result[text]["low_vs_off"] = both(zip(groups["low"], groups["off"]))
    return result


def clock_cases(rows):
    truth = {f"{p['num']:02d}{p['branch']}": p for p in orders() if p["sample"]}
    groups = defaultdict(dict)
    for r in rows:
        k = r["label"][-3:]
        g = r["label"][:-3]
        assert r["goal"] == truth[k]["y"] and r["i"] == truth[k]["scene"]
        assert r["clock"] and not r["teacher"] and r["steps"] == 140
        assert r["audit"]["arm_error"] < 1e-7 and r["audit"]["sim_error"] < 1e-7
        assert r["events"][0]["code"] == 10
        f = r["events"][1]
        assert f["plan"] and f["required"] <= f["used"] and f["observed"] <= f["used"]
        assert f["effort"] == ("off" if g == "short" else "low")
        assert f["at"] == (f["required"] if g == "serial" else r["events"][0]["used"])
        assert k not in groups[g]
        groups[g][k] = r
    assert len(groups) == 3 and all(g.keys() == truth.keys() for g in groups.values())
    out = {}
    for g, z in groups.items():
        v = list(z.values())
        plans = [r["events"][1] for r in v]
        out[g] = dict(
            n=len(v),
            decision=sum(r["goal"] == e["code"] for r, e in zip(v, plans)),
            done=sum(r["success"] for r in v),
            both=sum(
                z[k]["success"] and z[k[:-1] + "1"]["success"]
                for k in z
                if k.endswith("0")
            ),
            on_time=sum(u["observed"] <= u["required"] for u in plans),
            wait_s=summary([(u["used"] - u["required"]) * 0.1 for u in plans]),
            time_ms=summary([u["ms"] for u in plans]),
            steps_late=sum(r["late"] for r in v),
            missed_letter=sum(u["code"] < 0 for u in plans),
        )
    out["low_repeat"] = dict(
        same_code=sum(
            groups["serial"][k]["events"][1]["code"]
            == groups["overlap"][k]["events"][1]["code"]
            for k in truth
        ),
        same_length=sum(
            groups["serial"][k]["events"][1]["total"]
            == groups["overlap"][k]["events"][1]["total"]
            for k in truth
        ),
    )
    return out


def rebuild(p):
    aux = closed.load(p / "checks.json.gz")
    res = dict(
        first_second=report(p / "frozen.json.gz"),
        gray=other(aux["gray"]),
        repeat=sum(
            int(a == b and c == d and e == f) for a, b, c, d, e, f in aux["repeat"]
        ),
        slots=choices(closed.load(p / "choices.json.gz")),
        language=reasoning(closed.load(p / "orders.json.gz")),
    )
    assert len(aux["repeat"]) == 332
    for key, n in (
        ("frozen_held", 78),
        ("clock_frozen", 26),
        ("butter_frozen", 108),
        ("exchange_frozen", 72),
        ("orders_first", 36),
    ):
        data = closed.score(closed.load(p / (key + ".json.gz")))
        assert len(data) == n and all(not x["teacher"] and x["audit"] for x in data)
        assert len({(r["i"], r["label"], r["seed"]) for r in data}) == n
        tab = closed.summarize(data)
        res[key] = {k: v for k, v in tab.items() if not k[-1].isdigit()}
        if key == "orders_first":
            res["live"] = clock_cases(data)
        if key == "exchange_frozen":
            pairs = read(p / "causal_paths.json")
            assert len(pairs) == n
            by_key = {(r["i"], r["label"], r["seed"]): r for r in data}
            for r in pairs:
                d = by_key[r["i"], r["label"], r["seed"]]
                assert (
                    d["success"] == r["correct"]
                    and (r["donor_target"] in d["in_basket"]) == r["donor_in"]
                )
                assert (d["events"][1]["code"], d["events"][1]["forced"]) == (
                    r["original"],
                    r["donor"],
                )
            res["transfer"] = transferred(pairs)
    return json.loads(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    if args.pack:
        export(args.folder)
    x = rebuild(args.folder)
    report_path = args.folder / "metrics.json"
    if args.pack:
        report_path.write_text(json.dumps(x, allow_nan=False, indent=1) + "\n")
    else:
        assert x == read(report_path)
    print("verified", x["transfer"], x["live"]["low_repeat"])
    for g in ("raw", "map"):
        for k in ("plain", "base", "adapt", "action"):
            print(
                g,
                k,
                [
                    (n, v["correct"], v["both"], v["held_both"])
                    for n, v in x["slots"][g][k].items()
                ],
            )
