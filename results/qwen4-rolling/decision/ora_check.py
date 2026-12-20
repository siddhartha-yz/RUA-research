"""Independently count the public Ora figure samples and deployment timestamps.

Read public numeric fields only. Never rehost the original demos or text.
Usage: python ora_check.py PRIVATE_DIRECTORY OUTPUT.json [--fetch]
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np

HOST = "https://ora-omni.github.io/"
PERIOD = 1000 * 5 / 30


def download(root, url, path):
    dst = root / path
    if dst.exists():
        return
    temp = dst.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "--retry",
            "4",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--max-time",
            "90",
            "--max-filesize",
            "50000000",
            "--proto",
            "=https",
            "--fail",
            "--silent",
            "--show-error",
            HOST + url,
            "-o",
            str(temp),
        ],
        check=True,
    )
    if path.endswith(".json"):
        json.loads(temp.read_bytes())
    temp.replace(dst)


def fetch(root):
    (root / "logs").mkdir(exist_ok=True, parents=True)
    download(root, "", "index.html")
    asset = re.search(
        r'src="/(assets/index-[\w-]+\.js)"', (root / "index.html").read_text()
    )[1]
    download(root, asset, "blog.js")
    download(root, "gallery/index.json", "index.json")
    for row in json.loads((root / "index.json").read_bytes())["clips"]:
        name = row["demo"]
        assert re.fullmatch(r"[\w-]+", name)
        download(root, "demos/" + name + "/episode.json", "logs/" + name + ".json")


def stats(x):
    if not x:
        return {"n": 0}
    return dict(
        n=len(x),
        over=sum(float(v) > PERIOD for v in x),
        **{
            f"p{p}": round(float(np.percentile(x, p)), 4)
            for p in (0, 50, 90, 95, 99, 100)
        },
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plot(root):
    source = (root / "blog.js").read_text()

    def values(label):
        var = re.search(label + r"Ms:(\w+)", source[source.index("={actionMs:") :])[1]
        return json.loads(re.search(r"\b" + var + r"=(\[[\d. ,]+\])", source)[1])

    return {label: stats(values(label)) for label in ("action", "reasoning")}


def measure(z):
    assert z.get("sim") is None and z["actionHz"] == 30 and z["actionsPerChunk"] == 5
    obs = {v["seq"]: v for v in z["observations"]}
    plans = {v["turn"]: v for v in z["reasoning"]}
    acts = {v["turn"]: v for v in z["chunks"]}
    assert set(acts).isdisjoint(plans)
    commands = z["command"]
    hz = commands["hz"]
    q = np.asarray(commands["q"])
    assert hz == 30 and q.ndim == 2 and q.shape[1] == 14 and np.isfinite(q).all()
    # These are rounded numbers in a public visualization file, not sampled motor feedback.
    # same[i] compares the ith row with its successor. Use the same fixed
    # duration before receipt for both categories, irrespective of the gap.
    same = np.all(q[1:] == q[:-1], axis=1)
    out = []
    last = None
    for t, r in sorted(acts.items()):
        assert len(r["tokens"]) == 5
        take = obs[r["obsSeq"]]
        # A few final chunks carry a zero RTT and copy obsT into sent.
        # Use the actual observation table for all send timestamps.
        assert take["t"] == r["obsT"]
        if r["rttMs"] != 0:
            assert abs(take["sent"] - r["sent"]) < 1e-6
        prev = plans.get(t - 1)
        if prev and prev["obsSeq"] is not None:
            origin = obs[prev["obsSeq"]]
            assert t - 2 not in plans
            assert origin["t"] == prev["obsT"] and prev["end"] <= take["sent"] + 1e-6
        elif prev:
            origin = None
        else:
            origin = take
        opening = t == min(acts)
        category = (
            "opening"
            if opening
            else "after_text"
            if prev
            else "direct"
            if t - 1 in acts and not take["repeat"]
            else "unmatched"
        )
        j = int(np.floor((r["recv"] - commands["t0"]) * hz))
        assert 6 <= j < len(q)

        def unchanged(before, offset=0):
            end = j + offset
            if end >= len(q):
                return None
            return bool(same[end - before : end].all())

        if category == "after_text":
            assert origin is not None and origin["seq"] + 1 == take["seq"]
        window = z.get("window")
        row = dict(
            group=category,
            repeat=bool(take["repeat"]),
            command=dict(
                last_step=unchanged(1),
                two_steps=unchanged(2),
                three_steps=unchanged(3),
                four_steps=unchanged(4),
                three_early=unchanged(3, -1),
                three_late=unchanged(3, 1),
            ),
            previously_moving=not unchanged(3, -3),
            shown=window is not None and window[0] <= r["recv"] <= window[1],
            same=bool(prev and prev["obsT"] == r["obsT"]),
            age=1000 * (r["recv"] - r["obsT"]),
            full=None if origin is None else 1000 * (r["recv"] - origin["sent"]),
            rtt=1000 * (r["recv"] - take["sent"]),
            gap=None if opening else 1000 * (r["recv"] - last["recv"]),
            decode=None if not prev else 1000 * (prev["end"] - prev["start"]),
            server=r.get("inferMs"),
        )
        assert row["age"] >= row["rtt"] - 1e-5 and row["rtt"] >= 0
        out.append(row)
        last = r
    return out


def command_counts(group):
    def count(rows, key):
        values = [r["command"][key] for r in rows if r["command"][key] is not None]
        return {"unchanged": sum(values), "n": len(values)}

    if not group:
        return {}
    return {
        **{key: count(group, key) for key in group[0]["command"]},
        "three_after_change": count(
            [r for r in group if r["previously_moving"]], "three_steps"
        ),
        "three_in_window": count([r for r in group if r["shown"]], "three_steps"),
    }


def summarize(rows):
    result = {}
    for k in ("opening", "direct", "after_text", "unmatched", "all"):
        group = [r for r in rows if k == "all" or r["group"] == k]
        result[k] = dict(
            n=len(group),
            repeat=sum(r["repeat"] for r in group),
            command=command_counts(group),
            same=sum(r["same"] for r in group),
            **{
                m: stats([r[m] for r in group if r[m] is not None])
                for m in ("age", "full", "rtt", "gap", "decode", "server")
            },
        )
    return result


def study(root):
    out = {}
    all_rows = []
    for clip in json.loads((root / "index.json").read_text())["clips"]:
        name = clip["demo"]
        assert re.fullmatch(r"[\w-]+", name) and name not in out
        p = root / "logs" / (name + ".json")
        z = json.loads(p.read_bytes())
        if z.get("sim") is not None:
            out[name] = dict(sha=digest(p), skip="sim")
            continue
        try:
            rows = measure(z)
        except Exception:
            print("Review data format in", name)
            raise
        out[name] = dict(
            sha=digest(p), plans=len(z["reasoning"]), counts=summarize(rows)
        )
        all_rows.extend(rows)
    result = dict(
        index=digest(root / "index.json"),
        source=digest(root / "blog.js"),
        chart=plot(root),
        clips=out,
        total=summarize(all_rows),
    )
    return result


def main(args):
    root = args.raw
    if args.fetch:
        fetch(root)
    report = study(root)
    print(report["chart"], len(report["clips"]))
    for k, d in report["total"].items():
        print(k, d["n"], d["same"], d["repeat"], d["age"], d["full"])
        if k in ("direct", "after_text"):
            print(k, d["command"])
    args.out.write_text(json.dumps(report, allow_nan=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    main(p.parse_args())
