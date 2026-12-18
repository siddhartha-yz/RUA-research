"""Diagnostic only. Match two genuine replacement instructions at their first distinct control."""

import argparse
import collections
import functools
import hashlib
import itertools
import json
import operator
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from extract import STEP, get_frame, image_file, load, pairs, utterances


def build(tf, group, folder):
    assert len(group) == 3
    cases = []
    obj = [load(tf, p["branches"]["intervention"]) for p in group]
    k = group[0]["fork"]["physics_fork_tick"]
    stem = hashlib.sha256(group[0]["family_id"].encode()).hexdigest()[:24]
    for a, b in itertools.combinations(range(3), 2):
        x, y = obj[a], obj[b]
        d = pairs.difference(x["a"][k:], y["a"][k:])
        assert d is not None and d == pairs.difference(x["past"][k:], y["past"][k:])
        j = k + int(d)
        tx, im = get_frame(x, j)
        ty, other = get_frame(y, j)
        texts = [utterances(m["meta"], j * STEP) for m in (x, y)]
        eq = {
            "same_history": np.array_equal(x["past"][:j], y["past"][:j]),
            "same_state": np.array_equal(x["state"][: j + 1], y["state"][: j + 1]),
            "same_rgb": tx == ty and np.array_equal(im, other),
            "different_words": all(len(t) == 2 for t in texts)
            and texts[0][0] == texts[1][0]
            and texts[0][1] != texts[1][1],
            "valid": all(
                len(m["a"]) >= j + 10 and m["mask"][j : j + 10].all() for m in (x, y)
            ),
        }
        eq = {key: bool(value) for key, value in eq.items()}
        key = f"{stem}_{a}{b}"
        cases.append(dict(key=key, offset=int(d), **eq))
        if not all(eq.values()):
            continue
        # Every pair is scored on the identical observation. Labels stay in a separate directory.
        obs = folder / "observations"
        image_file(obs / (key + ".png"), im)
        (obs / (key + ".json")).write_text(
            json.dumps({"initial": texts[0][0], "new": [t[1] for t in texts]})
        )
        np.savez_compressed(
            folder / "targets" / (key + ".npz"),
            state=x["state"][j - 1 : j + 1],
            prev=x["past"][j - 1],
            age=j - tx,
            task=x["meta"]["task_key"],
            demo=x["meta"]["scene"]["demo_id"],
            offset=int(d),
            target=np.stack([m["a"][j : j + 10] for m in (x, y)]),
        )
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true")
    source.add_argument("--shard-dir", type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    shards = pairs.load_index("shards.json", pairs.SHARDS_HASH, out)["shards"][:24]
    groups = collections.defaultdict(list)
    for p in pairs.load_index("manifest.json", pairs.MANIFEST_HASH, out)["pairs"]:
        if p["paradigm"] == "multibranch_switch":
            groups[p["family_id"]].append(p)

    def run(s):
        folder = out / s["id"]
        report = folder / "cases.json"
        if report.exists():
            return json.loads(report.read_text())
        for name in ["observations", "targets"]:
            (folder / name).mkdir(exist_ok=True, parents=True)
        todo = [
            g
            for g in groups.values()
            if g[0]["branches"]["reference"] in s["episode_ids"]
        ]
        cases = []
        if todo:
            dest = out / (s["id"] + ".tar")
            if args.shard_dir:
                dest = args.shard_dir / Path(s["path"]).name
            elif not dest.exists():
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    part = Path(tmp) / "current.tar"
                    pairs.download(s, part)
                    part.replace(dest)
            with dest.open("rb") as fd:
                assert hashlib.file_digest(fd, "sha256").hexdigest() == s["sha256"]
            with tarfile.open(dest, mode="r:") as tf:
                for g in todo:
                    cases.extend(build(tf, g, folder))
            if args.download:
                dest.unlink()
        report.write_text(json.dumps(cases))
        print(
            s["id"],
            len(cases),
            len(list((folder / "targets").glob("*.npz"))),
            flush=True,
        )
        return cases

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = functools.reduce(operator.iadd, pool.map(run, shards), [])
    assert len(rows) == 378
    print(
        len(rows),
        {
            key: sum(r[key] for r in rows)
            for key in rows[0]
            if isinstance(rows[0][key], bool)
        },
    )


if __name__ == "__main__":
    main()
