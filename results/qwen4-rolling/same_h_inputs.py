"""Create a private batch of exact saved policy inputs. No response labels go to Qwen4."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from switch_goals import inspect, parse

NAMED = {
    3: ("book", "mug"),
    7: ("bowl", "cream cheese"),
    12: ("salad dressing", "ketchup"),
    13: ("salad dressing", "ketchup"),
    14: ("barbecue sauce", "cream cheese"),
    16: ("milk", "cream cheese"),
    17: ("milk", "cream cheese"),
}


def prepare(session, clean, reaction, dest):
    dest.mkdir(exist_ok=False, parents=True)
    plan = json.loads((session / "plan.json").read_text())
    assert len(plan) == 24
    data, entries, full, extra = [], [], [], []
    rows, groups = inspect(session)
    families = {r[0] for r in rows}
    files = [
        p
        for p in sorted((session / "changed").glob("train-*/targets/*.npz"))
        if p.stem.split("_")[0] in families
    ]
    assert len(files) == len(rows) == 306
    src = sorted({rows[j][1] for j in groups["object"]})
    assert len(src) == 73

    def add(kind, index, pair, h, obs, target, cluster):
        assert h.shape == (2, 9, 2048) and np.isfinite(h).all()
        assert not np.array_equal(h[0], h[1])
        n = len(entries)
        entries.append(
            {"kind": kind, "index": index, "names": target, "source": cluster}
        )
        full.append(h.astype(np.float32))
        if target:
            shutil.copyfile(obs, dest / f"{n:03d}.png")
            # Only the exact two input transcripts are passed to the continuation client.
            data.append({"n": n, "initial": pair["initial"], "new": pair["new"]})

    for i, item in enumerate(plan):
        obs = session / "prepared" / item["folder"] / "observations"
        row = next(
            x
            for x in json.loads((obs / "inputs.json").read_text())
            if x["id"] == item["key"]
        )
        im = reaction / "observe_frames" / f"{i:03d}.png"
        with Image.open(im) as image:
            digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        hv = []
        for name in ("keep", "now"):
            with np.load(
                reaction / "reaction" / f"{i:03d}_{name}_policy.npz", allow_pickle=False
            ) as z:
                assert digest == z["digests"][0]
                assert np.array_equal(z["first"][0], z["last"][0])
                assert z["words"].tolist() == [name == "now"] * len(z["words"])
                hv.append(z["first"])
                if i == 16:
                    extra.append(z["last"])
        add(
            "episode",
            i,
            {"initial": row["initial"], "new": ["", row["new"]]},
            np.stack(hv),
            im,
            NAMED.get(i),
            None,
        )
    for j in groups["object"]:
        p = files[j]
        assert p.stem.split("_")[0] == rows[j][0]
        obs = p.parent.parent / "observations" / (p.stem + ".json")
        words = json.loads(obs.read_text())
        labels = [parse(t) for t in words["new"]]
        assert labels[0][1] == labels[1][1]
        names = [name if name != "other bowl" else "bowl" for name, _ in labels]
        assert names[0] != names[1]
        with np.load(clean / "serial" / p.name, allow_pickle=False) as z:
            add(
                "pair",
                j,
                words,
                z["h"],
                obs.with_suffix(".png"),
                names,
                src.index(rows[j][1]),
            )
    assert len(full) == 130 and len(data) == 113 and np.shape(extra) == (2, 130, 2048)
    np.savez_compressed(dest / "saved.npz", first=np.stack(full), milk=np.stack(extra))
    (dest / "inputs.json").write_text(json.dumps(data))
    (dest / "labels.json").write_text(json.dumps(entries))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "clean", "reaction", "dest"):
        ap.add_argument("--" + k, type=Path, required=True)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    prepare(a.session, a.clean, a.reaction, a.dest)
