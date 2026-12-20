"""Collect causal averages of frozen Qwen4 states. Never save generated text, token IDs or rationales."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from language import Talk
from orders import FAMILY, PEOPLE, SITES, brief, make
from scene import STOCK

WINDOWS = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)


class Partial:
    def __init__(self, width=2048):
        self.pool = np.zeros(width, "f")
        self.n = 0
        self.states = []
        self.index = []

    def update(self, n, now, h, answer):
        if answer:
            return
        if n > WINDOWS[-1]:
            return
        self.pool += h
        self.n += 1
        if n in WINDOWS:
            self.states.append((self.pool / self.n).astype("f2"))
            self.index.append(n)

    def six(self):
        return bool(len(self.states) >= 6)


def train_questions(i):
    rng = random.Random(147341 + i)
    for y in range(5):
        fam = int(y > 2)
        pic = FAMILY[fam]
        sites = [0, 1, 2] if fam == 0 else [3, 4, -1]
        names = rng.sample(PEOPLE["train"], 3)
        rng.shuffle(sites)
        ls = [SITES[k] if k >= 0 else "spare station" for k in sites]
        owner = names[sites.index(y)]
        v = rng.randrange(6)
        rows = [f"{a} has the {b}." for a, b in zip(names, ls, strict=True)]
        if v == 0:
            q = brief(y, fam, rng)
        elif v == 1:
            q = f"Take the {pic}. " + " ".join(rows) + f"Use {owner}'s choice."
        elif v == 2:
            q = f"Deliver the {pic} to the station assigned to {owner}. " + " ".join(
                rows
            )
        elif v == 3:
            q = (
                f"Move the {pic} to the location reserved for {owner}. "
                + ", ".join(f"{n}: {place}" for n, place in zip(names, ls, strict=True))
                + "."
            )
        elif v == 4:
            q = (
                f"Carry the {pic}. "
                + " ".join(rows)
                + f"Ignore other people. This delivery is for {owner}."
            )
        else:
            q = f"Place the {pic} at the {SITES[y]}. The previous delivery for {owner} is done."
        yield {
            "split": "train",
            "family": "lookup",
            "case": i,
            "pair": y,
            "object": fam,
            "goal": y,
            "question": q,
        }


def rgb(path):
    # Match the online path: 128-square per camera, oriented as in openpi.
    with np.load(path) as f:
        return np.concatenate(f["rgb"][0], axis=1)


def bank(a):
    if a.split == "train":
        paths = []
        for name in ("teach", "jitter"):
            for i in sorted(Path(name).glob("?????")):
                if files := sorted(i.glob("[01234].npz")):
                    paths.append(files[0])
        assert len(paths) > 10
        for i in range(a.count):
            for item in train_questions(i):
                if a.image_map:
                    key = f"lookup-{i:04d}-{item['pair']}-low"
                    idx = a.image_map[key]
                    path = next(p for p in paths if p.parent.name == idx)
                else:
                    path = paths[(5 * i + item["pair"]) % len(paths)]
                yield item, path, "low"
    elif a.split == "dev":
        for family in ("roster", "transfer"):
            for q in make("dev", family, 15):
                for effort in ("off", "low"):
                    yield q, Path(f"dry/{q['case'] % 2:05d}/0.npz"), effort
        for y in range(5):
            for effort in ("off", "low"):
                yield (
                    {
                        "split": "dev",
                        "family": "direct",
                        "case": 0,
                        "pair": y,
                        "object": int(y > 2),
                        "goal": y,
                        "question": STOCK[y],
                    },
                    Path("dry/00000/0.npz"),
                    effort,
                )


def main(a):
    a.image_map = json.loads(a.image_map.read_text()) if a.image_map else {}
    dest = a.out / a.split
    dest.mkdir(parents=True, exist_ok=True)
    client = Talk()
    head = client.head()
    np.save(a.out / "readout.npy", head)
    seq = list(bank(a))
    random.Random(617437).shuffle(seq)
    for j, (q, f, effort) in enumerate(seq):
        key = f"{q['family']}-{q['case']:04d}-{q['pair']}-{effort}"
        p = dest / (key + ".json")
        if p.exists():
            continue
        v = Partial(client.width)
        m, prompt, answer, t = client.ask(
            rgb(f), q["question"], effort, cap=a.limit, callback=v.update
        )
        ready = answer is not None
        probs = (
            (head @ answer).reshape(5, 2).max(1) if ready else np.zeros(5, dtype="f")
        )
        arg = int(probs.argmax()) if ready else -1
        rec = {
            **m,
            **{k: q[k] for k in ("family", "case", "pair", "goal", "object")},
            "score_top": arg,
            "match": arg == q["goal"],
            "image_key": f.parent.name,
        }
        path = p.with_suffix(".npz")
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(
            tmp,
            prompt=prompt.astype("f2"),
            partial=np.array(v.states),
            when=v.index,
            last=answer.astype("f2") if ready else np.zeros(2048, "f2"),
            decision=probs,
            millis=np.stack((t[:, 0], (t[:, 1] - t[0, 1]) / 1.0e6), axis=-1),
        )
        tmp.replace(path)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, allow_nan=False))
        tmp.replace(p)
        print(
            j,
            len(seq),
            key,
            int(rec["match"]),
            m["code"],
            arg,
            m["reason"],
            round(m["ms"], 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "train"])
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--limit", type=int, default=640)
    p.add_argument("--image-map", type=Path)
    main(p.parse_args())
