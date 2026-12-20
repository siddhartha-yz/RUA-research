"""Did feedback training transfer to objects never moved during that training?"""

import argparse
import json
from pathlib import Path

from report import get
from slip_report import clean, compare, summarize, verify
from transfer_suite import JOBS, MODELS

from extract import save


def collect(root, folder, start=27200, count=40):
    rows = []
    for j in range(start, start + count):
        for tag in MODELS:
            ref = {}
            for name, (_, _, sides) in JOBS.items():
                for side in sides:
                    path = Path(folder) / tag / name / str(j) / str(side)
                    rows.append(
                        verify(root, path, tag, j, name, side, ref, conditions=JOBS)
                    )
    return rows


def describe(pairs, amount, shared=False):
    names = (
        ("base", "AC", "AR", "BC", "BR")
        if shared
        else ("base", "seen", "unseen", "seen_control", "unseen_control")
    )
    d = {k: summarize([z[k] for z in pairs], amount) for k in names}
    comparisons = (
        [("AR", "AC"), ("BR", "BC")]
        if shared
        else [
            ("unseen", "unseen_control"),
            ("seen", "seen_control"),
            ("seen", "unseen"),
            ("seen", "base"),
            ("unseen", "base"),
            ("seen_control", "unseen_control"),
        ]
    )
    for a, b in comparisons:
        k = a + "_minus_" + b
        d[k] = compare(pairs, a, b)
        d[k + "_clean"] = compare(pairs, a, b, True)
        d[k + "_clean"].update(
            first=sum(z[a]["ok"] for z in pairs if clean(z[a]) and clean(z[b])),
            second=sum(z[b]["ok"] for z in pairs if clean(z[a]) and clean(z[b])),
        )
    return d


def stats(rows, start=27200, count=40):
    records = {(r["layout"], r["group"], r["side"], r["tag"]): r for r in rows}
    assert len(rows) == len(records) == count * len(MODELS) * 30
    initial = {}
    networks = {}
    entries = {}
    for j in range(start, start + count):
        for group, (item, tick, sides) in JOBS.items():
            for side in sides:
                trials = {tag: records[j, group, side, tag] for tag in MODELS}
                for tag, z in trials.items():
                    assert z["item"] == item and z["tick"] == tick
                    state = (z["initial"], z["start"])
                    assert initial.setdefault(j, state) == state
                    assert networks.setdefault(tag, z["net"]) == z["net"]
                if item not in (0, 6):
                    a, b = ("A", "B") if item in (2, 4) else ("B", "A")
                    trials = {
                        "base": trials["base"],
                        "seen": trials[a + "R"],
                        "unseen": trials[b + "R"],
                        "seen_control": trials[a + "C"],
                        "unseen_control": trials[b + "C"],
                    }
                entries.setdefault(group, []).append(trials)
    assert len(set(initial.values())) == count
    assert len(set(networks.values())) == len(MODELS)
    out = {"weights": networks}
    for label in ("early", "main", "still"):
        trials = []
        size = 1 if label == "still" else 2
        for i in (0, 1, 2, 4, 5, 6):
            name = f"{i}-{label}"
            out[name] = describe(entries[name], size, i in (0, 6))
            if i not in (0, 6):
                trials.extend(entries[name])
        out[label] = describe(trials, 4 * size)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--source", default="transferGrid")
    a = p.parse_args()
    if a.root is not None:
        data = collect(a.root, a.source)
        stats(data)
        save(a.file, data)
    else:
        print(json.dumps(stats(get(a.file)), sort_keys=True, indent=1, allow_nan=False))
