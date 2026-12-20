"""Match vocabulary and motor evidence at the very same answer boundary."""

import argparse
import json
from collections import Counter
from pathlib import Path

from place_time import report
from report import get


def key(x):
    return x["family"], x["case"], x["when"], x["pair"]


def compare(records, lexical):
    plain = records["runs"]["current"]
    old, new = (records["replays"][k] for k in ("identical", "mean"))
    words = {key(x): x for x in lexical["synonym"]}
    assert len(words) == len(plain) == 144
    matches = []
    for u, v, w in zip(plain, old, new, strict=True):
        r = words[key(u)]
        assert key(u) == key(v) == key(w)
        before = r["variants"]["answer"][0]
        after = r["variants"]["mean"][0]
        assert u["choice"] == v["readout"] == before
        assert w["changed_choice"] == after
        assert r["monitor"] == u["monitor"] and r["goal"] == u["goal"]
        assert r["ok"] == u["ok"] == v["ok"]
        matches.append(
            {
                "short": u["family"] == "short",
                "rack": u["goal"] == 3,
                "R": r["form"] == 3,
                "W": r["form"] == 4,
                "spoken": r["monitor"] == r["truth"],
                "old": before == u["goal"],
                "new": after == u["goal"],
                "same_top": before == after,
                "control": v["ok"],
                "updated": w["ok"],
                "improved": w["ok"] and not v["ok"],
                "lost": v["ok"] and not w["ok"],
                "trajectory_change": w["changed"] is not None,
            }
        )

    def counts(rows):
        rows = list(rows)
        totals = Counter(k for r in rows for k, v in r.items() if v)
        return dict(n=len(rows), **{k: totals[k] for k in matches[0]})

    return {
        "projection": report(lexical),
        "motor": {
            "all": counts(matches),
            "wins": counts(r for r in matches if r["improved"]),
            "correct_text": counts(r for r in matches if r["spoken"]),
            "R": counts(r for r in matches if r["R"]),
            "W": counts(r for r in matches if r["W"]),
            "R_text_rack": counts(
                r for r in matches if r["R"] and r["spoken"] and r["rack"]
            ),
            "short_rack": counts(r for r in matches if r["short"] and r["rack"]),
            "long_rack": counts(r for r in matches if not r["short"] and r["rack"]),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("live", type=Path)
    p.add_argument("lexical", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(get(a.live), get(a.lexical)),
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
    )
