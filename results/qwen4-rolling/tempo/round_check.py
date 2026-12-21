"""Recount the seven already-running batches at the stop request.
Checks the exact list of completed attempts, not the number of independent
tasks. The same cases legitimately occur under multiple policy conditions.
"""

import hashlib
import json
from pathlib import Path

from round_clock import read

ROOT = Path(__file__).resolve().parent
BATCHES = (
    ("am-dev", 39500, 4, "carry"),
    ("cv-B", 35600, 24, "stale cold movie off"),
    ("rv-Pi", 36300, 24, "raw direct"),
    ("rv-long", 36300, 24, "carry erase"),
    ("pm-pi", 37300, 6, "raw direct"),
    ("pm-ora", 37300, 32, "ora"),
    ("pm-main", 37300, 32, "locked old wait"),
)


def audit():
    counts = {}
    starts = {}
    questions = {}
    conditions = set()
    for source, begin, names, labels in BATCHES:
        d = read(source)
        assert set(d) == set(labels.split())
        path = ROOT / (source + ".gz")
        item = {
            "layouts": names,
            "trials": 0,
            "results": {},
            "archive_sha256_prefix": hashlib.sha256(path.read_bytes()).hexdigest()[:24],
        }
        for name, rows in d.items():
            keys = [(r["layout"], r["pair"]) for r in rows]
            assert sorted(keys) == [
                (begin + i, j) for i in range(names) for j in range(8)
            ]
            for r, k in zip(rows, keys, strict=True):
                assert r["layout"] == begin + r["case"]
                assert r["mode"] == ("movie" if name == "ora" else name)
                assert (source, name, k) not in conditions
                conditions.add((source, name, k))
                physical = (r["init"], r["reset"])
                assert physical == starts.setdefault(r["layout"], physical)
                signature = (
                    r["family"],
                    r["question"],
                    r["goal"],
                    r["tint"],
                    r["windows"],
                )
                assert signature == questions.setdefault(k, signature)
                assert r["actions"] and 0 < r["steps"] <= 240 and 0 <= r["held"] <= 50
                assert r["elapsed"] > 0 and (not r["ok"] or r["elapsed"] <= 12000)
                if source == "rv-long":
                    assert r["turns"][-1]["cap"] == 1536
            item["trials"] += len(rows)
            item["results"][name] = {
                "n": len(rows),
                "success": sum(r["ok"] for r in rows),
                "stable_extra_50": sum(r["ok"] and r["held"] == 50 for r in rows),
            }
        counts[source] = item
    assert sum(v["trials"] for v in counts.values()) == len(conditions) == 2688
    assert len(starts) == 84 and len(questions) == 672
    return {
        "batches": counts,
        "attempts": len(conditions),
        "layouts": len(starts),
        "layout_variant_keys": len(questions),
        "development_attempts": counts["am-dev"]["trials"],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=1, sort_keys=True, allow_nan=False))
