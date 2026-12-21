"""Leave all trials in the main result. For a sensitivity check remove a
whole layout across all four methods when any policy encounters a large server stall.
"""

import argparse
import json
from pathlib import Path

from bag_stats import contrast
from release_stats import describe
from report import get


def report(data):
    groups = data["runs"]
    assert set(groups) == {"margin", "always", "select", "wait"}
    exclude = {}
    for k, g in groups.items():
        assert len(g) == 96
        for r in g:
            cost = max(r["ms"] - r["ticks"] * 50, r["excess"], r["prefill_ms"])
            if cost > 1000:
                exclude.setdefault((r["layout"], r["pair"]), []).append([k, cost])
    keep = {
        k: sorted(
            [r for r in g if r["layout"] not in {i for i, _ in exclude}],
            key=lambda r: (r["layout"], r["pair"]),
        )
        for k, g in groups.items()
    }
    return {
        "exclude": [[i, j, who] for (i, j), who in sorted(exclude.items())],
        "description": {
            k: {
                n: v
                for n, v in describe(g).items()
                if n
                in ("n", "complete", "charged_s", "early", "early_errors", "choices")
            }
            for k, g in keep.items()
        },
        "comparisons": {
            k: contrast(keep["select"], g, True)
            for k, g in keep.items()
            if k != "select"
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("live", type=Path)
    print(
        json.dumps(
            report(get(p.parse_args().live)), sort_keys=True, indent=2, allow_nan=False
        )
    )
