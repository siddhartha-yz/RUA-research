"""No simulation access. Bootstrap official starts within each of five fixed questions."""

import argparse
import json
from pathlib import Path

from pro_stats import compare, describe, key
from report import get


def stats(rows):
    families = [f"swap/{n}" for n in (1, 2, 4, 8, 9)]
    ref = sorted((k, i) for k in families for i in range(10, 30))
    methods = {}
    for r in rows:
        mode = r["who"] + "-" + r["mode"]
        assert r["group"] == "swap"
        if r["who"] != "pi":
            card = r["device"]
            assert card["method"] == "site" and card["variant"] == r["mode"]
            assert (
                card["digest"] == "91e709d42994ee8b"
                and card["camera"] == "bae1f65942d55680"
                and card["encoder"] == "6b92ffdf6ddfadcc"
            )
        methods.setdefault(mode, []).append(r)
    d = {}
    assert set(methods) == {"qwen-tracked", "qwen-original", "ora-tracked", "pi-pi"}
    for k, v in sorted(methods.items()):
        assert sorted(map(key, v)) == ref
        d[k] = describe(v)
        d[k]["tasks"] = {
            f: describe([r for r in v if r["family"] == f]) for f in families
        }
        if k != "qwen-tracked":
            d["qwen-tracked vs " + k] = compare(methods["qwen-tracked"], v)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    print(
        json.dumps(
            stats([r for f in a.files for r in get(f)]),
            indent=1,
            sort_keys=True,
            allow_nan=False,
        )
    )
