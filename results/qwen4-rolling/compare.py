"""Check input lengths, hidden-state identity and paired error / timing changes."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize import compare, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("."))
    p.add_argument("--output", type=Path)
    p.add_argument("--run", default="fast", choices=["fast", "uncached"])
    a = p.parse_args()

    def read(stem):
        return json.loads((a.dir / (stem + ".json")).read_text())

    original, optimized = read("live"), read(a.run)
    assert original["settings"]["plan_hash"] == optimized["settings"]["plan_hash"]
    result = {"paths": {}, "per_pair": {}, "pooled": {}}
    prior = None
    for name in ["eager", "graph", "replay_matched", "compact"] + (
        ["zero"] if a.run == "uncached" else []
    ):
        info = read(name)
        lengths = [x["n"] for x in info["warmup"] + info["measured"]]
        if prior is not None:
            assert prior == lengths
        prior = lengths
        times = [x["total"] for x in info["measured"]]
        assert stats(times) == info["summary"]["total"]
        result["paths"][name] = {
            "position_lengths_match": True,
            "measured": len(times),
            "within_100": sum(x <= 100 for x in times),
            "ms": stats(times),
        }
    for name in ["repeat_dev", "experimental_dev", "compact_dev"] + (
        ["zero_dev"] if a.run == "uncached" else []
    ):
        dev = read(name)
        assert dev["requests"] == 174
        assert dev["vs_eager"]["exact_rows"] == 1566
        assert dev["vs_eager"]["maxabs"] == 0
    for group, b, tail in [
        ("original", original, ""),
        ("compact", optimized, ""),
        ("late", optimized, "+late"),
    ]:
        modes = ["standard/retain", "standard/flush", "repair/retain"]
        rows = [b["outcomes"][m + tail]["scenes"] for m in modes]
        assert all([z["index"] for z in x] == list(range(24)) for x in rows)
        # Average the three actual Qwen4 configurations per scene before bootstrapping.
        metrics = (
            "mean_final_mm",
            "switch_final_mm",
            "keep_final_mm",
            "mean_path_error_mm",
            "switch_closer",
            "both_closer",
            "controls_mse",
        )
        pool = [
            {
                **{k: rows[0][i][k] for k in ("suite", "index", "split")},
                **{k: float(np.mean([x[i][k] for x in rows])) for k in metrics},
            }
            for i in range(24)
        ]
        timing = (
            original["qwen_switch_only"]
            if b is original
            else b["updates"]["late" if tail else "normal"]["switch"]
        )
        result["pooled"][group] = {
            "windows": timing["windows"],
            "feature_ms": timing["first_feature_ready_ms"],
            "first_applied_ms": timing["first_applied_ms_updated_only"],
            "first_slot_counts": timing["first_applied_slot"],
            "new_image_age_ms": timing["all_fresh_actions_image_age_ms"],
            "distinct_contexts_per_second": timing["mean_frames_used_per_second"],
            **{k: round(float(np.mean([r[k] for r in pool])), 6) for k in metrics},
        }
        if group == "original":
            ref = pool
            continue
        result["per_pair"][group + " minus original"] = compare(pool, ref)
        if group == "compact":
            normal = pool
        else:
            result["per_pair"][group + " minus compact"] = compare(pool, normal)
    print(json.dumps(result["pooled"], ensure_ascii=False))
    if a.output:
        a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
