"""Replay recorded executed commands at the fork to calibrate simulator drift."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from world import compare, make_env


def report(records):
    row = {"branches": len(records)}
    for k in [
        "initial_mm",
        "first_mm",
        "last_mm",
        "peak_mm",
        "max_joint_diff",
        "step_mean_ms",
    ]:
        v = [x[k] for x in records]
        row[k] = np.round(np.quantile(v, [0.5, 0.95, 1]), 5).tolist()
    if records and "rgb_mae" in records[0]:
        row["rgb_mae"] = {
            k: np.round(
                np.quantile([x["rgb_mae"][k] for x in records], [0.5, 0.95, 1]), 4
            ).tolist()
            for k in records[0]["rgb_mae"]
        }
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--freq", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = json.loads(a.plan.read_text())
    start = time.monotonic()
    logs = {}
    for freq in a.freq:
        env = None
        task = None
        records = []
        try:
            for i, item in enumerate(rows):
                if task != item["task"]:
                    if env is not None:
                        env.close()
                        env = None
                    task = item["task"]
                    env = make_env(task, freq, render=a.render)
                trials = compare(
                    a.data, env, item["folder"], item["key"], freq, a.render
                )
                for trial in trials:
                    trial.update(i=i, split=item["split"], suite=item["suite"])
                    records.append(trial)
                print(
                    "checked",
                    freq,
                    i + 1,
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        finally:
            if env is not None:
                env.close()
        summary = report(records)
        logs[str(freq)] = {"summary": summary, "branches": records}
        print(freq, summary, flush=True)
    with a.out.open("x") as f:
        json.dump(logs, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
