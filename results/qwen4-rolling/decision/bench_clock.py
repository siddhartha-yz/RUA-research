"""Read the fixed RoboCurve runs snapshot and verify Astra durations in log headers.

The hourly rates on the leaderboard and model-specific 'minutes' entries are
not interchangeable. Use wall_clock_s for Ora/GR00T and minutes * 60 for
Astra only after matching the attempt duration in each public run header.
"""

import json
import subprocess
import re
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from external_check import RC, load

MODELS = ("omni-yam-rl169", "gr00t-n1.7", "gpt-6.2-astra")


def runs(file):
    return [
        r
        for r in json.loads(file.read_text())["runs"]
        if r["benchmark"] == "robodojo-rc-tier-1" and r["model"] in MODELS
    ]


def header(r):
    url = r["log"]
    assert re.fullmatch(
        r"https://runs\.robocurve\.org/(?:full-logs-2026-12-19/)?gpt-6\.2-astra-2026-11-17/logs/[\w-]+\.html",
        url,
    )
    for cap in (32768, 65536, 131072):
        proc = subprocess.run(
            [
                "curl",
                "-fsS",
                "--max-time",
                "25",
                "--retry",
                "2",
                "--proto",
                "=https",
                "--range",
                f"0-{cap - 1}",
                "--max-filesize",
                str(cap),
                url,
            ],
            stdout=subprocess.PIPE,
            check=True,
        )
        text = proc.stdout.decode("utf-8", errors="ignore")
        m = re.search(r"<dt>duration</dt><dd>([\d.]+) s</dd>", text)
        if m:
            display = float(m.group(1))
            assert abs(r["minutes"] * 60 - display) <= 0.051
            return display
    raise ValueError("No duration in the public run header")


def validate(folder, fetch):
    folder.mkdir(parents=True, exist_ok=True)
    rows = runs(load(folder / "rcdata.json", RC, fetch))
    astra = [r for r in rows if r["model"] == MODELS[2]]
    assert len(astra) == 120

    def inspect(r):
        file = folder / (r["log"].split("/")[-1].split(".")[0] + ".seconds")
        if not file.exists() and fetch:
            seconds = header(r)
            file.write_text(str(seconds) + "\n")
        assert abs(float(file.read_text()) - r["minutes"] * 60) <= 0.051

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(inspect, astra), 1):
            if i % 20 == 0:
                print(i, "headers checked", flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    validate(a.folder, a.fetch)
