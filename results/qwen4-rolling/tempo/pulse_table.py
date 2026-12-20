"""Check the table by semantic column name. Never rely on JSON key order."""

import argparse
from pathlib import Path

from report import get

LABELS = ("持续", "图间少算", "图齐重读", "Ora 语言端", "π0.5 完整题", "π0.5 给答案")
HEADS = ("first_light", "second_light", "numbers")


def check(folder):
    lines = (folder / "pulse.md").read_text().splitlines()
    index = next(
        i
        for i, x in enumerate(lines)
        if x.startswith("|方法|只改第一次|只改第二次|只改账单|")
    )
    data = get(folder / "pulse-early.json")
    order = ("stream", "brief", "movie", "ora", "raw", "direct")
    for j, (key, name) in enumerate(zip(order, LABELS, strict=True)):
        row = data[key]
        values = [
            name,
            *[str(row["edges"][k]["complete"]) for k in HEADS],
            str(row["core"]["all_cases_pass"]),
            str(row["still"]["complete"]),
        ]
        assert lines[index + 2 + j] == "|" + "|".join(values) + "|", (key, values)
    print("verified", len(order), "rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    check(p.parse_args().folder)
