"""Replay only the original 20 Hz motor commands for three selected trials per mode.
Captions come from decisions received by the arm, with a separate post-stop check.
"""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get, out
from mix_film import lines

CASES = ("inventory/001/0", "route/028/6", "route/030/6")
MODES = ("locked", "old", "wait")
METHODS = ("抓和放都可以提前决定", "只能提前决定抓什么", "等到开始作答才动")
HEAD = (
    "算完库存就能拿，盘子变色才知道放哪里",
    "三次都做对，谁先把酒瓶放到柜顶",
    "最终决定改对了，手里却已经是碗",
)
FACTS = (
    "三家店剩 30、29、37 箱。第二家库存没排第二，应拿酒瓶。第 2 秒看到红盘，应放柜顶。",
    "红盘要求拿酒瓶。King 经 Hall、South 能到 Birch，按要求放到柜顶。",
    "红盘要求拿酒瓶。King 经 Birch、Bay 能到 Gold，按要求放到柜顶。看左边的手。",
)
FOOT = (
    "同题、同起点，三次独立推理。下方时间指手收到决定的时刻。达到放稳条件就定格，超时按 12 秒计。",
    "三栏额外静置 2.5 秒都一直达标。三次推理的具体内容也可能不同，不能把差距全归给提早放置。",
    "三组为有意挑选的例子。全部 256 次中，从左到右放稳 171、139、105 次。额外检查的 50 步不计时。",
)


def panel(root, k):
    paths = [f"permitMain/{mode}/{CASES[k]}" for mode in MODES]
    c = Clip(root, paths, lead=78, tail=72, until=240)
    c.title(
        HEAD[k],
        f"0{k + 1}    /    Qwen4    ·    同一次思考，何时把决定交给手",
        "实测轨迹重放",
    )
    c.label(960, 157, 32, FACTS[k], MUTED, bold=0)
    assert [r["steps"] for r in c.meta] == (
        [122, 240, 240],
        [163, 214, 211],
        [240, 168, 231],
    )[k]
    for j, (m, path) in enumerate(zip(c.meta, paths, strict=True)):
        check = get((root / "cinema" / path).with_suffix(".json"))
        assert check["verified"] and check["steps"] == m["steps"]
        assert (
            check["sample_errors"] == [0, 0]
            and check["camera_differences"] == check["motor_differences"] == []
        )
        assert check["still"] == ((18, 0, 0), (50, 50, 50), (0, 16, 1))[k][j]
        assert (
            not m["overruns"]
            and m["goal"] == 4
            and m["colors"] == [0]
            and m["image"] == c.meta[0]["image"]
        )
        assert abs(m["elapsed_ms"] - m["steps"] * 50) < 2
        assert m["success"] == (m["stable"][4] > 0)
        c.label(c.cx[j], 207, 35, METHODS[j], (TEAL, BLUE, MUTED)[j])
        events = {-1: ("读题，等待决定", MUTED)}
        for s in m["signals"]:
            if not s["active"]:
                continue
            v = np.asarray(s["value"])
            a = s["tick"]
            assert abs(s["received"] - 50 * a) < 5
            bottle = int(np.argmax(v[:2]))
            tag = "酒瓶" if bottle else "碗"
            if v[2:].sum() > 0:
                y = int(np.argmax(v[2:]))
                assert y == (4 if bottle else 2)
                tag += " → 柜顶"
            else:
                tag = "先拿" + tag
            if s["stage"] == "dest" and j == 0:
                tag = ("改为" if k == 2 else "确认") + tag
            events[a] = (f"{a / 20:.2f} 秒    {tag}", TEAL if bottle else ORANGE)
        if k == 2 and j == 0:
            assert m["lift"] == [True, False] and m["stable"][2] == 160
            assert [x["tick"] for x in m["signals"]] == [60, 79, 118]
            events[160] = ("8.00 秒    放下的是碗", ORANGE)
        t = m["steps"]
        if m["success"]:
            events[t] = (f"{out(m['elapsed_ms'])} 秒    放稳酒瓶", TEAL)
            detail = f"额外检查 50 步，{check['still']} 步达标"
        else:
            events[t] = ("12 秒到，未完成", ORANGE)
            detail = (
                "已提起酒瓶，未放稳"
                if m["lift"][1]
                else "没有收到取放决定"
                if not m["signals"]
                else "改令后仍未提起酒瓶"
            )
        lines(c, j, [(n, *pair) for n, pair in sorted(events.items())])
        if m["movement_ms"] is not None:
            c.label(
                c.cx[j],
                945,
                30,
                f"{out(m['movement_ms'])} 秒    开始移动",
                MUTED,
                c.lead + round(m["movement_ms"] / 50),
                c.lead + t,
                bold=0,
            )
        c.label(c.cx[j], 945, 30, detail, MUTED, c.lead + t, bold=0)
    c.label(960, 1017, 30, FOOT[k], MUTED, bold=0)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assemble(
        a.root,
        a.output,
        [lambda r: panel(r, 0), lambda r: panel(r, 1), lambda r: panel(r, 2)],
    )
