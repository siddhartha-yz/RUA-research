"""Two illustrative training controls. Stop each view at its first stable placement."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, LIGHT, MUTED, ORANGE, TEAL, Clip, assemble


def frames(root, paths, shared, span):
    c = Clip(root, paths, lead=64, tail=65)
    for field, n in (("states", span + 1), ("actions", span), ("hand", span)):
        ref = None
        for j in shared:
            with np.load((root / paths[j]).with_suffix(".npz")) as z:
                val = z[field][:n]
            if ref is None:
                ref = val
            np.testing.assert_array_equal(ref, val)
    for m in c.meta:
        m["steps"] = min(t for t in m["stable"] if t > 0)
    c.ticks = max(m["steps"] for m in c.meta)
    c.length = c.lead + c.ticks + 65
    return c


def results(c, labels, goals):
    for j, m in enumerate(c.meta):
        x = c.cx[j]
        seen = m["stable"].index(m["steps"])
        assert (
            seen in (3, 4) and m["y"] == goals[j] and m["success"] == (seen == goals[j])
        )
        a = c.lead + m["at"]
        b = c.lead + m["steps"]
        c.label(x, 205, 36, labels[j])
        c.label(
            x,
            897,
            34,
            "先拿酒瓶，去向待定" if m["at"] else "开局就给出目的地",
            MUTED,
            b=a,
        )
        c.label(x, 897, 38, "要求放到" + ("酒架" if goals[j] == 3 else "柜顶"), BLUE, a)
        c.label(x, 951, 32, "等待放置", MUTED, a, b, bold=0)
        c.label(
            x,
            951,
            34,
            ("成功" if m["success"] else "放错")
            + "    "
            + ("酒架" if seen == 3 else "柜顶")
            + "    已定格",
            TEAL if m["success"] else ORANGE,
            b,
        )


def quick(root):
    c = frames(
        root, ["cross00/t0/1202/3", "cross10/t4/1202/3", "cross11/t4/1202/3"], [1, 2], 4
    )
    c.title(
        "先动 0.20 秒，再说放哪儿，来得及吗？",
        "01     /     直接给正确目的地     ·     只测试动作头     ·     仿真时间",
    )
    c.label(
        960,
        155,
        30,
        "中间和右边前 4 步动作完全相同。第 5 步起三组都知道要去酒架。",
        MUTED,
        bold=0,
    )
    results(c, ["全程用原版", "新版起步，交给原版", "全程用新版"], [3, 3, 3])
    c.label(
        960,
        1025,
        33,
        "24 个起点送到酒架的次数，从左到右为 24、0、24。新版练过同一种抓法放两处。",
        LIGHT,
    )
    return c


def late(root):
    c = frames(
        root,
        ["cross00/t65/1202/3", "cross01/t65/1202/3", "cross01/t65/1202/4"],
        [0, 1, 2],
        65,
    )
    c.title(
        "现在让原版抓起来，只换后半程",
        "02     /     从完全相同的状态出发     ·     首次稳定放置后定格     ·     仿真时间",
    )
    c.label(
        960,
        155,
        30,
        "前 3.25 秒都由原版动作头控制。三次仿真的手、物体和动作逐步核对一致。",
        MUTED,
        bold=0,
    )
    results(c, ["仍由原版放置", "交给新版放置", "交给新版放置"], [3, 3, 4])
    c.label(
        960,
        1025,
        33,
        "每个起点都试两个去向。能两次都放对的起点，原版有 0/24，新版有 15/24。",
        LIGHT,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assemble(a.root, a.out, [quick, late])
