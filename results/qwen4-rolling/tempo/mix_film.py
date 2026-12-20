"""Synchronized trial replays and a same-decision intervention, without retiming."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, LIGHT, MUTED, ORANGE, TEAL, Clip, assemble, get, out


def lines(c, j, chunks, y=885):
    for i, (at, text, color) in enumerate(chunks):
        start = 0 if at < 0 else c.lead + at
        end = c.lead + chunks[i + 1][0] if i + 1 < len(chunks) else None
        c.label(c.cx[j], y, 36, text, color, start, end)


def check(c):
    for p, m in zip(c.paths, c.meta, strict=True):
        checks = get((c.root / "cinema" / p).with_suffix(".json"))
        assert checks["verified"] and not checks.get("camera_differences")
        assert not checks.get("motor_differences")
        if "overruns" in m:
            assert not m["overruns"] and abs(m["steps"] * 50 - m["elapsed_ms"]) < 2
            assert m["goal"] == 4 and m["image"] == c.meta[0]["image"]


def race(root, hard):
    actors = [
        "mixQ/parallel",
        "mixOra/parallel",
        "holdp/raw-skip" if hard else "holdp/direct-skip",
    ]
    names = [
        "Qwen4 ＋ 共同动作网络",
        "Ora 语言端 ＋ 共同动作网络",
        "π0.5    " + ("完整题" if hard else "已知目标"),
    ]
    paths = [k + ("/transfer/003/0" if hard else "/roster/012/1") for k in actors]
    c = Clip(root, paths, lead=104, tail=60)
    check(c)
    a, b, d = c.meta
    assert a["base"] == "qwen4" and b["base"] == "ora"
    if hard:
        assert a["stable"][0] == 100 and b["stable"][3] == 149 and d["success"]
        c.title(
            "同样要把酒瓶放到柜顶，这次两种模型都错了",
            "02     /     三栏都读完整题    ·    先后交换，还要同时传票",
            "复测",
        )
        sub = "甲持备用票、乙持酒架票、丙持柜顶票。先换乙丙，再换甲丙。接着乙传甲、甲传丙、丙传乙，最后换乙丙。看甲的票。"
        footer = "左边的语言模型最终选对了，手却已经伸向碗。中间拿对了酒瓶，语言模型选错了地方。"
    else:
        assert all(r["success"] for r in c.meta)
        c.title(
            "Ora 还在算去向，酒瓶已经拿起来了",
            "01     /     前两栏读完整题    ·    右栏提前知道要把酒瓶放到柜顶",
            "复测",
        )
        sub = "甲、乙、丙依次持酒架票、柜顶票、备用票。依次交换甲丙、甲乙、乙丙、甲乙。把酒瓶送到乙最后分到的地方。"
        footer = "这次三者都完成了。Ora 到 4.50 秒才给出去向，期间手已经举起酒瓶。每栏完成后定格。"
    c.label(960, 157, 31, sub, MUTED, bold=0)
    for j, (m, name, p) in enumerate(zip(c.meta, names, paths, strict=True)):
        c.label(c.cx[j], 205, 36, name)
        n = m["steps"]
        sec = out(m["elapsed_ms"])
        move = round(m["movement_ms"] / 50)
        if j < 2:
            e, decision = m["signals"]
            y = decision["value"][2:].index(1.0)
            right = y == 4
            obj = "酒瓶" if e["value"][1] else "碗"
            assert (
                e["stage"] == "pick"
                and decision["stage"] == "dest"
                and e["active"]
                and decision["active"]
            )
            assert y in (3, 4) and right == (not hard or j == 0)
            lines(
                c,
                j,
                [
                    (-1, "等候发令", MUTED),
                    (0, "正在读题", MUTED),
                    (
                        move,
                        f"{out(m['movement_ms'])} 秒    先去拿{obj}",
                        BLUE if obj == "酒瓶" else ORANGE,
                    ),
                    (
                        decision["tick"],
                        f"{out(decision['received'])} 秒    选酒瓶去"
                        + ("柜顶" if right else "酒架"),
                        TEAL if right else ORANGE,
                    ),
                    (
                        n,
                        f"{sec} 秒    放对并稳定" if m["success"] else "到时未完成",
                        TEAL if m["success"] else ORANGE,
                    ),
                ],
            )
        else:
            lines(
                c,
                j,
                [
                    (-1, "拿到完整题" if hard else "预先给出目标", MUTED),
                    (move, f"{out(m['movement_ms'])} 秒    动手", BLUE),
                    (n, f"{sec} 秒    放对并稳定", TEAL),
                ],
            )
        bits = np.load((root / p).with_suffix(".npz"))["checks"]
        which = int(bits[:, 3].any())
        assert bool(which) == (not hard or j != 0)
        t = int(np.flatnonzero(bits[:, 2 + which])[0]) + 1
        lifted = f"{t / 20:.2f} 秒    抬起" + ("酒瓶" if which else "碗")
        entries = [
            (-1, "目标    酒瓶放到柜顶", LIGHT),
            (t, lifted, TEAL if which else ORANGE),
        ]
        if hard and j < 2:
            entries.append(
                (
                    100 if j == 0 else 149,
                    "碗放在盘子上" if j == 0 else "酒瓶放在酒架上",
                    ORANGE,
                )
            )
        lines(c, j, entries, 953)
    c.label(960, 1025, 30, footer, MUTED, bold=0)
    return c


def branch(root):
    paths = ["mixQ/parallel/transfer/003/0", "mixflip/wait/transfer/003/0"]
    c = Clip(root, paths, lead=97, tail=55)
    check(c)
    a, b = c.meta
    with (
        np.load((root / paths[0]).with_suffix(".npz")) as f,
        np.load((root / paths[1]).with_suffix(".npz")) as g,
    ):
        np.testing.assert_array_equal(f["initial"], g["initial"])
        assert a["signals"][1]["tick"] == b["arrival"] == 44
        assert a["signals"][1]["value"][6] == 1
        assert np.all(g["conditions"][:44] == 0)
        assert np.all(g["conditions"][44:, 6] == 1)
        assert f["trace"][44, 0] == -1 and f["trace"][45, 0] == 10
        assert list(f["calls"][10, :4]) == [44, 45, 1, 0]
        assert np.flatnonzero(f["checks"][:, 0])[0] + 1 == 46
        assert b["success"] and b["steps"] == 146
    c.title(
        "把这次错误的提前动作拿掉，会怎样？",
        "03     /     同一题和起点    ·    右边按记录的时刻重新控制机械臂",
        "干预重放",
    )
    c.label(
        960,
        160,
        34,
        "两边都在 2.20 秒收到同一份决定，把酒瓶放到柜顶。重放按仿真步计时。",
        MUTED,
        bold=0,
    )
    for j, title in enumerate(["实际试验    先伸向碗", "重放    等到决定再动"]):
        c.label(c.cx[j], 211, 40, title)
    lines(
        c,
        0,
        [
            (-1, "0.25 秒开始伸向碗", MUTED),
            (5, "先前的信号选了碗", ORANGE),
            (44, "2.20 秒收到正确决定", BLUE),
            (46, "2.30 秒已检测到手指接触碗", ORANGE),
            (58, "2.90 秒抬起碗", ORANGE),
            (100, "5.00 秒把碗放在盘子上", ORANGE),
        ],
        949,
    )
    lines(
        c,
        1,
        [
            (-1, "先维持原位", MUTED),
            (44, "2.20 秒收到相同决定", BLUE),
            (93, "4.65 秒抬起酒瓶", TEAL),
            (146, "第 146 步把酒瓶放稳在柜顶", TEAL),
        ],
        949,
    )
    c.label(
        960,
        1025,
        31,
        "左边已在 2.25 秒使用新算出的动作，还是抓了碗。右边没有重新调用语言模型。",
        LIGHT,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("movie", type=Path)
    a = p.parse_args()
    assemble(
        a.root, a.movie, [lambda r: race(r, False), lambda r: race(r, True), branch]
    )
