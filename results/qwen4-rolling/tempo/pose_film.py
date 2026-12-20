"""Two word-order variants. Frozen views start only after the corresponding attempt ends."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, LIGHT, MUTED, ORANGE, TEAL, Clip, assemble, out


def build(root, second):
    names = [
        "holdp/raw-skip" if second else "holdq/parallel",
        "varyq/parallel",
        "holdp/direct-skip",
    ]
    paths = [f"{k}/roster/013/{int(second)}" for k in names]
    c = Clip(root, paths, lead=83, tail=49)
    a, b, z = c.meta
    assert all(m["image"] == a["image"] and m["overruns"] == 0 for m in c.meta)
    assert all(m["goal"] == 1 + int(second) for m in c.meta)
    assert b["success"] and z["success"] and not a["success"]
    assert all(abs(m["steps"] * 50 - m["elapsed_ms"]) < 2 for m in c.meta)
    if second:
        assert a["stable"][0] == 110
        c.title(
            "只调换前两次交换，碗就该送到柜顶",
            "02    /    还是这张桌子     ·     前两栏读完整题     ·     右栏直接给目标",
            "复测",
        )
        names = ["π0.5    完整题", "Qwen4    新动作网络", "π0.5    已知答案"]
        text = "甲、乙、丙依次分到盘子、柜顶、炉子。依次交换甲丙、甲乙、乙丙、甲丙。把碗送到丙最后分到的地方。"
        footer = "同一组复测中的第二题。左边把碗放到了盘子上，这一题要求的是柜顶。"
    else:
        assert a["lift"] == [False, True] and [r["value"] for r in a["signals"]] == [
            r["value"] for r in b["signals"]
        ]
        assert (
            [r["tick"] for r in a["signals"]]
            == [r["tick"] for r in b["signals"]]
            == [4, 39]
        )
        c.title(
            "都选了炉子，怎么有一只手抓起了酒瓶？",
            "01    /    同一个起点     ·     前两栏语言信号和送达时刻相同     ·     右栏直接给目标",
            "复测",
        )
        names = ["Qwen4    旧动作网络", "Qwen4    新动作网络", "π0.5    已知答案"]
        text = "甲、乙、丙依次分到盘子、柜顶、炉子。依次交换甲乙、甲丙、乙丙、甲丙。把碗送到丙最后分到的地方。"
        footer = "中间这只手训练时见过不同的起手姿势。旧版和新版的训练集大小也不同。"
    c.label(960, 157, 30, text, MUTED, bold=0)
    for j, (m, name, path) in enumerate(zip(c.meta, names, paths, strict=True)):
        x = c.cx[j]
        c.label(x, 207, 36, name)
        if second and j == 0:
            depart = c.lead + round(m["movement_ms"] * 0.02)
            c.label(x, 891, 36, "完整题，未给答案", MUTED, b=depart)
            c.label(
                x,
                891,
                36,
                f"{out(m['movement_ms'])} 秒    动手",
                BLUE,
                depart,
                c.lead + m["steps"],
            )
            c.label(x, 891, 36, "未完成", ORANGE, c.lead + m["steps"])
        else:
            c.signal(j, 891, direct=j == 2)
        with np.load((root / path).with_suffix(".npz")) as f:
            checks = f["checks"]
            lifts = [
                (i, int(np.flatnonzero(checks[:, 2 + i])[0]) + 1)
                for i in range(2)
                if checks[:, 2 + i].any()
            ]
        assert len(lifts) == 1
        code, tick = lifts[0]
        end = c.lead + m["steps"]
        final = c.lead + 110 if second and not j else end
        c.label(x, 950, 32, "等待抓取", MUTED, b=c.lead + tick, bold=0)
        c.label(
            x,
            950,
            34,
            "抬起" + ("酒瓶" if code else "碗"),
            ORANGE if code else BLUE,
            c.lead + tick,
            final,
        )
        if j:
            c.label(x, 950, 34, "已定格", TEAL, end)
        elif second:
            c.label(x, 950, 34, "错放在盘子上", ORANGE, final)
        else:
            c.label(x, 950, 34, "没有拿起碗", ORANGE, end)
    c.label(960, 1026, 31, footer, LIGHT)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("movie", type=Path)
    a = p.parse_args()
    assemble(a.root, a.movie, [lambda r: build(r, False), lambda r: build(r, True)])
