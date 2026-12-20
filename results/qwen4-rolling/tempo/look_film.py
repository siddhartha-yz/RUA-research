"""A real streamed-camera example. Render only after exact replay checks."""

import argparse
from pathlib import Path

import numpy as np
from beacon import orders
from film import BLUE, LIGHT, MUTED, TEAL, Clip, assemble


def scene(root):
    paths = [f"glow/stream/trade/002/{j}" for j in range(2)]
    q = orders("dev", "trade", 5)[4:6]
    assert q[0]["question"] == q[1]["question"] and [r["goal"] for r in q] == [0, 1]
    c = Clip(root, paths, lead=110, tail=96)
    a, b = [np.load((root / f).with_suffix(".npz")) for f in paths]
    for key, n in (("images", 31), ("states", 32), ("actions", 31)):
        np.testing.assert_array_equal(a[key][:n], b[key][:n])
    assert a["images"][31] != b["images"][31]
    assert all(m["overruns"] == 0 and m["when"] == 31 and m["success"] for m in c.meta)
    c.title(
        "同一句话，拿碗时才亮灯，最后放在哪儿？",
        "Qwen4     /     机械臂在动，新的画面插入同一段推理",
    )
    c.label(
        960,
        159,
        34,
        "起初 M 分到炉子、L 分到盘子、H 分到柜顶。按顺序交换手上的票。",
        MUTED,
        bold=0,
    )
    switch = c.lead + 31
    end = c.lead + c.ticks
    c.label(
        960, 211, 38, "H 和 M 换    →    L 和 H 换    →    M 和 H 换", LIGHT, b=switch
    )
    c.label(
        960,
        211,
        36,
        "1.55 秒后盘子变色。左、右两次的指令和此前的物理轨迹完全相同。",
        LIGHT,
        switch,
        end,
    )
    c.label(960, 211, 36, "两边都用新图继续推理。各自放稳后定格。", LIGHT, end)
    for j, meta in enumerate(c.meta):
        lang = meta["language"]
        assert meta["goal"] == j == lang["formatted"] and lang["active"]
        part = lang["turns"][-1]
        assert part["cached"] == part["history"] - 1 > 0
        first, native = meta["signals"]
        assert (
            first["active"] and first["stage"] == "pick" and native["stage"] == "dest"
        )
        assert first["value"][0] == 1 and native["value"][2 + j] == 1
        x = c.cx[j]
        moving = c.lead + round(meta["movement_ms"] / 50)
        decision = c.lead + native["tick"]
        hit = c.lead + meta["steps"]
        tone = BLUE if j else "FF9B9D"
        color, who, site = ("蓝", "L", "炉子") if j else ("红", "M", "盘子")
        c.label(
            x,
            953,
            37,
            "盘子亮" + color + "色，就用 " + who + " 最后的票",
            tone,
            b=switch,
        )
        c.label(x, 953, 36, color + "灯    读取新图，接着推理", tone, switch, decision)
        c.label(
            x,
            953,
            36,
            f"第 {native['tick'] / 20:.2f} 秒    决定放到" + site,
            tone,
            decision,
            hit,
        )
        c.label(
            x,
            953,
            36,
            f"{meta['elapsed_ms'] / 1000:.2f} 秒    放稳在" + site,
            TEAL,
            hit,
        )
        c.label(x, 1020, 31, "起点定格，未开始计时", MUTED, b=c.lead, bold=0)
        c.label(x, 1020, 31, "已收到任务", MUTED, c.lead, moving, bold=0)
        c.label(
            x,
            1020,
            31,
            f"{meta['movement_ms'] / 1000:.2f} 秒开始动手，尚未给出地点",
            MUTED,
            moving,
            switch,
            bold=0,
        )
        c.label(
            x,
            1020,
            31,
            "新图送入正在进行的推理",
            MUTED,
            switch,
            decision,
            bold=0,
        )
        c.label(x, 1020, 31, "抓放由同一套动作网络控制", MUTED, decision, hit, bold=0)
        c.label(
            x, 1020, 31, f"{who} 最后的票是" + site + "，操作正确", LIGHT, hit, bold=0
        )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assemble(a.root, a.out, [scene])
