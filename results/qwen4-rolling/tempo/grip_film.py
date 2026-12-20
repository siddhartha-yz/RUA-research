"""Matched control and feedback training, plus a negative transfer example at normal speed."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def story(root, part):
    shifts = (("main", 2, 32), ("late", 6, 36), ("milk", 2, 32))
    group, side, tick = shifts[part]
    names = ["base", "control", "shift"] if part != 2 else ["shift", "control", "shift"]
    sides = [side] * 3 if part != 2 else [-1, side, side]
    obj = "黄油" if part != 2 else "牛奶"
    tags = (
        ["没有加练", "加练普通抓取", "加练受干扰的抓取"]
        if part != 2
        else [
            "牛奶不动，练过黄油纠偏",
            "牛奶移动，加练普通抓取",
            "牛奶移动，练过黄油纠偏",
        ]
    )
    paths = [
        f"gripTrials/{name}/{group}/27100/{s}"
        for name, s in zip(names, sides, strict=True)
    ]
    c = Clip(root, paths, lead=73, tail=48)
    title = [
        "没有现成示范，能教会手臂追上黄油吗",
        "再晚 0.2 秒，换个方向挪",
        "学会追黄油，换成牛奶会怎样",
    ][part]
    subtitle = [
        "三栏都能看到新画面。中栏和右栏使用同一个初始模型训练相同步数。右栏学过物体被挪走后怎么重新对准。",
        "黄油在手快要合拢时往反方向移。训练只见过斜向移动 2.5 或 3.6 厘米。这里沿桌面 Y 轴移动 3 厘米。",
        "右栏和左栏是同一个模型。左栏能抓住静止的牛奶，右栏在牛奶被挪动后抓空。",
    ][part]
    footer = [
        "手臂只看双相机、手部状态和近期动作，没有收到物体位移或中断提示。演示按 20 Hz 仿真原速播放。",
        "三栏都每隔 4 步更新动作。看到变化后重新预测的第一步在 2.00 秒发出。没有给模型指定纠偏方向。",
        "直接指定要抓哪件物品。这里只比较动作网络，不含语言推理。三组选例来自同一个测试起点，全部统计见报告。",
    ][part]
    c.title(
        title,
        f"0{part + 1}    /    同一起点 27100    ·    动作端独立测试    ·    直接指定{obj}",
        "仿真时间",
    )
    c.label(960, 158, 30, subtitle, MUTED, bold=0)
    initial = None
    for j, path in enumerate(paths):
        r = c.meta[j]
        e = r["event"]
        assert e["direction"] == sides[j] and e["tick"] == tick and e["mm"] == 30
        assert not (e["contact"] or e["overlap"] or e["lift"])
        assert r["success"] == (j == 2 if part != 2 else j == 0)
        if initial is None:
            initial = r["initial"]
        assert r["initial"] == initial
        z = get((root / "cinema" / path).with_suffix(".json"))
        assert z["verified"] and not z["view_mismatch"] and not z["motor_mismatch"]
        with np.load((root / path).with_suffix(".npz")) as g:
            lift = np.flatnonzero(g["checks"][:, 7 + e["item"]])
            when = int(np.flatnonzero(g["trace"][:, 0] > tick)[0])
            assert when == tick + 4
        c.label(c.cx[j], 204, 34, tags[j], BLUE)
        stages = [(-1, "伸向" + obj, MUTED)]
        if sides[j] != -1:
            stages.append((tick, f"{tick / 20:.2f} 秒    {obj}移动 3 厘米", ORANGE))
            stages.append((when, f"{when / 20:.2f} 秒    新画面开始影响命令", BLUE))
        n = r["steps"]
        if r["success"]:
            p = int(lift[0]) + 1
            stages.extend(
                [
                    (p, f"{p / 20:.2f} 秒    提起{obj}", TEAL),
                    (n, f"{n / 20:.2f} 秒    放稳，定格", TEAL),
                ]
            )
        else:
            assert n == 200 and not lift.size
            stages.append((n, "10 秒到时    未能提起", ORANGE))
        lines(c, j, stages)
        c.label(
            c.cx[j],
            945,
            31,
            "成功放稳" if r["success"] else "抓取失败",
            MUTED,
            c.lead + n,
        )
    c.label(960, 1018, 30, footer, MUTED, bold=0)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda r, k=k: story(r, k) for k in range(3)])
