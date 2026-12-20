"""Teacher and student, with no change of simulation rate or generated action overlays."""

import argparse
from pathlib import Path

from cross_film import frames, results
from film import BLUE, LIGHT, MUTED, TEAL, Clip, assemble


def teacher(root):
    c = Clip(
        root,
        ["polibranch/33/lift/00052/0", "polibranch/34/lift/00052/0"],
        lead=73,
        tail=59,
    )
    assert all(m["fork"] == 99 and m["success"] for m in c.meta)
    assert [m["goal"] for m in c.meta] == [3, 4]
    c.title(
        "瓶子已经拿起来，再教它两种放法",
        "01     /     采集示范     ·     从同一个抓取状态继续运行 π0.5",
        "训练集",
    )
    cue = c.lead + 99
    c.label(
        960,
        158,
        32,
        "前 4.95 秒，两次的控制命令、图像和物理状态都相同。",
        MUTED,
        bold=0,
    )
    for j, m in enumerate(c.meta):
        x = c.cx[j]
        c.label(x, 211, 37, "拿酒瓶，准备放到酒架", LIGHT, b=cue)
        target = ("仍放到酒架", "改放到柜顶")[j]
        c.label(x, 211, 39, target, TEAL if not j else BLUE, a=cue)
        last = c.lead + m["steps"]
        c.label(x, 955, 33, "重放完全相同的抓取过程", MUTED, b=cue)
        c.label(x, 955, 33, "从当前画面重新预测动作", BLUE, a=cue, b=last)
        c.label(x, 955, 36, f"{m['steps'] / 20:.2f} 秒   放稳后定格", TEAL, a=last)
    c.label(
        960,
        1028,
        33,
        "把这两种后续动作拿来训练。执行时，学生只看自己的相机和手部状态，接收目标信号。",
        LIGHT,
    )
    return c


def student(root):
    c = frames(
        root,
        [
            "lifted/resume-control/pause15/1202/3",
            "lifted/resumed/pause15/1202/3",
            "lifted/resumed/pause15/1202/4",
        ],
        [1, 2],
        98,
    )
    assert [m["first_lift"] for m in c.meta] == [54, 83, 83]
    assert [m["at"] for m in c.meta] == [69, 98, 98]
    c.title(
        "先练两种结局，拿起来后还能选吗",
        "02     /     新布局     ·     只测试动作模型     ·     去向由实验给定",
    )
    c.label(
        960,
        155,
        30,
        "每一栏都等抬高 25 毫米，再过 0.75 秒才给去向。新版慢 1.45 秒抬起，右边两栏此前完全一致。",
        MUTED,
        bold=0,
    )
    results(c, ["独立示范", "共同抓法", "共同抓法"], [3, 3, 4])
    c.label(
        960,
        1027,
        34,
        "每个起点都指定两种去向。两次都放对的起点从 0/24 增至 22/24。",
        LIGHT,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assemble(a.root, a.out, [teacher, student])
