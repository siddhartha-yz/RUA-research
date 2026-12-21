"""A real run and two fixed-LM interventions per example. All frames are from simulator replay."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines

KEYS = ("fee/018/7", "fee/010/3", "race/003/7")


def panel(root, k):
    src = KEYS[k]
    p = src.split("/", 1)[1]
    names = ["contestA/early/" + src, "contestFork/wait/" + p, "brake/cap30/" + p]
    c = Clip(root, names, lead=84, tail=72, until=240)
    original, wait, until = c.meta
    y = original["goal"]
    place = ("柜顶", "酒架", "柜顶")[k]
    assert y == (4, 3, 4)[k] and original["colors"] == [1] and not original["overruns"]
    pick, final = original["signals"]
    assert (
        pick["active"] and final["active"] and int(np.argmax(final["value"][2:])) == y
    )
    wrong = int(np.argmax(pick["value"][:2])) == 0
    assert wrong == (k == 0)
    a, b = pick["tick"], final["tick"]
    assert (
        b == until["last"] == wait["original_dest_tick"] and a + 30 == until["cut"] < b
    )
    assert a > 40
    assert [x["success"] for x in c.meta] == [
        [False, True, True],
        [True, False, True],
        [True, False, False],
    ][k]
    c.title(
        (
            "改对了主意，为什么还拿着碗",
            "先拿对了，能抢出多少时间",
            "留出反悔时间，也可能错过截止",
        )[k],
        f"0{k + 1}    /    冻结同一次 Qwen4 推理，只改手何时动",
        "左栏实测轨迹    中右模拟干预",
    )
    c.label(
        960,
        158,
        31,
        (
            "蓝盘要求拿酒瓶。Inez 共付 48，介于 31 和 85 之间，应放柜顶。",
            "Opal 共付 43，介于 33 和 136 之间，应拿酒瓶。蓝盘要求它放进酒架。",
            "蓝盘要求拿酒瓶。由五条先后关系可知 Leo 跑了第三名，应放柜顶。",
        )[k],
        MUTED,
        bold=0,
    )
    bottom = (
        (
            "先选错，后来抬起的是碗",
            "放稳后再等 50 步，有 25 步达标",
            "短暂停手后改拿酒瓶，保持 50 步",
        ),
        ("第一份信号就选对了酒瓶", "曾进入酒架，未能放稳", "等了一小会儿，仍然做成"),
        (
            "提前动手，赶在截止前做成",
            "等到落点确定再动，时间不够",
            "达到放置条件太晚，没能确认放稳",
        ),
    )
    for j, path in enumerate(names):
        row = c.meta[j]
        audit = get((root / "cinema" / path).with_suffix(".json"))
        assert audit["verified"] and audit["steps"] == row["steps"]
        if j == 0:
            assert audit["camera_differences"] == audit[
                "motor_differences"
            ] == [] and audit["sample_errors"] == [0, 0]
        assert audit["still"] == ((0, 25, 50), (50, 0, 50), (50, 0, 0))[k][j]
        x = c.cx[j]
        c.label(
            x,
            207,
            34,
            ("按第一次选择先动", "等完整决定再动", "先动，最多用 1.5 秒")[j],
            (BLUE, MUTED, TEAL)[j],
        )
        events = [(-1, "读题，等待第二张图", MUTED), (40, "看到蓝色盘子", BLUE)]
        if j != 1:
            events.append(
                (
                    a,
                    ("先选了碗" if wrong else "先选了酒瓶") + "，继续推理",
                    ORANGE if wrong else TEAL,
                )
            )
            if j == 2:
                events.append((a + 30, "暂停，保留夹爪状态", MUTED))
        else:
            events.append((a, "不执行提前选择", MUTED))
        events.append((b, f"{b / 20:.2f} 秒    酒瓶 → {place}", TEAL))
        n = row["steps"]
        events.append(
            (
                n,
                f"{n / 20:.2f} 秒    放稳" if row["success"] else "12 秒到，未放稳",
                TEAL if row["success"] else ORANGE,
            )
        )
        lines(c, j, events)
        c.label(x, 944, 30, bottom[k][j], MUTED, bold=0)
    c.label(
        960,
        1018,
        30,
        (
            "三栏都在同一时刻收到同一份最终决定。中、右两栏对后续动作重新仿真，语言模型没有重新看图。",
            "动作网络每次预测八步。右栏到时取消未发的动作，完整决定到达后才重新预测。",
            "有意选了不同结果的三条。12 秒内抬起、松开并放稳才算完成。画面按仿真原速重放。",
        )[k],
        MUTED,
        bold=0,
    )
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
