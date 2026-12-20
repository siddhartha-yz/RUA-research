"""Two time-matched replays of an additional streaming configuration.
No generative footage. The last 2.5 seconds of successful runs show a hold check.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def panel(root, k):
    suffix = ("014/1", "002/3")[k]
    actors = ["pulseA/stream", "pulseX/stream", "pulsePi/" + ("raw" if k else "direct")]
    paths = [p + "/till/" + suffix for p in actors]
    c = Clip(root, paths, lead=110, tail=90, until=240)
    assert len({x["image"] for x in c.meta}) == 1
    assert [x["success"] for x in c.meta] == [False, True, True]
    loc = ("酒架", "柜顶")[k]
    c.title(
        ("选对了酒架，来得及放好吗", "这一次，放好以后再等两秒半")[k],
        (
            "01    /    让两版 Qwen4 看同一道题",
            "02    /    另一张账单，两次蓝光",
        )[k],
        "计时重放",
    )
    c.label(
        960,
        158,
        31,
        (
            "Clara 实付 130，三人中最高，按题意选柜顶。白盘先红再蓝，必须反选到酒架。",
            "Tina 实付 31，低于另两人，该去柜顶。白盘两次都闪蓝光，保持原选择。",
        )[k],
        MUTED,
        bold=0,
    )
    names = [
        "Qwen4    常规解码",
        "Qwen4    多词元预测",
        ("π0.5    直接给正确目标", "π0.5    给完整题目")[k],
    ]
    for j, (p, x) in enumerate(zip(paths, c.meta, strict=True)):
        audit = get((root / "cinema" / p).with_suffix(".json"))
        assert not audit["camera_differences"] and not audit["motor_differences"]
        assert x["goal"] == 3 + k and x["colors"] == ([1, 1] if k else [0, 1])
        n = x["steps"]
        assert not x["overruns"] and abs(x["elapsed_ms"] - n * 50) < 1.0
        col = (BLUE, TEAL, MUTED)[j]
        c.label(c.cx[j], 207, 34, names[j], col)
        events = []
        if j < 2:
            pick, d = x["signals"]
            assert (
                pick["active"]
                and d["active"]
                and np.argmax(d["value"][2:]) == x["goal"]
            )
            events = [
                (-1, "首帧进入语言模型", MUTED),
                (pick["tick"], "已选酒瓶，仍在推理", BLUE),
                (40, "五张图已齐，继续推理", MUTED),
                (d["tick"], f"{d['tick'] / 20:.2f} 秒    收到去{loc}的决定", col),
            ]
        else:
            events = [
                (-1, ("提前知道要放酒架", "看到原题和当前画面")[k], MUTED),
                (round(x["movement_ms"] / 50.0), "机械臂开始移动", BLUE),
            ]
        if x["success"]:
            assert len(audit["extra"]) == 50 and x["stable"][x["goal"]] == n
            events.append((n, f"{n / 20:.2f} 秒    达标，继续观察", TEAL))
            if audit["still"] < 50:
                assert (
                    k == 1
                    and j == 1
                    and audit["still"] == 16
                    and audit["max_drift_mm"] < 2.0
                )
                assert all(y[1] for y in audit["extra"])
                trial = next(
                    x
                    for x in json.loads(
                        gzip.decompress((root / "pulse-hold.gz").read_bytes())
                    )["pulseX/stream"]
                    if (x["case"], x["pair"]) == (2, 3)
                )
                assert [t[2] for t in trial["marks"]] == [0] * 16 + [1] * 34
                events.append((n + 17, "夹爪再次碰到瓶子", ORANGE))
            else:
                events.append((n + 50, "再等 2.5 秒仍稳定", TEAL))
            x["steps"] += 50
        else:
            events.append((n, "12 秒到，未放稳", ORANGE))
        lines(c, j, events)
        bottom = (
            ("完整指令，五次取图", "完整指令，五次取图", "只作动作耗时参照"),
            ("最后才决定去柜顶", "瓶子位移不到 2 毫米", "拿到整题，未提供五图历史"),
        )[k][j]
        c.label(c.cx[j], 944, 31, bottom, MUTED, bold=0)
    c.label(
        960,
        1017,
        30,
        (
            "特意选了加速后能赶上的一题。192 次实测中，常规版做成 87 次，多词元版做成 116 次。各自重新推理。",
            "116 次成功中，94 次持续稳定，21 次夹爪又碰到柜顶的酒瓶，1 次瓶子移动超过 2 厘米。额外观察不计入耗时。",
        )[k],
        MUTED,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda r: panel(r, 0), lambda r: panel(r, 1)])
