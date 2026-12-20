"""Matched timing intervention with identical final language vector in each comparison."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines

CASES = ("brief-t36/reuse/006/1", "brief-t20/decide/000/1")


def story(root, which):
    suffix = CASES[which]
    live = get(root / ("change_short/" + suffix + ".json"))
    paths = [
        f"briefGrace/change_short/identical/{suffix}",
        f"briefClocks/change_short/exchange/{suffix}",
    ]
    c = Clip(root, paths, lead=70, tail=67)
    a, b = c.meta
    assert a["cut"] == b["original_cut"] > b["cut"] and a["steps"] > 240 > b["steps"]
    assert a["success"] and b["success"] and a["goal"] == b["goal"] == live["goal"]
    y = live["goal"]
    events = {e["stage"]: e for e in live["signals"] if e["active"]}
    assert set(events) == {"start", "dest"} and events["dest"]["tick"] == a["cut"]
    assert np.argmax(events["dest"]["value"][2:]) == y
    assert np.argmax(events["start"]["value"][:2]) == live["old"]
    old = ("酒瓶", "碗")[which]
    now = ("碗", "酒瓶")[which]
    task = ("碗放到盘子上", "酒瓶放到酒架")[which]
    c.title(
        ("同一个决定，早送到 4.50 秒", "两边都选对了，为什么只有一边得分")[which],
        f"0{which + 1}    /    Qwen4    ·    保持决定内容，只改手臂接收时刻",
        "按记录重放",
    )
    caption = (
        "原来拿酒瓶。改令后要拿碗，Yuki 换到红牌，所以碗要放在盘子上。",
        "原来拿碗。改令后按 Milo 最后的牌决定，非绿牌就把酒瓶放上酒架。",
    )[which]
    c.label(960, 157, 31, caption, MUTED, bold=0)
    with (
        np.load((root / paths[0]).with_suffix(".npz")) as x,
        np.load((root / paths[1]).with_suffix(".npz")) as w,
    ):
        np.testing.assert_array_equal(
            x["states"][: b["cut"] + 1], w["states"][: b["cut"] + 1]
        )
        np.testing.assert_array_equal(
            x["actions"][: b["cut"]], w["actions"][: b["cut"]]
        )
        first = int(np.flatnonzero((np.abs(x["actions"][:, :6]) > 1e-5).any(1))[0])
        assert first < live["when"] < b["cut"]
        for j, (m, z) in enumerate(zip(c.meta, (x, w), strict=True)):
            t = m["cut"]
            label = "按原送达时间" if j == 0 else "借用加速版的送达时间"
            c.label(
                c.cx[j],
                213,
                36,
                f"{label}    {t / 20:.2f} 秒",
                ORANGE if not j else TEAL,
            )
            lift = int(np.flatnonzero(z["checks"][:, 2 + int(y >= 3)])[0]) + 1
            assert t < lift < m["steps"]
            stages = [
                (-1, "等待原始指令", MUTED),
                (0, "读第一条指令", MUTED),
                (first, f"{first / 20:.2f} 秒    伸手拿{old}", BLUE),
                (
                    live["when"],
                    f"{live['when'] / 20:.2f} 秒    改令，暂停旧动作",
                    ORANGE,
                ),
                (t, f"{t / 20:.2f} 秒    收到决定，把{task}", TEAL),
                (lift, f"{lift / 20:.2f} 秒    抬起{now}", BLUE),
                (
                    m["steps"],
                    f"{m['steps'] / 20:.2f} 秒    "
                    + ("放稳，已超时" if not j else "放稳，按时完成后定格"),
                    ORANGE if not j else TEAL,
                ),
            ]
            if not j:
                stages.append((240, "12.00 秒    到达截止线，继续观察", ORANGE))
            lines(c, j, sorted(stages), y=952)
    c.label(
        960,
        1026,
        31,
        "两边原本有 12 秒。右侧只提前送入相同的语言向量，后续动作由同一个网络根据相机重新计算。",
        MUTED,
        b=c.lead + 240,
        bold=0,
    )
    c.label(
        960,
        1026,
        32,
        "计分已经结束。左侧不再读入任何新指令，继续执行，观察它最终能不能完成。",
        ORANGE,
        c.lead + 240,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda root: story(root, 0), lambda root: story(root, 1)])
