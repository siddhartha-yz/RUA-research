"""Two deliberately chosen fixes. Each pair shares one LM run and all send times."""

import argparse
from pathlib import Path

import numpy as np
from amend_film import GOALS, NAMES
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def part(root, index):
    case = (0, 30)[index]
    name = f"role-t28/short/{case:03d}/1"
    paths = [f"nounX/{kind}/{name}" for kind in ("identical", "mean")]
    c = Clip(root, paths, lead=76, tail=66)
    live = get(root / "noun1" / (name + ".json"))
    a, b = c.meta
    ev = {z["stage"]: z for z in live["signals"] if z["active"]}
    assert a["cut"] == b["cut"] == ev["dest"]["tick"]
    assert (
        a["goal"] == b["goal"] == live["goal"] == 3
        and live["language"]["place_monitor"] == 3
    )
    assert not a["success"] and b["success"] and b["stable"][3] == b["steps"]
    assert a["steps"] == 240 and b["changed"] == b["cut"] + 1
    assert not a["view_changes"] and not b["view_changes"]
    old = int(np.argmax(ev["start"]["value"][:2]))
    assert old == live["old"]
    assert ev["pick"]["tick"] == 35 and np.argmax(ev["pick"]["value"][:2]) == 0
    wrong = int(np.argmax(ev["dest"]["value"][2:]))
    assert wrong == (4, 0)[index] and np.argmax(b["mean_value"][2:]) == 3
    with (
        np.load((root / paths[0]).with_suffix(".npz")) as x,
        np.load((root / paths[1]).with_suffix(".npz")) as y,
    ):
        split = b["changed"]
        np.testing.assert_array_equal(x["actions"][:split], y["actions"][:split])
        np.testing.assert_array_equal(
            x["states"][: split + 1], y["states"][: split + 1]
        )
        assert not np.array_equal(x["actions"][split], y["actions"][split])
        first = int(np.flatnonzero((np.abs(x["actions"][:, :6]) > 1e-5).any(1))[0])
        assert first == 8
        lifted = [
            int(np.flatnonzero(z["checks"][:, 2 + int(g >= 3)])[0]) + 1
            for z, g in ((x, wrong), (y, 3))
        ]
    c.title(
        ("Qwen4 说对了酒架，手却去了柜顶", "同一份语言输出，为什么连拿的东西都变了")[
            index
        ],
        f"0{index + 1}    /    固定同一次推理与送达时刻，只换读取地点的方法",
        "仿真重放",
    )
    cue = (
        "第 1.40 秒改令。Ida 付了 39 美元，在三人里最低。按新要求，应把酒瓶放上酒架。",
        "原先要把碗放上盘子。改令后看 Rachel 的付款排名。她付了 20 美元，最低，应改把酒瓶放上酒架。",
    )[index]
    c.label(960, 157, 31, cue, MUTED, bold=0)
    for j, m in enumerate(c.meta):
        y = (wrong, 3)[j]
        t = m["cut"]
        col = TEAL if j else ORANGE
        c.label(
            c.cx[j],
            213,
            36,
            ("地点只看作答前的最后一个状态", "地点看作答前最近 16 个状态的均值")[j],
            col,
        )
        at = m["stable"][y]
        assert t < lifted[j] < at <= m["steps"]
        events = [
            (-1, "两边都收到同一道题", MUTED),
            (0, "正在读原题", MUTED),
            (first, f"0.40 秒    先伸向{NAMES[old]}", BLUE),
            (28, "1.40 秒    改令，撤销未发的动作", ORANGE),
            (35, "1.75 秒    暂时倾向拿碗", BLUE),
            (t, f"{t / 20:.2f} 秒    选择把{GOALS[y]}", col),
            (lifted[j], f"{lifted[j] / 20:.2f} 秒    抬起{NAMES[int(y >= 3)]}", col),
            (
                at,
                f"{at / 20:.2f} 秒    {GOALS[y]}" + ("，达标" if j else "，放错"),
                col,
            ),
        ]
        if not j:
            events.append((240, "12.00 秒    未完成", col))
        lines(c, j, events, y=952)
    c.label(
        960,
        1026,
        30,
        (
            "两边都能看到同一段隐状态。右边同时利用前面的信息，无需多生成一个词。文字答案仅用于核对。",
            "五种动作各有一个物品加地点的总分。酒架只与酒瓶搭配，地点分数变化也会影响拿什么。",
        )[index],
        MUTED,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda r: part(r, 0), lambda r: part(r, 1)])
