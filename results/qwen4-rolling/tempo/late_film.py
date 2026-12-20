"""Two illustrations chosen after the run. Exact 32-command prefixes and physics."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def scene(root, bottle=False):
    j = 18200
    mode, y = ("bowl", 3) if bottle else ("wine", 2)
    members = ("recover_all", "join_new_1", "join_partial_1")
    paths = [f"late1/{m}/{mode}/t32/{j}/{y}" for m in members]
    c = Clip(root, paths, lead=68, tail=54)
    old, item = ("碗", "酒瓶") if bottle else ("酒瓶", "碗")
    target = "送去酒架" if bottle else "放到柜顶"
    c.title(
        f"已经伸向{old}，第 1.60 秒改拿{item}",
        ("02" if bottle else "01")
        + "    /    动作端实测    ·    三栏前 32 步的动作和物理状态逐项相同",
        "留出起点",
    )
    c.label(
        960,
        158,
        30,
        f"左、中两栏同时得知要把{item}{target}。右栏先知道拿{item}，到第 3.20 秒才知道放哪里。",
        MUTED,
        bold=0,
    )
    prefix = None
    for i, (k, m) in enumerate(zip(paths, c.meta, strict=True)):
        x = c.cx[i]
        c.label(
            x,
            204,
            35,
            ("原来的纠偏示范", "重新生成的纠偏示范", "新示范    /    分两次告知")[i],
            ORANGE if i == 0 else TEAL if i == 1 else BLUE,
        )
        assert (
            m["at"] == 32
            and m["case"] == j
            and m["y"] == y
            and m["site_delay"] == (32 if i == 2 else 0)
        )
        assert bool(m["success"]) == (i > 0)
        with np.load((root / k).with_suffix(".npz")) as z:
            p = (z["actions"][:32], z["states"][:33])
            if prefix is None:
                prefix = p
            for a, b in zip(p, prefix, strict=True):
                np.testing.assert_array_equal(a, b)
            lifted = int(bottle == (i > 0))
            lift = int(np.flatnonzero(z["checks"][:, 2 + lifted])[0] + 1)
            assert not z["checks"][:, 3 - lifted].any() and lift > 32
        n = m["steps"]
        events = [(-1, f"先向{old}伸手", MUTED), (32, f"1.60 秒    改拿{item}", BLUE)]
        if i == 2:
            events.append((64, f"3.20 秒    得知要{target}", BLUE))
        tone = TEAL if i else ORANGE
        events.append((lift, f"{lift / 20:.2f} 秒    拿起{item if i else old}", tone))
        if i:
            assert (
                m["stable"][y] == n
                and get((root / "cinema" / k).with_suffix(".json"))["still"] == 50
            )
            events.append((n, f"{n / 20:.2f} 秒    达标并定格", tone))
            c.label(x, 940, 30, "另查 50 步，一直达标", MUTED, c.lead + n)
        else:
            wrong = 1 if bottle else 4
            at = m["stable"][wrong]
            assert lift < at < n and n == 240
            detail = "碗到了炉子上" if bottle else "酒瓶到了柜顶"
            events.extend(
                [
                    (at, f"{at / 20:.2f} 秒    {detail}", tone),
                    (n, "12 秒到时    未完成", tone),
                ]
            )
        lines(c, i, events)
    c.label(
        960,
        1017,
        32,
        "右栏的去向比中栏晚到 1.60 秒。这次成功了，两个版本的训练也有差别，不能据此算等待的代价。"
        if bottle
        else "三栏都清空了还没发出的旧命令。中、右两栏学过从伸错的位置再靠近新物品。这里直接给目标，未计语言推理。",
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assemble(a.root, a.output, [scene, lambda r: scene(r, True)])
