"""Two matched starts. Play unmodified motor commands at 20 Hz. Label simulated time."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def show(root, second=False):
    mode, j, y = ("bowl", 14010, 4) if second else ("wine", 14013, 0)
    paths = [
        f"{variant}/{mode}/t{t}/{j}/{y}"
        for variant, t in (("heldlonger", 16), ("heldcorrect", 16), ("heldcorrect", 32))
    ]
    c = Clip(root, paths, lead=76, tail=60)
    assert [v["success"] for v in c.meta] == [False, True, False]
    old, correct = ("碗", "酒瓶") if second else ("酒瓶", "碗")
    goal = "把酒瓶放上柜顶" if second else "把碗放进盘子"
    c.title(
        f"手已伸向{old}，现在改为{goal}",
        ("02" if second else "01")
        + "    /    前 0.80 秒三栏逐步相同    ·    只测动作端，直接给出新目标",
        "留出起点",
    )
    c.label(
        960,
        160,
        30,
        "中、右两栏学习了从伸错位置接着拿的示范。三栏收到新目标时都丢弃余下的旧命令。",
        MUTED,
        bold=0,
    )
    first = None
    for col, (k, m, heading) in enumerate(
        zip(
            paths,
            c.meta,
            ("只加练普通示范", "加入纠偏示范", "加入纠偏示范"),
            strict=True,
        )
    ):
        t = m["at"]
        assert m["y"] == y and m["case"] == j and m["mode"] == mode
        c.label(
            c.cx[col],
            205,
            35,
            heading + f"    /    {t / 20:.2f} 秒改",
            BLUE if col != 2 else ORANGE,
        )
        with np.load((root / k).with_suffix(".npz")) as z:
            prefix = (z["actions"][:16], z["states"][:17])
            if first is None:
                first = prefix
            for a, b in zip(prefix, first, strict=True):
                np.testing.assert_array_equal(a, b)
            picked = 1 if (col == 1) == second else 0
            lifted = np.flatnonzero(z["checks"][:, 2 + picked]) + 1
            assert (
                lifted.size > 0
                and not z["checks"][:, 2 + 1 - picked].any()
                and lifted[0] > t
            )
        lift = int(lifted[0])
        n = m["steps"]
        yes = m["success"]
        lines(
            c,
            col,
            [
                (-1, f"先向{old}伸手", MUTED),
                (t, f"{t / 20:.2f} 秒    收到新目标", BLUE),
                (
                    lift,
                    f"{lift / 20:.2f} 秒    拿起" + (correct if yes else old),
                    TEAL if yes else ORANGE,
                ),
                (
                    n,
                    f"{n / 20:.2f} 秒    达标，画面定格"
                    if yes
                    else "12 秒到时    未完成",
                    TEAL if yes else ORANGE,
                ),
            ],
        )
        wrong = {0: "碗放到了盘子里", 2: "碗放到了柜顶", 4: "酒瓶放到了柜顶"}
        deposited = [(v, q) for q, v in enumerate(m["stable"]) if v > 0]
        if not yes and deposited:
            moment, q = deposited[0]
            c.label(c.cx[col], 940, 31, wrong[q], ORANGE, c.lead + moment)
        elif yes:
            audit = get((root / "cinema" / k).with_suffix(".json"))
            assert audit["still"] == (40 if second else 50)
            c.label(
                c.cx[col],
                940,
                30,
                f"继续检查 50 步，{audit['still']} 步仍达标",
                MUTED,
                c.lead + n,
            )
    c.label(
        960,
        1018,
        34,
        (
            "同样先伸错手，0.80 秒时给出新目标，纠偏版做成 82 / 120。到 1.60 秒再给，只做成 9 / 120。"
            if second
            else "两边都拿起了原来的酒瓶。中间在手指接触前改向。这是仿真时间，未计入语言理解。"
        ),
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assemble(args.root, args.output, [show, lambda r: show(r, True)])
