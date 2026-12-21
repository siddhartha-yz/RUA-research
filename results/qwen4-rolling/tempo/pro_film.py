"""Show the same held-out bottle-to-plate task at three recorded starting states."""

import argparse
from pathlib import Path

from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def panel(root, k):
    code = ("025", "012", "000")[k]
    choices = [
        ("proQ/factored", "Qwen4   物品与地点编号"),
        ("proQ/aligned", "Qwen4   目标方向坐标"),
        ("proQ/translated", "Qwen4   固定方向坐标"),
    ]
    if k:
        choices = [
            choices[2],
            ("proPi/pi", "原生 π0.5  LIBERO"),
            ("proOra/aligned", "Ora 语言端   目标方向坐标"),
        ]
    names = [base + "/task/8/" + code for base, _ in choices]
    c = Clip(root, names, lead=76, tail=78)
    assert [d["success"] for d in c.meta] == [[0, 1, 1], [1, 1, 1], [0, 1, 0]][k]
    assert len({d["start"] for d in c.meta}) == 1
    c.title(
        (
            "酒瓶放盘子，这种搭配没示范过",
            "都放稳了，实际用时差多少",
            "同一句话，换个起点就会失手",
        )[k],
        f"0{k + 1}    /    LIBERO-PRO    /    酒瓶放盘子    ·    起点 {int(code)}",
        "闭环实测",
    )
    c.label(
        960,
        155,
        32,
        (
            "三个动作网络从同一批示范学习搬运，都没见过把酒瓶放盘子。Qwen4 在三次运行中都选对了。",
            "同样的初态、指令和截止时间。三个系统独立推理，机械臂可以在模型作答前运动。",
            "左边的瓶子一度到了盘子上，随后又移动了。右边瓶子看似很近，但未满足环境判据。",
        )[k],
        MUTED,
        bold=0,
    )
    for j, ((base, caption), x, m, p) in enumerate(
        zip(choices, c.cx, c.meta, names, strict=True)
    ):
        assert m["goal"] == 5 and m["question"] == "put the wine bottle on the plate"
        assert m["overruns"] == 0 and abs(m["steps"] * 50 - m["elapsed_ms"]) < 3
        q = get((root / "cinema" / p).with_suffix(".json"))
        assert (
            not q["camera_differences"]
            and not q["motor_differences"]
            and q["success"] == m["success"]
        )
        assert q["still"] == (50 if m["success"] else 0)
        c.label(x, 206, 35, caption, (TEAL, BLUE, ORANGE)[j])
        start = int(m["movement_ms"] // 50)
        events = [(-1, "等待首个动作", MUTED), (start, "手臂开始移动", BLUE)]
        if "signals" in m:
            (site,) = [s for s in m["signals"] if s["stage"] == "dest"]
            v = site["value"]
            assert v[1] > v[0] and max(v[2:6]) == v[2]
            d = site["tick"]
            if d > start:
                events.append((d, "收到决定    酒瓶到盘子", TEAL))
        if m["first_predicate_ms"] is not None:
            n = round(m["first_predicate_ms"] / 50)
            events.append((n, "首次到位，检查能否放稳", BLUE))
            if not m["success"]:
                assert m["stable"][6] > 0
                events.append((m["stable"][6], "又移到了炉子上", ORANGE))
        n = m["steps"]
        events.append(
            (
                n,
                f"{n / 20:.2f} 秒    放稳" if m["success"] else "12 秒到，未放稳",
                TEAL if m["success"] else ORANGE,
            )
        )
        lines(c, j, events)
        c.label(
            x,
            947,
            30,
            (
                ("本组完成 0 / 50", "本组完成 22 / 50", "本组完成 33 / 50")
                if not k
                else ("本组完成 33 / 50", "本组完成 30 / 50", "本组完成 16 / 50")
            )[j],
            MUTED,
            bold=0,
        )
    c.label(
        960,
        1017,
        30,
        (
            "仅指本项目动作示范。三次分别推理，在 1.15 至 1.30 秒收到完整目标，没有交换模型的想法。",
            "每栏完成即定格。额外再等 2.5 秒，三个瓶子均保持在目标位置。Ora 在这里接本项目的动作网络。",
            "三段按成败挑选。给出全部 50 个重置的成绩，不据此推断其他任务。每一步按 20 Hz 原速重放。",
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
