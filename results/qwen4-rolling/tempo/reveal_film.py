"""Three inspected simulations, equalized delivery. Every movie frame is from the replay."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble
from mix_film import lines

LOC = ("盘子", "炉灶", "柜顶", "酒架", "柜顶")


def screen(root, i):
    spec = ("fee/000/7", "race/003/0", "fee/000/5")[i]
    paths = ["forkRv/" + spec + "/" + k for k in ("same", "shuffle", "other")]
    c = Clip(root, paths, lead=114, tail=92)
    c.title(
        (
            "第一条指令只说拿碗，模型还不知道落点",
            "换成酒瓶，先推断六个人到场的次序",
            "反例    账没变，只换了叙述顺序也会出错",
        )[i],
        (
            "01     /     只替换收到新指令前的思考内容",
            "02     /     三栏的原指令、两张图都相同",
            "03     /     换一张账单，再做同样的检查",
        )[i],
        "开发题    /    固定时刻重放",
    )
    c.label(
        960,
        157,
        31,
        (
            "本题总额是 21、71、34。Rose 花 34，排第二。右栏的思考取自总额为 35、57、34 的另一题。",
            "本题 Nick 排第三。右栏的思考取自另一组先后关系，Nick 排第四。两题都没提前说要问谁。",
            "本题总额是 35、57、34。Rose 花 34，排第三。中栏只换了三笔账的讲述次序。",
        )[i],
        MUTED,
        bold=0,
    )
    v = json.loads(gzip.decompress((root / "rv-fork.gz").read_bytes()))
    view = []
    for j, (p, m) in enumerate(zip(paths, c.meta, strict=True)):
        (row,) = [
            x
            for x in v
            if (x["case"], x["pair"], x["mode"]) == (m["case"], m["pair"], m["method"])
        ]
        assert row["at"] == m["cut"] == 80 and row["steps"] == m["steps"]
        with np.load((root / p).with_suffix(".npz")) as a:
            view.append(a["states"][:81])
        np.testing.assert_array_equal(view[0], view[-1])
        assert row["ok"] == m["success"] == (j != (1 if i == 2 else 2))
        assert row["correct_other"] == m["opposite"] == (not row["ok"])
        assert m["goal"] == (0, 3, 1)[i] and m["colors"] == ([1], [0], [1])[i]
        goal = row["goal"] if row["ok"] else row["other"]
        color = TEAL if row["ok"] else ORANGE
        labels = ("本题的思考", "同一事实，换顺序后生成", "换成不同事实下的思考")
        c.label(c.cx[j], 207, 34, labels[j], (BLUE, TEAL, ORANGE)[j])
        info = [
            (-1, "先拿" + ("酒瓶" if i == 1 else "碗") + "，没说放到哪里", MUTED),
            (40, "收到新图和地点规则", BLUE),
            (80, "同时把最终决定交给手", BLUE),
            (
                row["steps"],
                "放在" + LOC[goal] + ("    正确" if row["ok"] else "    错误"),
                color,
            ),
        ]
        lines(c, j, info)
        c.label(
            c.cx[j],
            946,
            31,
            (
                f"保留前 {row['retained']} 个词元",
                "只改变中间文字的来源",
                "后来的问题仍与左栏相同",
            )[j],
            MUTED,
            bold=0,
        )
    late = (
        "Rose 排第二本该去炉灶。新图是蓝盘，要反过来放到盘子上。",
        "Nick 第四才去柜顶，否则去酒架。盘子是红色，不用反选。",
        "Rose 排第三，遇到蓝盘要反选，所以这次应去炉灶。",
    )[i]
    c.label(
        960,
        1015,
        31,
        "三栏前 4 秒动作逐步相同。第二秒才给出两个地点。第 4 秒统一送达决定，不测实际推理时间。",
        MUTED,
        b=c.lead + 40,
        bold=0,
    )
    c.label(960, 1015, 33, late, BLUE, a=c.lead + 40, b=c.lead + c.ticks)
    c.label(
        960,
        1015,
        31,
        (
            "保留原题和后来的新图，只换中间思考，右栏放到了另一题的正确位置。",
            "32 条开发题里，换成另一题的思考后，有 11 次从做对本题变成做对另一题。",
            "32 条中，仅换说法也有 3 次改放到另一个地点。保留和删除思考的实时试验各做成 17 次。",
        )[i],
        MUTED,
        a=c.lead + c.ticks,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda r, i=i: screen(r, i) for i in range(3)])
