"""Verified test trajectories of a causal manipulation. Outcomes are deliberately selected."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines
from reveal_film import LOC
from reveal_tasks import make


def scene(root, i):
    key = ("fee/004/3", "race/007/0", "race/007/3")[i]
    methods = ["same", "shuffle", "other"]
    paths = ["revealFork/" + key + "/" + m for m in methods]
    c = Clip(root, paths, lead=112, tail=99)
    c.title(
        (
            "换掉早先算账的内容，碗会放到哪儿",
            "换掉对赛跑名次的推断，酒瓶换了落点",
            "反例    只换叙述顺序，手也可能放错",
        )[i],
        f"0{i + 1}    /    Qwen4    /    原始指令、两张图和前四秒动作相同",
        "测试题    /    固定时刻重放",
    )
    c.label(
        960,
        157,
        31,
        (
            "本题三人总额为 49、48、79。Ruth 花 49，排第二。右栏的思考来自总额为 49、56、71 的另一题。",
            "本题 Faye 排第四，右栏的思考来自她排第三的另一题。第一条消息没有说会问谁，也没有给出地点。",
            "这次 Faye 确实排第三。中栏只把相同的五条赛跑信息换了顺序，再让模型思考。右栏来自她排第四的题。",
        )[i],
        MUTED,
        bold=0,
    )
    stats = json.loads(gzip.decompress((root / "rv-effect.gz").read_bytes()))
    tasks = make("test")
    for j, (p, m) in enumerate(zip(paths, c.meta, strict=True)):
        ix = m["case"] * 8 + m["pair"]
        q = tasks[ix]
        assert q["goal"] == m["goal"] == (0, 3, 3)[i]
        assert q["colors"] == m["colors"] == ([1], [0], [1])[i]
        assert (
            q["audit"]
            == [
                [49, 48, 79],
                ["Gary", "Ted", "Emma", "Faye", "Kent", "Nina"],
                ["Gary", "Emma", "Faye", "Kent", "Ted", "Nina"],
            ][i]
        )
        assert tasks[ix ^ 2]["goal"] == m["alternate"] == (2, 4, 4)[i]
        (r,) = [
            r
            for r in stats
            if r["case"] == m["case"]
            and r["pair"] == m["pair"]
            and r["mode"] == methods[j]
        ]
        assert r["ok"] == m["success"] == (j != (2 if i < 2 else 1))
        assert r["correct_other"] == m["opposite"] == (not r["ok"])
        assert r["at"] == m["cut"] == 80 and r["steps"] == m["steps"]
        audit = get((root / "cinema" / p).with_suffix(".json"))
        assert audit["steps"] == r["steps"] and audit["verified"]
        with np.load((root / p).with_suffix(".npz")) as z:
            if not j:
                pre, actions = z["states"][:81], z["actions"][:80]
            np.testing.assert_array_equal(z["states"][:81], pre)
            np.testing.assert_array_equal(z["actions"][:80], actions)
        goal = r["goal"] if r["ok"] else r["other"]
        assert r["choice"] == goal
        color = TEAL if r["ok"] else ORANGE
        c.label(
            c.cx[j],
            207,
            34,
            ("本题的思考", "同样的事实，换叙述顺序", "换入另一题的思考")[j],
            (BLUE, TEAL, ORANGE)[j],
        )
        lines(
            c,
            j,
            [
                (-1, "先拿" + ("碗" if not i else "酒瓶") + "，落点还未公布", MUTED),
                (40, "收到新图和放置条件", BLUE),
                (80, "同时给动作网络发决定", BLUE),
                (
                    m["steps"],
                    "放到" + LOC[goal] + ("    正确" if r["ok"] else "    错误"),
                    color,
                ),
            ],
        )
        c.label(
            c.cx[j],
            946,
            31,
            (
                f"保留前 {r['retained']} 个词元",
                "思考长度与左栏一样",
                "稍后收到的问题也不变",
            )[j],
            MUTED,
            bold=0,
        )
    rule = (
        "Ruth 排第二就放盘子，否则放柜顶。只有红盘要反过来，这次是蓝色。",
        "Faye 第三就放柜顶，否则放酒架。只有蓝盘要反过来，这次是红色。",
        "Faye 第三应放柜顶。蓝盘要求反过来，所以正确落点是酒架。",
    )[i]
    c.label(
        960,
        1015,
        31,
        "选取三组实测轨迹，按 20 Hz 重放。第二秒才公布地点，第四秒统一交付最终决定，不测模型速度。",
        MUTED,
        b=c.lead + 40,
        bold=0,
    )
    c.label(960, 1015, 33, rule, BLUE, a=c.lead + 40, b=c.lead + c.ticks)
    c.label(
        960,
        1015,
        31,
        (
            "192 道题里，用本题的思考放对 113 次。换成另一题的思考，只放对 30 次。",
            "其中 64 次从完成本题改为完成另一题，反向变化只有 2 次。",
            "只换叙述顺序也有 12 次改放到相反地点。三个例子按成败挑选，完整结果见公开记录。",
        )[i],
        MUTED,
        a=c.lead + c.ticks,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assemble(a.root, a.out, [lambda r, i=i: scene(r, i) for i in range(3)])
