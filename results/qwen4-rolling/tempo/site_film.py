"""Three timed LIBERO-PRO trials, two successes and a counterexample.
Replay the commands already executed. No new decisions are requested.
"""

import argparse
from pathlib import Path

from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def panel(root, i):
    path = ("swap/2/020", "swap/4/019", "swap/1/011")[i]
    stats = get(root / "site-live.json")
    options = [
        ("siteQ/original", "qwen-original", "Qwen4   用原来的柜子位置"),
        ("siteQ/tracked", "qwen-tracked", "Qwen4   看图找柜子"),
        ("sitePi/pi", "pi-pi", "原生 π0.5   LIBERO"),
    ]
    if i:
        options = [
            ("siteQ/tracked", "qwen-tracked", "Qwen4   看图找位置"),
            ("siteOra/tracked", "ora-tracked", "Ora 语言端   同一动作网络"),
            options[-1],
        ]
    names = [k[0] + "/" + path for k in options]
    c = Clip(root, names, lead=80, tail=74)
    assert [d["success"] for d in c.meta] == [[0, 1, 0], [1, 1, 0], [0, 0, 1]][i]
    assert len({m["start"] for m in c.meta}) == 1
    assert len({m["question"] for m in c.meta}) == 1
    assert len({m["image"] for m in c.meta}) == 1
    c.title(
        (
            "柜子换了位置，酒瓶还能送到吗",
            "同样的搬运网络，把碗放上柜顶",
            "反例    目标选对了，碗还是没到炉子上",
        )[i],
        f"0{i + 1}    /    LIBERO-PRO    /    换布局    ·    初态 {int(path[-3:])}",
        "实时仿真",
    )
    c.label(
        960,
        155,
        32,
        (
            "左、中两栏都选了酒瓶和柜顶。左栏沿用训练布局的位置，中栏根据相机图像更新柜顶坐标。",
            "前两栏使用不同的语言模型，各自计算目标。把物品送到目标位置的网络相同。",
            "两种语言模型在这道题的 20 个起点都选对了，但没有一次把碗在炉子上放稳。",
        )[i],
        MUTED,
        bold=0,
    )
    place = ("酒瓶到柜顶", "碗到柜顶", "碗到炉子")[i]
    for j, (x, m, p, opt) in enumerate(zip(c.cx, c.meta, names, options, strict=True)):
        _, method, title = opt
        score = stats[method]["tasks"][path[:-4]]
        assert score["n"] == 20
        assert m["goal"] == (4, 2, 1)[i] and not m["overruns"]
        assert abs(m["steps"] * 50 - m["elapsed_ms"]) < 2
        q = get((root / "cinema" / p).with_suffix(".json"))
        assert (
            q["verified"]
            and not q.get("camera_differences")
            and not q.get("motor_differences")
        )
        assert q["success"] == m["success"] and q["still"] == 50 * m["success"]
        c.label(x, 205, 34, title, (TEAL, BLUE, ORANGE)[j])
        begin = int(m["movement_ms"] // 50)
        events = [(-1, "等待首个动作", MUTED), (begin, "手臂开始移动", BLUE)]
        if "signals" in m:
            (decision,) = [s for s in m["signals"] if s["stage"] == "dest"]
            v = decision["value"]
            assert v[:2].index(max(v[:2])) == int(i == 0)
            assert v[2:6].index(max(v[2:6])) == (2, 2, 1)[i]
            assert decision["tick"] > begin
            events.append((decision["tick"], "收到目标    " + place, TEAL))
        if m["first_predicate_ms"] is not None:
            events.append(
                (round(m["first_predicate_ms"] / 50), "首次到位，检查能否放稳", BLUE)
            )
        events.append(
            (
                m["steps"],
                f"{m['steps'] / 20:.2f} 秒    放稳"
                if m["success"]
                else "12 秒到，未放稳",
                TEAL if m["success"] else ORANGE,
            )
        )
        lines(c, j, events)
        c.label(x, 948, 31, f"本题做成 {score['complete']} / 20", MUTED, bold=0)
    c.label(
        960,
        1014,
        30,
        (
            "实测从模型收到请求到物品松开放稳。每栏按 20 Hz 重放，结束后定格。下方分母是这道题的全部起点。",
            "先做完的画面定格，其他两栏继续。这两个成功案例不能说明两种语言模型的推理能力相同。",
            "按成败挑选三个例子。五道题合计 100 次，看图更新位置的 Qwen4 和 Ora 各做成 44 次，π0.5 做成 17 次。",
        )[i],
        MUTED,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assemble(a.root, a.output, [lambda root, i=i: panel(root, i) for i in range(3)])
