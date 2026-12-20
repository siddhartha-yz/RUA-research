"""Instrumented 20 Hz replay of five live sessions and one language-vector intervention."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def trial(mode, k):
    return f"pulseA/{mode}/till/000/{k}"


def status(c, j, r, color):
    assert not r["overruns"] and abs(r["elapsed_ms"] - r["steps"] * 50) < 1
    assert len(r["language"]["samples"]) == 5
    pick, dest = r["signals"]
    assert pick["active"] and dest["active"] and int(np.argmax(pick["value"][:2])) == 1
    y = int(np.argmax(dest["value"][2:]))
    assert y in (3, 4)
    location = "酒架" if y == 3 else "柜顶"
    twice = r["colors"] == [1, 1]
    assert twice or r["colors"] == [1, 0]
    events = [
        (-1, "白盘尚未闪光", MUTED),
        (pick["tick"], "先选酒瓶，正在推理", BLUE),
        (10, "0.50 秒    看到蓝色", BLUE),
        (
            30,
            "1.50 秒    " + ("又看到蓝色" if twice else "这次看到红色"),
            BLUE if twice else ORANGE,
        ),
        (40, "五张图已到齐", MUTED),
        (
            dest["tick"],
            f"{dest['tick'] / 20:.2f} 秒    手收到去{location}的决定",
            color,
        ),
    ]
    n = r["steps"]
    if r["success"]:
        assert r["stable"][y] == n
        events.append((n, f"{n / 20:.2f} 秒    放稳，定格", TEAL))
    elif r["stable"][3] > 0:
        events.append((r["stable"][3], "放到酒架，地点错误", ORANGE))
    else:
        events.append((n, "12 秒到时    没放稳", ORANGE))
    lines(c, j, events)
    record = get((c.root / "cinema" / c.paths[j]).with_suffix(".json"))
    assert record["verified"] and not any(record["sample_errors"])
    assert not record.get("camera_differences") and not record.get("motor_differences")


def scene(root, k):
    paths = [
        [trial("stream", t) for t in (8, 7, 3)],
        [trial(t, 8) for t in ("stream", "brief", "movie")],
    ][k]
    c = Clip(root, paths, lead=100, tail=70)
    a, b, d = c.meta
    assert all(r["layout"] == 30800 and r["image"] == a["image"] for r in c.meta)
    assert [r["goal"] for r in c.meta] == ([4, 3, 3] if k == 0 else [4, 4, 4])
    assert (
        a["colors"] == [1, 1]
        and a["success"]
        and b["success"] == d["success"] == (not k)
    )
    if not k:
        assert b["colors"] == [1, 0] and d["colors"] == a["colors"]
    else:
        assert b["colors"] == d["colors"] == a["colors"]
    title = ("拿同一瓶酒，改一个条件会去哪儿", "给同一道题，换个时间开始推理")[k]
    c.title(
        title,
        ("01    /    同一起点，三次独立推理", "02    /    各跑一次，盘子两次都闪蓝光")[
            k
        ],
        "实时记录",
    )
    c.label(
        960,
        157,
        31,
        (
            "三人买票。Karl 实付最多就放柜顶，否则放酒架。白盘在前两秒内闪过红蓝两色时，反选一次。",
            "三次都在同样的时刻拍五张图，也都能先伸手。中间一栏在前四张图后只生成很少几个词元。",
        )[k],
        MUTED,
        bold=0,
    )
    names = (
        ["原题    蓝、蓝", "只换第二次闪光    蓝、红", "只换两人账单    蓝、蓝"],
        ["边看边算", "图间少算，最后再想", "图到齐后重新读五张"],
    )[k]
    bottom = (
        [
            "Karl 付 112，最高    →    柜顶",
            "Karl 仍最高，反选    →    酒架",
            "Karl 改付 60，第二    →    酒架",
        ],
        ["正确地点是柜顶", "正确地点是柜顶", "正确地点是柜顶"],
    )[k]
    for j, r in enumerate(c.meta):
        col = TEAL if r["success"] else ORANGE
        c.label(c.cx[j], 207, 34, names[j], BLUE if not k else col)
        status(c, j, r, col)
        c.label(c.cx[j], 947, 31, bottom[j], MUTED, bold=0)
    c.label(
        960,
        1017,
        30,
        (
            "手先向酒瓶移动，最后的地点来自同一个 Qwen4。这里挑出三个都完成的例子，整组结果见下一段。",
            "新题共 192 次。左、中、右分别做成 87、44、38 次。各自看到的手位随动作而变，无法单凭个例判断原因。",
        )[k],
        MUTED,
        bold=0,
    )
    return c


def intervention(root):
    paths = [f"pulseFlip/{m}/000/8" for m in ("identical", "second_light", "drop")]
    c = Clip(root, paths, lead=99, tail=75)
    a, b, d = c.meta
    assert (
        a["cut"] == b["cut"] == d["cut"] == 94
        and a["success"]
        and not (b["success"] or d["success"])
    )
    assert (
        a["stable"][4] == b["stable"][3] == 162
        and b["other"] == 7
        and b["changed"] == 95
    )
    assert max(d["stable"]) < 0
    assert all(r["colors"] == [1, 1] and r["goal"] == 4 for r in c.meta)
    with np.load((root / trial("stream", 8)).with_suffix(".npz")) as live:
        for j, p in enumerate(paths):
            with np.load((root / p).with_suffix(".npz")) as buf:
                n = [a["steps"], 95, 94][j]
                for field, steps in (("actions", n), ("states", n + 1)):
                    np.testing.assert_array_equal(
                        buf[field][:steps], live[field][:steps]
                    )
    c.title(
        "盘子不变，只换送到手的那份隐状态",
        "03    /    同一次推理，在第 4.70 秒干预",
        "仿真重放",
    )
    c.label(
        960,
        157,
        31,
        "三栏都闪蓝、蓝，应该去柜顶。中间一栏借用刚才蓝、红那次的最终隐状态，仍由自己的相机和动作网络控制手臂。",
        MUTED,
        bold=0,
    )
    for j, r in enumerate(c.meta):
        col = (TEAL, ORANGE, BLUE)[j]
        c.label(
            c.cx[j],
            207,
            34,
            ("原样送达", "换成另一道题的隐状态", "扣下最后的决定")[j],
            col,
        )
        lines(
            c,
            j,
            [
                (-1, "同一条起始轨迹", MUTED),
                (6, "已选择酒瓶", BLUE),
                (40, "两次都看到蓝色", BLUE),
                (
                    94,
                    (
                        "4.70 秒    原决定指向柜顶",
                        "4.70 秒    新决定指向酒架",
                        "4.70 秒    只保留拿酒瓶",
                    )[j],
                    col,
                ),
                (
                    r["steps"],
                    ("放到柜顶，达标", "放到酒架，错误", "12 秒到时    没有放稳")[j],
                    col,
                ),
            ],
        )
        c.label(
            c.cx[j],
            947,
            30,
            ("使用原来的语言输出", "只替换两段 2048 维数值", "手仍在接收视觉反馈")[j],
            MUTED,
            bold=0,
        )
    c.label(
        960,
        1017,
        30,
        "语言决定可以改变最终落点。这项干预检验信息有没有传到手，不能证明模型做对了每一步心算。",
        MUTED,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(
        a.root, a.dest, [lambda r: scene(r, 0), lambda r: scene(r, 1), intervention]
    )
