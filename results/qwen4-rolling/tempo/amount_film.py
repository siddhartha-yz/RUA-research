"""Selected, synchronized simulations of one digit crossed with two questions."""

import argparse
from pathlib import Path

import numpy as np

from amount_stats import check
from amount_tasks import make
from film import BLUE, LIGHT, MUTED, ORANGE, PLACES, TEAL, Clip, assemble
from film import get as read_movie_record
from mix_film import lines
from report import get as read
from scene import frozen


def segment(root, rows, tasks, i, k, episode, dev, both_colors=False):
    row = tasks[8 * i + k]
    layout = row["layout"]
    info = row["audit"]
    subject = info["pivot"]
    other = info["other"]
    bill, comparison = (info["costs"][x] for x in (subject, other))
    records = [rows[layout, k, s] for s in (-1, 0, 1)]
    assert len({tuple(r["photos"]) for r in records}) == 1
    assert [r["prefix_changes"] for r in records] == [1, 0, 1]
    assert all(r["begin"]["valid"] for r in records)
    prefix = "amdFork27" if dev else "amFork27"
    paths = [f"{prefix}/{row['family']}/{i:03d}/{k}/{r['mode']}" for r in records]
    c = Clip(root, paths, lead=91, tail=80)
    money = [bill - info["delta"], bill, bill + info["delta"]]
    actual = row["goal"]
    alternative = records[1]["physical"]["other"]
    high, low = (actual, alternative) if bill > comparison else (alternative, actual)
    less = " less than " in row["late"]
    assert less != (" more than " in row["late"])
    plate = ("红", "蓝")[row["colors"][0]]
    direction, condition, yes, no = (
        ("少", "低于", low, high) if less else ("多", "超过", high, low)
    )
    title = f"{subject} 比 {other} 付得{direction}吗"
    caption = "Qwen4    /    只改中间算式的个位数    /    每题三栏从同一状态开始"
    if both_colors:
        title = f"{plate}盘　" + title
        caption = (
            f"Qwen4    /    原数 {bill}    /    只改中间算式的个位数"
            if episode <= 2
            else "Qwen4    /    重看前两题    /    盘子变蓝，两个地点对调"
        )
        assert row["colors"] == [int(episode > 2)]
    c.title(
        f"第 {episode} 题　" + title,
        caption,
        ("开发集" if dev else "测试集") + "    /    固定时刻回放",
    )
    a, b, d = info["entries"][subject]
    op = "＋" if row["family"] == "fee" else "−"
    c.label(
        960,
        158,
        32,
        f"{subject} 实付 {a} × {b} {op} {d} = {bill}，{other} 实付 {comparison}。结合{plate}盘提示，{condition} {comparison} 放{PLACES[yes]}，否则放{PLACES[no]}。",
        LIGHT,
        bold=0,
    )
    for j, (p, r, m, v) in enumerate(zip(paths, records, c.meta, money, strict=True)):
        rec = r["physical"]
        assert m["goal"] == actual and m["alternate"] == alternative
        assert m["method"] == r["mode"] and m["message"] == r["state"]
        assert m["cut"] == m["at"] == 80
        assert m["steps"] == rec["steps"] and m["colors"] == row["colors"]
        assert m["success"] == rec["ok"] and m["opposite"] == rec["correct_other"]
        assert (m["layout"], m["pair"]) == (layout, k)
        destination = high if v > comparison else low
        assert rec["choice"] == destination
        assert m["stable"][destination] == m["steps"]
        assert rec["ok"] == (destination == actual)
        audit = read_movie_record(root / "cinema" / (p + ".json"))
        assert audit["verified"] and audit["steps"] == rec["steps"]
        assert audit["still"] == rec["held"]
        with np.load((root / p).with_suffix(".npz")) as z:
            assert frozen(z["actions"])[:16] == rec["actions"]
            if not j:
                states, actions = z["states"][:81], z["actions"][:80]
            np.testing.assert_array_equal(z["states"][:81], states)
            np.testing.assert_array_equal(z["actions"][:80], actions)
        badge = "原数" if j == 1 else "改写"
        color = TEAL if rec["ok"] else ORANGE
        c.label(c.cx[j], 208, 36, f"{badge}　{subject} = {v}", (BLUE, TEAL, BLUE)[j])
        lines(
            c,
            j,
            [
                (-1, "先拿" + ("酒瓶" if actual >= 3 else "碗"), MUTED),
                (40, "看到新图，收到比较问题", BLUE),
                (80, "给手的决定　" + PLACES[destination], BLUE),
                (
                    m["steps"],
                    "放稳在"
                    + PLACES[destination]
                    + ("　正确" if rec["ok"] else "　错误"),
                    color,
                ),
            ],
        )
        detail = ("大于" if v > comparison else "小于") + f" {comparison}"
        note = "原始计算" if j == 1 else "大小关系不变" if rec["ok"] else "大小关系反转"
        c.label(c.cx[j], 945, 32, f"{v} {detail}　·　{note}", color, bold=0)
    c.label(
        960,
        1018,
        29,
        "同一题内，原始指令、两张图、前 4 秒动作完全相同。第 4 秒统一送出决定。选例只看落点，不测推理速度。",
        MUTED,
        bold=0,
    )
    return c


def movie(a):
    prefix = "am27-dev" if a.dev else "am27"
    folder = Path(__file__).resolve().parent if a.records is None else a.records
    groups = check(
        read(folder / f"{prefix}-words.gz"), read(folder / f"{prefix}-phys.gz")
    )
    rows = {
        (r["layout"], r["pair"], r["sign"]): r
        for g in groups
        for r in g
        if r["mode"] != "repeat" and r["begin"]["valid"]
    }
    tasks = make("dev" if a.dev else "test")
    k = a.pair
    assert 0 <= k < 4
    x, y = tasks[a.case * 8 + k], tasks[a.case * 8 + k + 4]
    assert x["early"] == y["early"] and x["goal"] != y["goal"]
    for sign in (-1, 0, 1):
        assert (
            rows[x["layout"], k, sign]["work_id"]
            == rows[y["layout"], k + 4, sign]["work_id"]
        )
    pairs = [k, k + 4]
    if a.both_colors:
        assert k % 2 == 0
        pairs += [k ^ 1, (k + 4) ^ 1]
        for pair in pairs[:2]:
            left, right = (tasks[a.case * 8 + j] for j in (pair, pair ^ 1))
            assert left["late"] == right["late"] and left["early"] == right["early"]
            assert left["colors"] == [0] and right["colors"] == [1]
            assert left["goal"] != right["goal"]
        for sign in (-1, 0, 1):
            assert len({rows[x["layout"], j, sign]["work_id"] for j in pairs}) == 1
    assemble(
        a.root,
        a.output,
        [
            lambda root, j=j, n=n: segment(
                root, rows, tasks, a.case, j, n, a.dev, a.both_colors
            )
            for n, j in enumerate(pairs, 1)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--both-colors", action="store_true")
    p.add_argument("--case", type=int, required=True)
    p.add_argument("--pair", type=int, required=True)
    movie(p.parse_args())
