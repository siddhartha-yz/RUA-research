"""Compare three ways of using one recorded stream of decisions in simulation."""

import argparse
from pathlib import Path

import numpy as np

from film import BLUE, MUTED, ORANGE, PLACES, TEAL, Clip, assemble, get
from mix_film import lines
from permit_stats import signal
from permit_tasks import make
from report import get as read
from scene import frozen

CASES = [(13, 7), (13, 6), (22, 5)]
ARMS = ("firm", "identical", "free")
TITLES = (
    "第一次朝酒瓶伸手，方向猜对了",
    "只改盘子颜色，这次要拿碗",
    "先伸手也有代价，这次等到确认才动更好",
)
CONDITIONS = (
    "三家店库存分别为 83、67、69 箱，第三家排第二，放柜顶。第二秒见蓝盘拿酒瓶，否则拿碗。",
    "库存、指令和起点与上题相同。这次盘子是红色，应把碗放到柜顶。",
    "换一道单向铁路题。Ash 到不了 Sand，蓝盘提示拿碗，所以应把碗放到炉子上。",
)
FOOTERS = (
    "三栏同时收到抓酒瓶的决定。中栏先靠近，在夹爪要合上时等了 0.15 秒，比左栏早 1.75 秒完成。",
    "中栏在闭爪之前停下，等到新决定就改抓碗。右栏提前合上夹爪，举错了酒瓶。",
    "中栏没有及时完成。右栏举错过酒瓶，最后一步才把碗放稳。三个例子均为固定决定的模拟回放。",
)


def scene(root, i, live, arms):
    index, pair = CASES[i]
    q = make("test")[8 * index + pair]
    src = live[q["layout"], pair]
    approach = signal(src, "approach")
    grasp = signal(src, "grasp")
    goal = q["goal"]
    assert src["goal"] == goal == (4, 2, 1)[i]
    assert q["colors"] == ([1], [0], [1])[i]
    assert approach["active"] and approach["category"] == 1
    assert grasp["active"] and grasp["category"] == int(goal >= 3)
    take = grasp["tick"]
    close = src["door"][0]["tick"]
    assert src["door"][0]["resume"] == take and approach["tick"] < close < take
    assert take - close == (3, 11, 70)[i]
    obj = "酒瓶" if goal >= 3 else "碗"
    paths = [f"forkContact27/{m}/{index:03d}/{pair}" for m in ARMS]
    c = Clip(root, paths, lead=91, tail=80)
    c.title(
        TITLES[i],
        f"0{i + 1}    /    同一道题内，Qwen4 给出的判断和时间相同",
        "固定决定回放",
    )
    c.label(960, 158, 32, CONDITIONS[i], MUTED, bold=0)
    assert c.meta[0]["steps"] - c.meta[1]["steps"] == (35, 1, -33)[i]
    for j, (key, path, m) in enumerate(zip(ARMS, paths, c.meta, strict=True)):
        r = arms[key][q["layout"], pair]
        audit = get((root / "cinema" / path).with_suffix(".json"))
        assert m["method"] == key and m["timeline"] == r["plan"]
        assert m["steps"] == r["steps"] == audit["steps"]
        assert m["init"][:16] == r["init"] == src["init"]
        assert m["goal"] == goal == r["goal"] and m["colors"] == q["colors"]
        assert m["guard"] == ([close] if j == 1 else [])
        assert m["success"] == r["ok"] == ((i, j) not in ((1, 2), (2, 1)))
        assert audit["verified"] and audit["still"] == r["held"]
        assert not r["ok"] or r["held"] == 50
        assert [take, "grasp"] in r["plan"]
        with np.load((root / path).with_suffix(".npz")) as data:
            actions = data["actions"]
            wrong = np.flatnonzero(data["checks"][:, 3 - int(goal >= 3)])
            assert frozen(actions)[:16] == r["motion"]
            assert bool(len(wrong)) == r["wrong_lift"] == (j == 2 and i > 0)
            if j == 1:
                assert r["motion"] == src["actions"]
                assert (actions[close:take, :6] == 0).all()
                assert (actions[close:take, 6] == actions[close - 1, 6]).all()
                prefix = actions[:close], data["states"][: close + 1]
            if j == 2:
                np.testing.assert_array_equal(prefix[0], actions[:close])
                np.testing.assert_array_equal(prefix[1], data["states"][: close + 1])
                assert actions[close, 6] > 0
        heading = ("等确认再动", "先靠近，确认后闭爪", "先靠近，允许直接闭爪")[j]
        c.label(c.cx[j], 208, 35, heading, (BLUE, TEAL, ORANGE)[j])
        events = [(-1, "等待抓取决定", MUTED)]
        if j:
            events += [
                (approach["tick"], "先向酒瓶靠近", BLUE),
                (close, "拦下闭爪，暂停" if j == 1 else "开始闭爪", ORANGE),
            ]
        events.append((take, "收到决定　抓" + obj, TEAL))
        if len(wrong):
            events.append((int(wrong[0]) + 1, "举错了酒瓶", ORANGE))
        if r["ok"]:
            result = f"{r['steps'] / 20:.2f} 秒　放稳在{PLACES[goal]}"
        else:
            result = "12 秒内未放稳目标物品"
        events.append((r["steps"], result, TEAL if r["ok"] else ORANGE))
        lines(c, j, sorted(events, key=lambda t: t[0]))
        detail = (
            f"{take / 20:.2f} 秒　收到抓取决定",
            f"闭爪前等待 {(take - close) / 20:.2f} 秒",
            f"{close / 20:.2f} 秒　发出闭爪动作",
        )[j]
        c.label(c.cx[j], 948, 31, detail, MUTED, bold=0)
    c.label(960, 1018, 29, FOOTERS[i], MUTED, bold=0)
    return c


def indexed(records):
    table = {(x["layout"], x["pair"]): x for x in records}
    assert len(table) == len(records) == 256
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    trials = indexed(read(a.records / "pm27-extra.gz")["contact"])
    data = {k: indexed(v) for k, v in read(a.records / "pm27-contact.gz").items()}
    assert trials[37313, 7]["question"] == trials[37313, 6]["question"]
    assemble(
        a.root,
        a.output,
        [lambda root, i=i: scene(root, i, trials, data) for i in range(len(CASES))],
    )
