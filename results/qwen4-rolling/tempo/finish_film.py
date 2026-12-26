"""Three selected live trials. Replay simulator commands, never interpolate motion."""

import argparse
from pathlib import Path

import numpy as np

from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines
from permit_tasks import make
from report import get as read
from scene import frozen

CASES = ((7, 6), (7, 7), (21, 7))
SOURCES = ("permitMain/locked", "permitPi/raw", "permitPi/direct")
MODES = ("locked", "raw", "direct")
HEADINGS = (
    "红盘要拿酒瓶，三次都放对了",
    "只把盘子换成蓝色，目标变成碗",
    "换题后，Qwen4 也拿错了",
)
SUBTITLES = (
    "三家店还剩 57、78、49 箱。第一家排第二，放柜顶。第二秒见红盘拿酒瓶，否则拿碗。",
    "库存、指令和起点不变。第二秒看到蓝盘，这次要把碗放到柜顶。",
    "三家店还剩 49、80、71 箱。第三家排第二，放柜顶。新条件是红盘拿碗，蓝盘拿酒瓶。",
)
FOOT = (
    "左、中两栏读原题。右栏从开始就知道物品和地点，只用来参照动作耗时。",
    "中栏的 π0.5 每次看当前图像。红盘和蓝盘两题，它都把酒瓶放到了柜顶。",
    "特意选取两边都会出错的例子。全部 256 题中，从左到右分别按时放稳 171、53、244 次。",
)


def part(root, i, records):
    case, k = CASES[i]
    q = make("test")[case * 8 + k]
    assert q["family"] == "inventory" and q["goal"] == (4, 2, 4)[i]
    assert q["colors"] == ([0], [1], [1])[i]
    paths = [f"{src}/inventory/{case:03d}/{k}" for src in SOURCES]
    c = Clip(root, paths, lead=93, tail=82)
    c.title(
        HEADINGS[i],
        f"0{i + 1}    /    同题同起点    /    目标是把正确的物品放稳并松手",
        "测试集    /    实测轨迹",
    )
    c.label(960, 157, 32, SUBTITLES[i], MUTED, bold=0)
    for j, (p, m, key) in enumerate(zip(paths, c.meta, MODES, strict=True)):
        r = records[key][case * 8 + k]
        assert r["goal"] == m["goal"] == q["goal"]
        assert r["pair"] == m["pair"] == k and r["case"] == case
        assert r["init"] == m["init"][:16] and m["colors"] == q["colors"]
        assert m["image"] == c.meta[0]["image"] and r["image"] == m["image"][:16]
        assert r["ok"] == m["success"] == ((i, j) not in {(1, 1), (2, 0)})
        assert r["steps"] == m["steps"] and r["elapsed"] == m["elapsed_ms"]
        assert not r["late"] and abs(r["elapsed"] - r["steps"] * 50) < 2
        audit = get((root / "cinema" / p).with_suffix(".json"))
        assert audit["verified"] and audit["steps"] == r["steps"]
        assert audit["still"] == r["held"]
        assert not audit.get("camera_differences") and not audit.get(
            "motor_differences"
        )
        if key == "locked":
            assert audit["sample_errors"] == [0, 0]
        with np.load((root / p).with_suffix(".npz")) as z:
            assert r["actions"] == frozen(z["actions"])[:16]
        c.label(
            c.cx[j],
            207,
            34,
            ("Qwen4   提前决定抓和放", "π0.5   读原题", "π0.5   预先给正确目标")[j],
            (TEAL, BLUE, MUTED)[j],
        )
        item = "碗" if r["goal"] == 2 else "酒瓶"
        picked = ("碗" if r["goal"] == 4 else "酒瓶") if not r["ok"] else item
        early = "已知要拿" + item if j == 2 else "还没看到盘子变色"
        events = [
            (-1, early, MUTED),
            (40, ("红盘" if i == 0 else "蓝盘") + "　应拿" + item, BLUE),
        ]
        if j == 0:
            grasp = next(e for e in r["events"] if e["kind"] == "grasp" and e["active"])
            assert grasp["category"] == int(picked == "酒瓶") and grasp["tick"] > 40
            events.append(
                (grasp["tick"], "决定抓" + picked, TEAL if r["ok"] else ORANGE)
            )
        if r["ok"]:
            assert r["held"] == 50
            last = f"{r['elapsed'] * 0.001:.2f} 秒　放稳" + item
        else:
            wrong = 4 if r["goal"] == 2 else 2
            assert r["wrong_lift"] and wrong in r["wrong"]
            assert 0 < m["stable"][wrong] <= r["steps"]
            events.append((m["stable"][wrong], "放错了　" + picked + "在柜顶", ORANGE))
            last = "超时　拿成了" + picked
        events.append((r["steps"], last, TEAL if r["ok"] else ORANGE))
        lines(c, j, events)
        motion = r["movement"] * 0.001
        c.label(
            c.cx[j],
            946,
            31,
            f"{motion:.2f} 秒　开始移动",
            MUTED,
            c.lead + round(motion * 20),
            bold=0,
        )
    c.label(960, 1018, 30, FOOT[i], MUTED, bold=0)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    data = {**read(a.records / "pm-main.gz"), **read(a.records / "pm27-pi.gz")}
    for key, total in zip(MODES, (171, 53, 244), strict=True):
        rows = data[key]
        assert len(rows) == 256 and sum(r["ok"] for r in rows) == total
        assert rows[62]["question"] == rows[63]["question"]
    assemble(
        a.root,
        a.output,
        [lambda root, i=i: part(root, i, data) for i in range(len(CASES))],
    )
