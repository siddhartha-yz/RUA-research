"""Replay both signs of the first milk transfer trial; compare training, never time-warp."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines
from report import get as read


def part(root, j):
    side = (6, 2)[j]
    tags = ("AC", "AR", "BR")
    paths = [f"transferGrid/{tag}/5-main/27200/{side}" for tag in tags]
    c = Clip(root, paths, lead=96, tail=68)
    records = read(root / "transfer.gz")
    r = {
        x["tag"]: x
        for x in records
        if x["layout"] == 27200 and x["group"] == "5-main" and x["side"] == side
    }
    assert len({row["initial"] for row in c.meta}) == 1
    c.title(
        ("没练过追牛奶，手能跟上吗", "同一个起点，往反方向挪")[j],
        f"0{j + 1}    /    牛奶    ·    沿桌面 Y 轴{'负向' if j == 0 else '正向'}移动 3 厘米    ·    起点 27200",
        "仿真时间",
    )
    note = (
        "三组都练过抓静止牛奶。中间一组只在其他商品上练了纠偏，右边一组的纠偏练习包含牛奶。",
        "同样的三组模型，训练时只见过沿对角线移动 2.5 或 3.6 厘米。这里只改变测试时的移动方向。",
    )[j]
    c.label(960, 157, 31, note, MUTED, bold=0)
    for k, tag in enumerate(tags):
        x = r[tag]
        live = c.meta[k]
        e = live["event"]
        assert (e["item"], e["direction"], e["tick"], e["mm"]) == (5, side, 32, 30)
        assert not (e["contact"] or e["overlap"] or e["lift"])
        assert live["success"] == x["ok"] == (k == 2 or (k == 1 and not j))
        assert (
            x["ticks"] == live["steps"] and x["first_new"] == 36 and x["reaction"] > 0
        )
        rec = get((root / "cinema" / paths[k]).with_suffix(".json"))
        assert rec["verified"] and not (rec["view_mismatch"] or rec["motor_mismatch"])
        with np.load((root / paths[k]).with_suffix(".npz")) as f:
            t = int(np.flatnonzero(f["trace"][:, 0] > 32)[0])
            h = np.flatnonzero(f["checks"][:, 12])
            close = int(np.flatnonzero(f["actions"][:, 6] > 0)[0])
        assert close == x["close"] and t == 36
        good = x["ok"]
        col = TEAL if good else ORANGE
        c.label(
            c.cx[k],
            203,
            34,
            ("加练普通抓取", "在其他物品上练过纠偏", "练过牛奶纠偏")[k],
            BLUE,
        )
        events = [
            (-1, "伸向牛奶", MUTED),
            (32, "1.60 秒    牛奶移动", ORANGE),
            (36, "1.80 秒    新图开始影响动作", BLUE),
            (close, f"{close / 20:.2f} 秒    首次发出合爪命令", BLUE),
        ]
        n = x["ticks"]
        if good:
            events.extend(
                [
                    (int(h[0]) + 1, "已经提起牛奶", TEAL),
                    (n, f"{n / 20:.2f} 秒    放稳，定格", TEAL),
                ]
            )
        else:
            assert n == 200 and not h.size
            events.append((200, "10 秒到时    没拿起来", ORANGE))
        lines(c, k, events)
        c.label(
            c.cx[k],
            944,
            31,
            f"这组牛奶测试    {(1, 16, 67)[k]} / 80 次成功",
            col,
            bold=0,
        )
    c.label(
        960,
        1017,
        30,
        (
            "三组都能看到变化，都朝偏移方向修正。初次修正的方向正确，仍然可能抓空。",
            "中栏与左栏只改变纠偏练习。右栏也换过练习的商品组合。直接给定目标，单独检查动作网络。",
        )[j],
        MUTED,
        bold=0,
    )
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda x: part(x, j=0), lambda x: part(x, j=1)])
