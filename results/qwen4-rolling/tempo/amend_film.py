"""Illustrate two real-time updates and a disagreement between the motor input and text monitor."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get, out
from mix_film import lines

GOALS = ("碗放到盘子上", "碗放到炉子上", "碗放到柜顶", "酒瓶放到酒架上", "酒瓶放到柜顶")
NAMES = ("碗", "酒瓶")


def part(root, second=False):
    case = 8 if second else 7
    src = [(20, 0), (36, 0)] if second else [(36, 0), (36, 1)]
    paths = [f"change_role/role-t{t}/decide/{case:03d}/{v}" for t, v in src]
    c = Clip(root, paths, lead=84, tail=66)
    c.title(
        "同一道改令题，两个时刻重跑，右边放错了"
        if second
        else "手已经伸向酒瓶，新指令要求重新判断拿什么",
        ("02" if second else "01")
        + "    /    Qwen4 高思考    ·    收到改令和新画面时保留先前的推理",
        "两次独立运行",
    )
    if second:
        cue = "起初拿碗。新要求要看 Dale 换牌六次后是否拿着蓝牌。他拿到的是红牌，因此要把酒瓶放上酒架。"
        heads = ("第 1.00 秒改令", "第 1.80 秒改令")
        foot = "两次的文字回答都提到酒架。右侧给手臂的分数却更偏向柜顶。两次思考内容可能不同，不能把差异全算在时间上。"
    else:
        cue = "第 1.80 秒收到新要求。换牌六次后 Yuki 拿着绿牌，两侧都该执行「不是红牌」对应的动作。"
        heads = ("红牌就放酒瓶，否则把碗放到炉子上", "红牌就放碗，否则把酒瓶放到柜顶")
        foot = "两侧新要求只对调了条件对应的动作。模型继续推理时先停手，收到新选择后再动。初态相同，动作不保证逐帧一致。"
    c.label(960, 157, 31, cue, MUTED, bold=0)
    for i, (k, m) in enumerate(zip(c.paths, c.meta, strict=True)):
        f = get((root / "cinema" / k).with_suffix(".json"))
        assert f["verified"] and not f.get("motor_differences")
        assert m["language"]["active"] and m["overruns"] == 0
        stage = {e["stage"]: e for e in m["signals"] if e["active"]}
        assert set(stage) == {"start", "dest"}
        old, order = stage["start"], stage["dest"]
        a = int(np.argmax(old["value"][:2]))
        y = int(np.argmax(order["value"][2:]))
        assert a == m["old"] and old["tick"] < m["when"] < order["tick"]
        assert m["success"] == (not second or not i)
        if second:
            assert m["goal"] == 3 and m["language"]["place_monitor"] == 3
        elif i:
            assert m["goal"] == 4
        else:
            assert m["goal"] == 1
        c.label(c.cx[i], 213, 36, heads[i], TEAL if m["success"] else ORANGE)
        with np.load((root / k).with_suffix(".npz")) as z:
            active = np.flatnonzero((np.abs(z["actions"][:, :6]) > 1e-5).any(1))
            updated = int(active[active >= m["when"]][0])
            assert updated > order["tick"]
            assert (z["trace"][m["when"] : updated, 0] < 0).all()
            lifted = int(np.flatnonzero(z["checks"][:, 2 + int(y >= 3)])[0]) + 1
            assert m["stable"][y] > 0 and m["stable"][y] > lifted > updated
        tone = TEAL if m["success"] else ORANGE
        events = [
            (-1, "开始前    等待原题", MUTED),
            (0, "读原题", MUTED),
            (
                int(active[0]),
                f"{out(m['movement_ms'])} 秒    先朝{NAMES[a]}伸手，仍在推理",
                BLUE,
            ),
            (m["when"], f"{out(m['reveal_ms'])} 秒    改令，取消没发出的动作", ORANGE),
            (order["tick"], f"{out(order['received'])} 秒    选择把{GOALS[y]}", tone),
            (lifted, f"{lifted / 20:.2f} 秒    抬起{NAMES[int(y >= 3)]}", tone),
            (
                m["stable"][y],
                f"{m['stable'][y] / 20:.2f} 秒    {GOALS[y]}"
                + ("，达标" if m["success"] else "，放错了"),
                tone,
            ),
        ]
        if not m["success"]:
            assert y == 4 and m["steps"] == 240
            events.append((240, "12.00 秒    仍未完成，定格", tone))
        lines(c, i, events, y=955)
    c.label(960, 1028, 31, foot, MUTED, bold=0)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [part, lambda r: part(r, True)])
