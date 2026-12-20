"""Examples selected after the trials, with the actual measured decision and motion times."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def story(root, failed):
    item = 24000 if failed else 24001
    disk = [f"bagm/run/{item}/{i}" for i in range(2)]
    c = Clip(root, disk, lead=92, tail=67)
    title = (
        "两边都抓对了，左栏的橙汁却未通过判定"
        if failed
        else "先拿奶酪，手在动的时候算出下一件"
    )
    caption = (
        ("02" if failed else "01")
        + "    /    Qwen4 高思考    ·    同一起点，两种到店顺序    ·    画面按真实时间播放"
    )
    c.title(title, caption, "装篮测试")
    if failed:
        first = "字母汤罐"
        second = ["橙汁", "番茄酱罐"]
        order = ["Kim → Lea → Nora → Roy", "Kim → Nora → Lea → Roy"]
        cue = "先放字母汤罐，再放第三位顾客要的东西。Kim 要黄油，Lea 要番茄酱罐，Nora 要橙汁，Roy 没有下单。"
        footer = "左边橙汁看上去已经落在篮口，但 520 步里没有一步被环境判为入篮。展示的两对来自总共 48 对要求。"
    else:
        first = "奶油奶酪盒"
        second = ["牛奶", "黄油"]
        order = ["Rob → Lea → Sofia → Nora", "Rob → Sofia → Lea → Nora"]
        cue = "先放奶油奶酪盒，再放第二位顾客要的东西。Rob 要橙汁，Lea 要牛奶，Sofia 要黄油，Nora 没有下单。"
        footer = "上方展示推导出的到店次序。题目只给三条谁比谁早的线索。两次都是先动手，随后收到第二件的决定。"
    c.label(960, 155, 30, cue, MUTED, bold=0)
    for j, (path, m) in enumerate(zip(disk, c.meta, strict=True)):
        meta = get((root / "cinema" / path).with_suffix(".json"))
        assert meta["verified"] and not meta["motor_mismatch"]
        assert not m["overruns"] and m["language"]["monitor"] == m["label"]
        assert m["label"] == (["04", "02"] if failed else ["15", "16"])[j]
        a, b = m["targets"]
        front, last = [s for s in m["signals"] if s["active"]]
        assert front["stage"] == "front" and last["stage"] == "both"
        assert "012456"[np.argmax(front["value"][:6])] == str(a)
        assert "012456"[np.argmax(last["value"][6:])] == str(b)
        start = m["first_ms"] / 1000
        pick = last["received"] / 1000
        assert 0 < start < pick and abs(m["elapsed_ms"] - 50 * m["steps"]) < 2
        c.label(c.cx[j], 211, 36, order[j], BLUE)
        with np.load((root / path).with_suffix(".npz")) as z:
            bits = z["checks"]
        if failed and j == 0:
            assert m["steps"] == 520 and not bits[:, 14 + b].any()
        lift = int(np.flatnonzero(bits[:, 7 + b])[0] + 1)
        assert lift > m["end"][a] > last["tick"]
        finish = m["steps"]
        stages = [
            (-1, "等待指令", MUTED),
            (0, "读取指令和相机画面", BLUE),
            (round(start * 20), f"{start:.2f} 秒    伸向{first}，继续推理", TEAL),
            (last["tick"], f"{pick:.2f} 秒    决定接着拿{second[j]}", BLUE),
            (m["end"][a], f"{m['end'][a] / 20:.2f} 秒    {first}已放稳", TEAL),
            (lift, f"{lift / 20:.2f} 秒    已抬起{second[j]}", BLUE),
            (
                finish,
                f"{finish / 20:.2f} 秒    "
                + ("两件放稳，定格" if m["on_time"] else "未做成，定格"),
                TEAL if m["on_time"] else ORANGE,
            ),
        ]
        lines(c, j, stages, y=953)
    c.label(960, 1024, 30, footer, MUTED, bold=0)
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    assemble(a.root, a.dest, [lambda r: story(r, False), lambda r: story(r, True)])
