"""Two unretimed triptychs from one held layout. No language or wall-clock inference."""

import argparse
from pathlib import Path

import numpy as np
from film import BLUE, MUTED, ORANGE, TEAL, Clip, assemble, get
from mix_film import lines


def story(root, late):
    paths = [
        "slipD/read-n4-t24/27001/-1",
        "sblind/blind/slipD/read-n4-t24/27001/2",
        "slipD/read-n4-t24/27001/2",
        "sblind/blind/slipD/read-n4-t24/27001/0",
        "slipD/read-n4-t32/27001/2",
        "slipC/read-n4-t39/27001/2",
    ][3 * int(late) : 3 + 3 * int(late)]
    c = Clip(root, paths, lead=77, tail=57)
    title = "挪动方向和时机都会改变结果" if late else "伸手时，黄油突然挪了 3 厘米"
    c.title(
        title,
        ("02" if late else "01")
        + "    /    只测动作网络    ·    同一起点    ·    直接指定黄油，无语言推理",
        "仿真时间",
    )
    if not late:
        tags = ("黄油不动", "挪动后继续照旧执行", "挪动后继续看图")
        subtitle = "左栏先记录黄油没动时的全部控制命令。中栏原样重放这些命令。右栏每隔 0.2 秒根据画面和手的位置更新动作。"
        footer = "两边都未收到物体移动的提示。沿 Y 轴挪动的 48 次试验里，照旧执行成功 4 次，继续更新动作成功 38 次。"
    else:
        tags = ("换方向，照旧执行", "继续看图，稍晚挪动", "继续看图，即将夹取")
        subtitle = "左栏沿 X 轴挪动，夹爪仍然能抓住。中、右两栏沿 Y 轴挪动，右栏的黄油又晚了 0.35 秒才移动。"
        footer = "只看最后有没有抓到，会把碰巧还能抓到也算作纠偏。这里选取同一布局作示例，所有画面均按仿真原速播放。"
    c.label(960, 158, 30, subtitle, MUTED, bold=0)
    ref = None
    for j, (path, m) in enumerate(zip(paths, c.meta, strict=True)):
        q = get((root / "cinema" / path).with_suffix(".json"))
        assert q["verified"] and not q["view_mismatch"] and not q["motor_mismatch"]
        assert m["success"] == ((True, True, False) if late else (True, False, True))[j]
        e = m["event"]
        d, tick = e["direction"], e["tick"]
        assert d == ((0, 2, 2) if late else (-1, 2, 2))[j]
        assert tick == ((24, 32, 39) if late else (24, 24, 24))[j]
        assert not e["overlap"] and not e["contact"] and not e["lift"] and e["mm"] == 30
        c.label(c.cx[j], 204, 35, tags[j], BLUE)
        with np.load((root / path).with_suffix(".npz")) as z:
            x = z["states"][:25], z["actions"][:24]
            if ref is None:
                ref = x
            for here, old in zip(x, ref, strict=True):
                np.testing.assert_array_equal(here, old)
            picks = np.flatnonzero(z["checks"][:, 13])
        n = m["steps"]
        stages = [(-1, "伸向黄油", MUTED)]
        if d >= 0:
            axis = "Y" if d == 2 else "X"
            stages.append(
                (tick, f"{tick / 20:.2f} 秒    沿 {axis} 轴移了 3 厘米", ORANGE)
            )
        if m["success"]:
            p = int(picks[0] + 1)
            stages += [
                (p, f"{p / 20:.2f} 秒    夹起黄油", TEAL),
                (n, f"{n / 20:.2f} 秒    放稳，定格", TEAL),
            ]
            desc = (
                "沿用原命令也成功了" if path.startswith("sblind") else "黄油已放入篮子"
            )
        else:
            assert n == 200 and not picks.size
            stages += [(n, "10 秒到时    未能拿起", ORANGE)]
            desc = "未能抓住黄油"
        lines(c, j, stages)
        c.label(c.cx[j], 945, 30, desc, MUTED, c.lead + n)
    c.label(960, 1018, 30, footer, MUTED, bold=0)
    return c


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    assemble(
        args.root, args.dest, [lambda r: story(r, False), lambda r: story(r, True)]
    )
