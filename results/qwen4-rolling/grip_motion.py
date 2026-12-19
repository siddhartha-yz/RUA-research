"""An offline SVG of actual arm separation and reference separation after one second."""

import argparse
import gzip
import json
from html import escape
from pathlib import Path
from statistics import median

INK = "#173342"
SUB = "#4b646f"
GREEN = "#007669"
GRAY = "#647797"
LINE = "#d8e3e4"
W, H = 1240, 1050


def draw(rows):
    selected = sorted(
        (q for q in rows if q["basket"]), key=lambda r: (r["i"] != 23, r["i"])
    )
    assert len(selected) == 23 and selected[0]["i"] == 23
    groups = [
        [(j + 1, r) for j, r in enumerate(selected) if r["two_objects"] == v]
        for v in (True, False)
    ]
    assert list(map(len, groups)) == [13, 10]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title desc">',
        '<title id="title">给不给改令，一秒后手部位置相差多少？</title>',
        '<desc id="desc">每组各比较两次自主控制和两支示范的一秒末手部间距，单位毫米。第 1 组牛奶的手部间距分别为 1.0 和 152.9 毫米。</desc>',
        '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Noto Sans CJK JP,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def rect(x, y, w, h, c, rad=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}"/>'
        )

    def label(x, y, txt, size=18, col=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{col}">{escape(str(txt))}</text>'
        )

    def point(x, y, reference=False):
        if reference:
            rect(x - 5, y - 5, 10, 10, GRAY, 1)
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="5.7" fill="{GREEN}"/>')

    rect(0, 0, W, H, "#fff")
    label(40, 52, "给不给改令，一秒后手部位置相差多少？", 34, INK, True)
    label(
        40,
        91,
        "从同一状态出发，一次只给原令，一次再给改令。量两次运行在同一时刻手臂末端的直线距离。",
        21,
        SUB,
    )
    point(46, 128)
    label(64, 135, "两次自主控制", 19, GREEN, True)
    point(260, 128, True)
    label(278, 135, "两支示范", 19, GRAY, True)
    label(1200, 135, "仿真时间 1 秒　 /　 距离单位为毫米", 18, SUB, False, "end")
    for col, rs in enumerate(groups):
        x = 30 + 602 * col
        rect(x, 160, 578, 793, "#f6f9f9", 12)
        label(
            x + 20,
            202,
            "还要换物体　13 组" if not col else "只换放置位置　10 组",
            24,
            INK,
            True,
        )
        sep = median(r["response"]["shift_mm"][-1] for j, r in rs)
        demo = median(r["response"]["gap_mm"][-1] for j, r in rs)
        label(x + 20, 239, f"中位数　自主控制 {sep:.1f}　　示范 {demo:.1f}", 19, SUB)
        base = x + 85
        for tick in [0, 100, 200, 300]:
            xpos = base + tick * 0.94
            rect(xpos, 300, 1, len(rs) * 46 + 16, LINE)
            label(xpos, 286, tick, 16, SUB, False, "middle")
        for px, h in [
            (x + 19, "组号"),
            (x + 427, "实测"),
            (x + 492, "示范"),
            (x + 558, "落点"),
        ]:
            label(px, 286, h, 16, SUB, True, "start" if h == "组号" else "end")
        for z, (j, r) in enumerate(rs):
            y = 331 + 46 * z
            a = r["response"]["shift_mm"][-1]
            b = r["response"]["gap_mm"][-1]
            assert 0 <= a <= 300 and 0 <= b <= 300
            left, right = round(base + 0.94 * a, 2), round(base + 0.94 * b, 2)
            dest = r["world"]["baseline"]["outcome"]
            if j == 1:
                rect(x + 9, y - 20, 558, 40, "#e1f1ec", 6)
            label(x + 19, y + 6, f"{j:02d}", 17, INK, j == 1)
            rect(min(left, right), y - 1, abs(right - left), 2, "#bdcdd1")
            point(right, y, True)
            point(left, y)
            label(x + 427, y + 6, f"{a:.1f}", 18, GREEN, True, "end")
            label(x + 492, y + 6, f"{b:.1f}", 18, GRAY, False, "end")
            label(
                x + 558,
                y + 6,
                {"in": "篮内", "out": "篮外", "other": "未定"}[dest],
                17,
                {"in": INK, "out": GREEN, "other": "#94512b"}[dest],
                dest != "in",
                "end",
            )
    label(652, 819, "这里的落点按仿真 6 秒末判定。", 18, INK, True)
    label(652, 856, "只看改令后最初抓住的物体。手与物体可能", 18, SUB)
    label(652, 887, "已经分开，手部间距不能当作搬运距离。", 18, SUB)
    label(
        40,
        993,
        "组号与逐组复核页一致。第 1 组是牛奶改拿奶油奶酪。第 13、17 组共用同一个物理起点。",
        19,
        SUB,
    )
    label(
        40,
        1026,
        "Qwen4-35B-A3B-FP8   /   LIBERO-Object     ·     23 组测试，22 个不同物理起点，21 个示范来源",
        17,
        SUB,
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rows", type=Path, default=Path(__file__).with_name("grip_rows.json.gz")
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with gzip.open(a.rows, "rt", encoding="utf8") as f:
        doc = draw(json.load(f)["rows"])
    with a.out.open("x", encoding="utf8") as f:
        f.write(doc)
