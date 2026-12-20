"""Render synchronized, unretimed 20 Hz simulator replays with Chinese annotations."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

LIGHT = "F3F7F8"
TEAL = "79E5CF"
MUTED = "ACC4D2"
ORANGE = "FFC37D"
BLUE = "9BCDFF"
DARK = "0C1B29"
ASS = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Noto Sans CJK SC,36,&H00ECEFF2,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
PLACES = ("盘子", "炉子", "柜顶", "酒架", "柜顶")


def stamp(i):
    v = i * 5
    return f"0:{v // 6000:02d}:{v // 100 % 60:02d}.{v % 100:02d}"


def get(p):
    return json.loads(p.read_text())


def out(s):
    return f"{s * 0.001:.2f}"


class Clip:
    def __init__(self, root, paths, lead=40, tail=40, until=None):
        self.paths = paths
        self.root = root
        self.meta = [get((root / p).with_suffix(".json")) for p in paths]
        self.n = len(paths)
        self.lead = lead
        self.ticks = until or max(m["steps"] for m in self.meta)
        self.length = self.lead + self.ticks + tail
        self.ass = [ASS]
        if all("init" in m for m in self.meta):
            assert len({m["init"] for m in self.meta}) == 1
        elif all("case" in m for m in self.meta):
            assert len({m["case"] for m in self.meta}) == 1
        elif all("layout" in m for m in self.meta):
            assert len({(m["layout"], m["initial"]) for m in self.meta}) == 1
        else:
            assert len({(m["idx"], m["initial"]) for m in self.meta}) == 1
        assert all(
            get((root / "cinema" / p).with_suffix(".json"))["verified"] for p in paths
        )
        assert self.n in (2, 3)
        self.cx = [487, 1433] if self.n == 2 else [332, 960, 1588]

    def label(self, x, y, size, s, color=LIGHT, a=0, b=None, align=5, bold=1):
        if b is None:
            b = self.length
        if a >= b:
            return
        c = color[4:] + color[2:4] + color[:2]
        self.ass.append(
            f"Dialogue: 1,{stamp(a)},{stamp(b)},Main,,0,0,0,,"
            + r"{\an"
            + str(align)
            + rf"\pos({x},{y})\fs{size}\1c&H{c}&\b{bold}"
            + "}"
            + s
            + "\n"
        )

    def title(self, h, caption, split="开发集"):
        self.label(46, 42, 31, caption, TEAL, align=4)
        self.label(43, 105, 52, h, align=4)
        self.label(
            1872,
            42,
            30,
            "LIBERO    /    20 Hz    /    " + split,
            MUTED,
            align=6,
            bold=0,
        )
        self.label(1872, 103, 40, "起点定格", MUTED, b=self.lead, align=6)
        for i in range(self.ticks):
            a = self.lead + i
            self.label(
                1872, 103, 40, f"原速    {i / 20:05.2f} 秒", LIGHT, a, a + 1, align=6
            )
        self.label(
            1872,
            103,
            40,
            f"定格    {self.ticks / 20:05.2f} 秒",
            MUTED,
            self.lead + self.ticks,
            align=6,
        )

    def signal(self, j, y, what="碗", direct=False):
        x = self.cx[j]
        m = self.meta[j]
        stop = self.lead + m["steps"]
        now = self.lead
        act = now + round(m["movement_ms"] * 0.02)
        v = next((k for k in m.get("signals", []) if k["stage"] == "dest"), None)
        pick = next(
            (k for k in m.get("signals", []) if k["stage"] == "pick" and k["active"]),
            None,
        )
        if direct:
            self.label(x, y, 36, "已给出目标", MUTED, 0, act)
            self.label(x, y, 36, f"{out(m['movement_ms'])} 秒    动手", TEAL, act, stop)
        elif v:
            choice = v["value"][2:].index(1.0)
            border = now + v["tick"]
            assert border <= stop
            self.label(x, y, 36, "等待发令", MUTED, 0, now)
            early = pick and act < border
            self.label(x, y, 36, "读题中", MUTED, now, min(act, border))
            if early:
                self.label(
                    x,
                    y,
                    36,
                    f"{out(m['movement_ms'])} 秒    开始拿{what}，仍在推理",
                    BLUE,
                    act,
                    border,
                )
            self.label(
                x,
                y,
                36,
                f"{out(v['received'])} 秒    选了{PLACES[choice]}",
                TEAL if choice == m["goal"] else ORANGE,
                border,
                stop,
            )
        if m["success"]:
            status = f"{out(m['elapsed_ms'])} 秒    放对并稳定"
            c = TEAL
        else:
            status = "未完成"
            c = ORANGE
        self.label(x, y, 36, status, c, stop)

    def render(self, dst):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            (r / "sub.ass").write_text("".join(self.ass))
            streams = []
            args = []
            last = ""
            for j, p in enumerate(self.paths):
                (r / str(j)).mkdir()
                for i in range(self.length):
                    n = max(0, min(self.meta[j]["steps"], i - self.lead))
                    f = self.root / "cinema" / p / f"{n:04d}.jpg"
                    assert f.is_file(), f
                    (r / str(j) / f"{i:04d}.jpg").symlink_to(f.resolve())
                args += ["-framerate", "20", "-i", f"{j}/%04d.jpg"]
                if self.n == 2:
                    w, h, y = 850, 650, 257
                    vf = "crop=704:538:0:46,"
                else:
                    w, h, y = 602, 602, 241
                    vf = ""
                x = self.cx[j] - w // 2
                streams.append(
                    f"[{j}:v]{vf}scale={w}:{h}:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[in{j}]"
                )
                if j == 0:
                    streams.append(f"[in0]pad=1920:1080:{x}:{y}:color=0x{DARK}[m0]")
                else:
                    streams.append(f"{last}[in{j}]overlay={x}:{y}:shortest=1[m{j}]")
                last = f"[m{j}]"
            streams.append(f"{last}ass=sub.ass[vid]")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-nostdin",
                    "-v",
                    "error",
                    "-filter_complex_threads",
                    "3",
                    *args,
                    "-filter_complex",
                    ";".join(streams),
                    "-map",
                    "[vid]",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "5",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                    "-frames:v",
                    str(self.length),
                    "-movflags",
                    "+faststart",
                    str(dst.resolve()),
                ],
                check=True,
                cwd=r,
            )


def first(root):
    c = Clip(
        root, [f"live0/parallel/roster/000/{i}" for i in range(2)], lead=58, tail=45
    )
    c.title(
        "只交换前两条指令的顺序，碗该送去哪儿？",
        "01     /     同一张桌子     ·     Qwen4 边推理边动手",
    )
    c.label(
        960,
        163,
        36,
        "把碗送到 F 最后分到的地方。开始时，E 分到炉子，F 分到柜顶，M 分到盘子。",
        MUTED,
        bold=0,
    )
    for j in range(2):
        m = c.meta[j]
        assert m["success"] and m["language"]["formatted"] == [2, 1][j] == m["goal"]
        ops = ("E 和 F      E 和 M", "E 和 M      E 和 F")[j]
        c.label(
            c.cx[j],
            220,
            35,
            "依次互换     " + ops + "      F 和 M      E 和 M",
            ORANGE if j == 0 else BLUE,
        )
        c.signal(j, 957)
    c.label(
        960,
        1028,
        34,
        "两次都只给模型英文原题、相机画面和手臂读数。两边文字用词相同，顺序不同。",
        MUTED,
        bold=0,
    )
    return c


def second(root):
    key = "/roster/000/1"
    c = Clip(
        root,
        [p + key for p in ("picompose/direct-skip", "live0/wait", "live0/parallel")],
        lead=36,
        tail=50,
    )
    c.title(
        "右边那道题，等推理结束再动要多花多久？", "02     /     从发令到碗稳定放上炉子"
    )
    assert all(m["success"] and m["goal"] == 1 for m in c.meta)
    for j, (a, b) in enumerate(
        [
            ("π0.5    直接题", "告知目标是炉子"),
            ("Qwen4    先推理", "读换单题，选完再动"),
            ("Qwen4    边想边动", "读同一道换单题"),
        ]
    ):
        c.label(c.cx[j], 164, 40, a, [ORANGE, BLUE, TEAL][j])
        c.label(c.cx[j], 211, 32, b, MUTED, bold=0)
        c.signal(j, 895, direct=j == 0)
    c.label(960, 965, 39, "先完成的一栏会定格。两次 Qwen4 用同一套权重，分别现场推理。")
    c.label(
        960,
        1032,
        31,
        "左边使用 RLinf 的 π0.5 LIBERO 权重，作为已知目的地时的速度参考。单例不能代替总体结果。",
        MUTED,
        bold=0,
    )
    return c


def branch(root, after):
    import numpy as np

    group = "devpair1" if after else "devmatch1"
    paths = [f"{group}/t65/001/{i}" for i in (3, 4)]
    c = Clip(root, paths, lead=38, tail=44, until=157)
    rows = [np.load((root / p).with_suffix(".npz")) for p in paths]
    for key, k in (("states", 66), ("actions", 65)):
        np.testing.assert_array_equal(rows[0][key][:k], rows[1][key][:k])
    a, b = c.meta
    assert b["success"] and a["success"] == after and (after or a["stable"][4] > 0)
    c.title(
        "练过同一种抓法、两种放法之后"
        if after
        else "抓酒瓶时还不知道放哪儿，后来能改吗？",
        ("02     /     替换酒架示范" if after else "01     /     原始示范")
        + "     ·     动作头单独测试，按仿真时间播放",
    )
    c.label(
        960,
        163,
        34,
        "在同一个起点重来两次。前 3.25 秒只告诉它拿酒瓶，之后才给出正确目的地。",
        MUTED,
        bold=0,
    )
    fork = c.lead + 65
    for j, p in enumerate(c.meta):
        x = c.cx[j]
        c.label(x, 220, 37, "目的地未给出", MUTED, b=fork)
        c.label(
            x, 220, 38, "新要求    放上" + ("酒架" if j == 0 else "柜顶"), BLUE, fork
        )
        c.label(x, 957, 36, "两边前 65 步的动作完全相同", TEAL, b=fork)
        placed = min(v for v in p["stable"] if v > 0)
        c.label(
            x,
            957,
            36,
            "动作头根据现场画面和目的地继续预测",
            LIGHT,
            fork,
            c.lead + placed,
        )
        msg = (
            "稳定放到" + ("酒架" if j == 0 else "柜顶")
            if p["success"]
            else "放到了柜顶，去错地方"
        )
        c.label(x, 957, 36, msg, TEAL if p["success"] else ORANGE, c.lead + placed)
    c.label(
        960,
        1028,
        32,
        "开发集 8 个起点，每个都试两个去向。两边都成功的起点有 "
        + ("7 个" if after else "0 个")
        + "。这里不给语言模型计分。",
        MUTED,
        bold=0,
    )
    return c


def causal(root):
    import numpy as np

    paths = ["live1/parallel/roster/002/0", "effect1/flip/roster/002/0"]
    c = Clip(root, paths, lead=48, tail=54)
    base, other = c.meta
    assert base["goal"] == other["choice"] == 3 and other["donor"] == other["hit"] == 4
    assert base["success"] and other["changed"] == 60 and other["arrival"] == 59
    with (
        np.load((root / paths[0]).with_suffix(".npz")) as a,
        np.load((root / paths[1]).with_suffix(".npz")) as b,
    ):
        np.testing.assert_array_equal(a["states"][:61], b["states"][:61])
    c.title(
        "只把语言模型最后给出的向量换掉，手会去哪儿？",
        "03     /     固定题目与动手时刻     ·     用记录重放，干预一次",
    )
    c.label(
        960,
        163,
        36,
        "原题要把酒瓶送上酒架。右边在同一时刻，换入另一道题的语言向量。",
        MUTED,
        bold=0,
    )
    unlock = c.lead + 59
    for i, x in enumerate(c.cx):
        c.label(x, 220, 37, ("原信号", "替换信号")[i], (TEAL, ORANGE)[i])
        c.label(x, 957, 38, "前 60 步的动作逐项相同", LIGHT, b=unlock)
        c.label(
            x,
            957,
            38,
            ("读出酒架", "读出柜顶")[i],
            (TEAL, ORANGE)[i],
            unlock,
            c.lead + c.meta[i]["steps"],
        )
        c.label(
            x,
            957,
            38,
            ("放上酒架", "放上柜顶")[i],
            (TEAL, ORANGE)[i],
            c.lead + c.meta[i]["steps"],
        )
    c.label(
        960,
        1028,
        31,
        "模型仍用相同的五个选项。先核对原动作能完整重现，再替换一个 2048 维向量。",
        MUTED,
        bold=0,
    )
    return c


def assemble(root, output, parts):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        names = []
        for i, part in enumerate(parts):
            part(root).render(d / f"{i}.mp4")
            names.append(f"file '{i}.mp4'")
        (d / "all.txt").write_text("\n".join(names) + "\n")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                "all.txt",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output.resolve()),
            ],
            check=True,
            cwd=d,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--branch", action="store_true")
    p.add_argument("--causal", action="store_true")
    a = p.parse_args()
    parts = (
        [lambda r: branch(r, False), lambda r: branch(r, True)]
        if a.branch
        else [first, second]
    )
    assemble(a.root, a.output, [causal] if a.causal else parts)
