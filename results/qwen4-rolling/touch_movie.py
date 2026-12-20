"""Compose side-by-side native renders. Requires ffmpeg with libass and Noto Sans CJK SC."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

CASES = [
    ("00", "黄油", "接触减轻了，还是没抓住", (388, 310), (378, 313)),
    ("02", "奶油奶酪", "只减小顶压分量，救回一次抓取", (346, 438), (369, 341)),
    ("05", "番茄酱", "平移全部置零，错过一次抓取", (154, 279), (344, 286)),
]
METHODS = ("keep", "drop", "normal")
HEADINGS = ("沿用原动作", "一拍平移全部置零", "一拍只去掉顶压分量")
COLORS = ("C6D4DE", "F2B67E", "71D5CF")
WHITE = "F2F5F7"
SOFT = "AEC1CE"
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1728
PlayResY: 972
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Noto Sans CJK SC,36,&H00ECEFF2,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def stamp(frame):
    tick = frame * 4
    return f"0:{tick // 6000:02d}:{tick // 100 % 60:02d}.{tick % 100:02d}"


def compose(data, folder, case_index):
    stem, object_name, conclusion, zoom, wide = CASES[case_index]
    meta = json.loads((data / "meta.json").read_text())
    issue = meta["issue_ms"]
    alert = meta["alarm"]
    assert issue in (-400, 0, -100) and 0 <= issue - alert < 100
    frames = meta["frames"]
    slow = [i for i in range(20, 80) for _ in range(2)]
    whole = list(range(0, frames, 2))
    source = slow + whole + [frames - 1] * 40
    n = len(source)
    end = len(slow) + len(whole)
    events = [HEADER]

    def txt(a, b, x, y, size, color, words, align=5, bold=0):
        hexcolor = color[4:] + color[2:4] + color[:2]
        if a < b:
            events.append(
                f"Dialogue: 2,{stamp(a)},{stamp(b)},Main,,0,0,0,,"
                + r"{\an"
                + str(align)
                + rf"\pos({x},{y})\fs{size}\1c&H{hexcolor}&\b{bold}"
                + "}"
                + words
                + "\n"
            )

    txt(
        0,
        n,
        48,
        41,
        35,
        "72D4D0",
        f"0{case_index + 1} / 03     LIBERO    ·    换物示范重放    /    目标偏移 30 毫米",
        4,
        1,
    )
    txt(0, n, 48, 94, 52, WHITE, object_name + "    " + conclusion, 4, 1)
    txt(0, len(slow), 1680, 41, 35, SOFT, "接触特写    0.25 倍速", 6)
    txt(len(slow), end, 1680, 41, 35, SOFT, "仿真回放    1 倍速", 6)
    txt(end, n, 1680, 41, 35, SOFT, "最终状态    定格", 6)
    txt(end, n, 1680, 96, 34, SOFT, "闭爪后 %.1f 秒" % ((frames - 51) / 50), 6)
    for k, frame in enumerate(source[:end]):
        if k and frame == source[k - 1]:
            continue
        t = (frame - 50) * 20
        name = (
            ("闭爪前" if t < 0 else "闭爪后") + f" {abs(t) / 1000:.2f} 秒"
            if t
            else "发出闭爪命令"
        )
        txt(k, k + (2 if k < len(slow) else 1), 1680, 96, 39, WHITE, name, 6, 1)
    opts = []
    filters = []
    for idx, method in enumerate(METHODS):
        s = meta["outcomes"][method]
        cx = 312 + 552 * idx
        txt(0, n, cx, 151, 42, COLORS[idx], HEADINGS[idx], 5, 1)
        txt(0, n, cx, 757, 36, COLORS[idx], f"接触冲量   {s['integral']:.3f} N·s", 5, 1)
        txt(
            end - 25,
            n,
            cx,
            810,
            41,
            ("6ED6BD" if s["second"] else "F1B290"),
            ("进篮" if s["second"] else "未进篮"),
            5,
            1,
        )
        od = folder / str(idx)
        od.mkdir()
        for j, frame in enumerate(source):
            img = data / method / f"{frame:04d}.jpg"
            assert img.exists()
            (od / f"{j:04d}.jpg").symlink_to(img)
        opts += ["-framerate", "25", "-i", f"{idx}/%04d.jpg"]
        filters.append(f"[{idx}:v]split=2[s{idx}][w{idx}]")
        for tag, where, side, cut in [
            ("s", zoom, 252, f"end_frame={len(slow)}"),
            ("w", wide, 556, f"start_frame={len(slow)}"),
        ]:
            x, y = [min(672 - side, max(0, q - side // 2)) for q in where]
            filters.append(
                f"[{tag}{idx}]trim={cut},setpts=PTS-STARTPTS,crop={side}:{side}:{x}:{y},scale=528:528:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[{tag}{idx}c]"
            )
        filters.append(f"[s{idx}c][w{idx}c]concat=n=2:v=1:a=0[v{idx}]")
    when = "闭爪时" if issue == 0 else f"闭爪前 {-issue} 毫秒"
    txt(
        0,
        n,
        48,
        878,
        36,
        WHITE,
        f"闭爪前 {-alert} 毫秒确认持续接触    /    {when}执行对照    /    比较接下来 100 毫秒的接触冲量",
        4,
    )
    txt(
        0,
        n,
        48,
        930,
        32,
        SOFT,
        "三条轨迹从相同状态出发，只允许改一条平移命令。旋转、夹爪和后续命令全部相同。",
        4,
    )
    txt(0, n, 1680, 930, 31, SOFT, "未调用 Qwen", 6)
    for first, last in [(0, len(slow)), (len(slow), end - 25)]:

        def at(t, first=first, last=last):
            return next(
                (k for k in range(first, last) if (source[k] - 50) * 20 >= t), last
            )

        for i in range(3):
            cx = 312 + 552 * i
            txt(first, at(alert), cx, 810, 33, SOFT, "按原计划接近")
            txt(at(alert), at(issue), cx, 810, 35, "F2B67E", "检测到持续接触")
            txt(
                at(issue),
                at(issue + 100),
                cx,
                810,
                36,
                COLORS[i],
                ("原动作继续", "平移置零", "去掉顶压分量")[i],
                5,
                1,
            )
            txt(at(issue + 100), last, cx, 810, 33, SOFT, "执行相同的后续命令")
    (folder / "labels.ass").write_text("".join(events))
    filters += [
        "[v0]pad=1728:972:48:186:color=0x10202D[p0]",
        "[p0][v1]overlay=600:186:shortest=1[p1]",
        "[p1][v2]overlay=1152:186:shortest=1,drawbox=x=48:y=844:w=1632:h=2:color=0x374D5B:t=fill,ass=labels.ass[vid]",
    ]
    (folder / "build.txt").write_text(";\n".join(filters))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-filter_complex_threads",
            "3",
            *opts,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[vid]",
            "-an",
            "-r",
            "25",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "part.mp4",
        ],
        cwd=folder,
        check=True,
    )
    check = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            "part.mp4",
        ],
        cwd=folder,
    )
    assert int(check) == n, (n, check)
    print(stem, n, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("mp4", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.mp4.resolve().parent) as temp:
        root = Path(temp)
        entries = []
        for i, (stem, *_) in enumerate(CASES):
            folder = root / stem
            folder.mkdir()
            compose(a.images.resolve() / stem, folder, i)
            entries.append(f"file '{stem}/part.mp4'\n")
        (root / "parts.txt").write_text("".join(entries))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                "parts.txt",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(a.mp4.resolve()),
            ],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
