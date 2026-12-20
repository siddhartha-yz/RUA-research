"""Two synchronised time histories, first at one frame per 2 ms, then at 1x."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from touch_movie import HEADER, SOFT, WHITE, stamp

WAIT = "EAB477"
NOW = "72D9C9"


def compose(data, folder, order):
    m = json.loads((data / "meta.json").read_text())
    times = m["times"]
    delay = m["delay"]
    assert times[:150] == list(range(-100, 200, 2))
    assert times[150] == -1000 - m["alarm"]
    assert times[151] - times[150] == 40
    assert m["wait"]["win"] != m["now"]["win"]
    assert m["wait"]["xy"][50] == m["now"]["xy"][50]
    end = len(times)
    n = end + 38
    events = [HEADER]

    def txt(a, b, x, y, size, color, words, align=4, bold=0):
        if a >= b:
            return
        hexcolor = color[4:] + color[2:4] + color[:2]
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
        42,
        34,
        NOW,
        f"0{order + 1} / 02     LIBERO    ·    奶油奶酪    /    物体偏移 30 毫米",
        4,
        1,
    )
    title = (
        "提前减小顶压，原来能抓住的没抓住"
        if m["wait"]["win"]
        else "提前减小顶压，这一次救回了抓取"
    )
    txt(0, n, 48, 99, 51, WHITE, title, 4, 1)
    txt(0, 150, 1680, 44, 35, SOFT, "接触特写    0.05 倍速", 6)
    txt(150, end, 1680, 44, 35, SOFT, "从闭爪前一秒重放    1 倍速", 6)
    txt(end, n, 1680, 44, 35, SOFT, "最终状态    定格", 6)
    txt(0, n, 1680, 100, 36, WHITE, f"发出闭爪命令前 {-m['alarm']} 毫秒确认接触", 6, 1)

    txt(0, n, 46, 226, 35, SOFT, "相对接触确认")
    txt(0, n, 46, 403, 35, SOFT, "接下来 100 毫秒")
    txt(0, n, 46, 450, 35, SOFT, "累计接触冲量")
    txt(0, n, 46, 526, 32, WAIT, "等到下一拍", 4, 1)
    txt(0, n, 46, 681, 32, NOW, "立即调整", 4, 1)

    # On the replay, recompute the meter at the new frame time rather than retaining the final value.
    for i, t in enumerate(times):
        stop = n if i == end - 1 else i + 1
        txt(i, stop, 44, 297, 55, WHITE, (f"{t:+d}" if t else "0") + " 毫秒", 4, 1)
        for key, y, c in [("wait", 585, WAIT), ("now", 742, NOW)]:
            value = m[key]["impulse"][min(t // 2, 50) - 1] if t > 0 else 0.0
            txt(i, stop, 44, y, 52, c, f"{value:.3f} N·s", 4, 1)

    inputs = []
    filters = []
    for idx, (key, col, label) in enumerate(
        [
            ("wait", WAIT, f"等 {delay} 毫秒，到下一拍再改"),
            ("now", NOW, "确认接触，立即改当前目标"),
        ]
    ):
        cx = 688 + 676 * idx
        txt(0, n, cx, 153, 39, col, label, 5, 1)
        for first, last in [(0, 150), (150, end - 22)]:

            def at(t, first=first, last=last):
                return next((i for i in range(first, last) if times[i] >= t), last)

            txt(first, at(0), cx, 857, 35, SOFT, "同一起点，按原计划接近", 5)
            txt(
                at(0),
                at(delay),
                cx,
                857,
                38,
                col,
                ("还在执行原目标" if idx == 0 else "削去继续往里顶的分量"),
                5,
                1,
            )
            txt(
                at(delay),
                at(delay + 100),
                cx,
                857,
                36,
                WHITE,
                "两边同时调整下一拍的平移",
                5,
            )
            txt(at(delay + 100), last, cx, 857, 35, SOFT, "后续动作命令相同", 5)
        won = m[key]["win"]
        txt(
            end - 22,
            n,
            cx,
            857,
            43,
            NOW if won else WAIT,
            "稳定进篮" if won else "未进篮",
            5,
            1,
        )
        subdir = folder / key
        subdir.mkdir()
        for j in range(n):
            src = data / key / f"{min(j, end - 1):04d}.jpg"
            assert src.exists()
            (subdir / f"{j:04d}.jpg").symlink_to(src)
        inputs.extend(["-framerate", "25", "-i", f"{key}/%04d.jpg"])
        filters.append(f"[{idx}:v]split=2[s{idx}][w{idx}]")
        x, y = m[key]["xy"][50]
        for tag, cut, side, cx0, cy0 in [
            ("s", "end_frame", 238, x, y - 36),
            ("w", "start_frame", 630, 365, 350),
        ]:
            left, top = [min(704 - side, max(0, p - side // 2)) for p in (cx0, cy0)]
            filters.append(
                f"[{tag}{idx}]trim={cut}=150,setpts=PTS-STARTPTS,crop={side}:{side}:{left}:{top},scale=632:632:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[{tag}{idx}c]"
            )
        filters.append(f"[s{idx}c][w{idx}c]concat=n=2:v=1:a=0[v{idx}]")

    txt(
        0,
        n,
        48,
        928,
        34,
        SOFT,
        "手指连续接触 20 毫秒后确认。两路只在下一拍到来前的处理不同，旋转和夹爪命令相同。",
        4,
    )
    txt(0, n, 1680, 928, 32, SOFT, "示范重放    /    未调用 Qwen", 6)
    (folder / "labels.ass").write_text("".join(events))
    filters += [
        "[v0]pad=1728:972:372:184:color=0x10202D[p0]",
        "[p0][v1]overlay=1048:184:shortest=1,drawbox=x=48:y=888:w=1632:h=2:color=0x374D5B:t=fill,drawbox=x=48:y=351:w=265:h=2:color=0x374D5B:t=fill,ass=labels.ass[vid]",
    ]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-filter_complex_threads",
            "3",
            *inputs,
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
    count = subprocess.check_output(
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
    assert int(count) == n
    print(data.name, n, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("mp4", type=Path)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.mp4.resolve().parent) as temp:
        root = Path(temp)
        entries = []
        for i, stem in enumerate(("02", "12")):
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
