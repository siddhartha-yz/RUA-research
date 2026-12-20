"""Compose matched replays. Grey commands were shared, coloured commands were kept or recomputed."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from touch_movie import HEADER, SOFT, WHITE, stamp

OLD = "F9BC7E"
NEW = "79DECC"
MUTED = "A1B6C4"
NAMES = {
    "butter_1": "黄油",
    "cream_cheese_1": "奶油奶酪",
    "tomato_sauce_1": "番茄酱罐",
    "ketchup_1": "番茄酱瓶",
    "alphabet_soup_1": "字母汤罐",
}


def compose(src, temp, idx, total):
    m = json.loads((src / "meta.json").read_text())
    row = m["row"]
    timing = m.get("clock")
    new_arm = "late2" if timing else "fresh"
    t = timing["first"] if timing else row["fresh"]["t"]
    if timing:
        assert timing["match"] == new_arm and t == timing["submit"] + 2
    event = row["trigger"]
    assert 0 <= event <= t * 100 and len(m["times"]) == 226
    split = 10 * t
    pause = 40
    seq = list(range(split)) + [split] * pause + list(range(split, 226))
    end = len(seq)
    seq += [225] * 38
    n = len(seq)
    zoom_end = 100 + pause
    events = [
        HEADER.replace("PlayResX: 1728", "PlayResX: 1920").replace(
            "PlayResY: 972", "PlayResY: 1080"
        )
    ]

    def label(a, b, x, y, size, col, words, align=4, bold=0, layer=3):
        if a >= b:
            return
        c = col[4:] + col[2:4] + col[:2]
        events.append(
            f"Dialogue: {layer},{stamp(a)},{stamp(b)},Main,,0,0,0,,"
            + r"{\an"
            + str(align)
            + rf"\pos({x},{y})\fs{size}\1c&H{c}&\b{bold}"
            + "}"
            + words
            + "\n"
        )

    def rect(a, b, x, y, w, h, col):
        label(
            a,
            b,
            x,
            y,
            20,
            col,
            r"{\p1}" + f"m 0 0 l {w} 0 {w} {h} 0 {h}" + r"{\p0}",
            7,
            layer=0,
        )

    name = NAMES[m["target"]]
    mm = 15 if row["trial"] < 4 else 30
    chapter = f"{idx + 1:02d} / {total:02d}     " if total > 1 else ""
    label(
        0,
        n,
        50,
        41,
        34,
        NEW,
        chapter + "LIBERO     ·     Qwen4-35B-A3B-FP8    +    动作头",
        4,
        1,
    )
    question = "边执行边重算能赶上几步？" if timing else "提前接触后要不要重算？"
    label(0, n, 50, 103, 53, WHITE, f"{name}偏移 {mm} 毫米，{question}", 4, 1)
    mode = (
        "右侧首秒按墙钟发令    /    后五秒仿真等待推理"
        if timing
        else "仿真等待推理    /    交接后动作全部由模型预测"
    )
    label(0, n, 1868, 42, 32, SOFT, mode, 6)
    label(0, split, 1868, 103, 38, WHITE, "第一秒特写     0.25 倍速", 6, 1)
    label(
        split,
        split + pause,
        1868,
        103,
        38,
        NEW,
        "定格    ·    发出第一条新命令"
        if timing
        else "定格    ·    从同一个现场分成两路",
        6,
        1,
    )
    label(
        split + pause, zoom_end, 1868, 103, 38, WHITE, "第一秒特写     0.25 倍速", 6, 1
    )
    label(zoom_end, end, 1868, 103, 38, WHITE, "继续抓放     1 倍速", 6, 1)
    label(end, n, 1868, 103, 38, WHITE, "最终状态    ·    定格", 6, 1)
    label(0, n, 51, 196, 34, SOFT, "交接后仿真时间")
    for k, f in enumerate(seq[:end]):
        label(
            k,
            n if k == end - 1 else k + 1,
            48,
            261,
            58,
            WHITE,
            f"{m['times'][f] * 0.001:0.2f} 秒",
            4,
            1,
        )
    rect(0, n, 50, 321, 323, 2, "385062")
    if timing:
        for idx_time, (caption, ms) in enumerate(
            [
                ("提交重算", timing["request_ms"]),
                ("收到完整新预测", timing["ready_ms"]),
                ("发出第一条新命令", timing["sent_ms"][t]),
            ]
        ):
            y = 359 + 96 * idx_time
            label(0, n, 50, y, 32, MUTED, caption)
            label(
                0,
                n,
                49,
                y + 42,
                43,
                NEW if idx_time == 2 else WHITE,
                f"{ms:.0f} 毫秒",
                4,
                1,
            )
    else:
        label(0, n, 50, 385, 34, MUTED, "手指持续接触已确认")
        label(0, n, 49, 441, 47, WHITE, f"{event} 毫秒", 4, 1)
        label(0, n, 50, 516, 34, MUTED, "可替换动作的时刻")
        label(0, n, 49, 572, 47, NEW, f"{t * 100} 毫秒", 4, 1)
    label(0, n, 50, 656, 33, SOFT, "重算时的腕部相机")
    label(
        0,
        n,
        50,
        1020,
        30,
        MUTED,
        f"起点 {row['source']:02d}    /    扰动 {row['trial']}",
    )
    for k, (key, col, title) in enumerate(
        [
            ("keep", OLD, "保留原来的动作块"),
            (
                new_arm,
                NEW,
                f"边执行边重算，替换最后 {10 - t} 步"
                if timing
                else f"重看现场，替换剩余 {10 - t} 步",
            ),
        ]
    ):
        left = 436 + k * 734
        cx = left + 340
        label(0, n, cx, 163, 44, col, title, 5, 1)
        clips = m["grip"][key]
        assert len(clips) == 10
        for j in range(10):
            x = left + 65 * j + 47
            before = "合" if m["grip"]["keep"][j] else "开"
            after = "合" if clips[j] else "开"
            if j < t:
                rect(0, n, x - 28, 886, 56, 58, "253848")
                label(0, n, x, 914, 38, MUTED, before, 5, 1)
                assert before == after
            else:
                rect(0, split, x - 28, 886, 56, 58, "253848")
                rect(split, n, x - 28, 886, 56, 58, ("49362D" if k == 0 else "153F42"))
                label(0, split, x, 914, 38, MUTED, before, 5, 1)
                label(split, n, x, 914, 38, col, after, 5, 1)
            a = j * 10 + (pause if j > t else 0)
            b = (j + 1) * 10 + (pause if j >= t else 0)
            rect(a, b, x - 28, 946, 56, 5, WHITE)
        same = timing["submit"] * 10 if timing and k else split
        label(0, same, cx, 999, 37, MUTED, "两边执行同一份预测", 5, 1)
        if timing and k:
            label(same, split, cx, 999, 37, NEW, "重算已提交，继续执行旧动作", 5, 1)
        label(
            split,
            zoom_end,
            cx,
            999,
            36,
            col,
            f"前 {t} 步相同，后 {10 - t} 步"
            + ("沿用原预测" if k == 0 else "由模型重新预测"),
            5,
            1,
        )
        label(
            zoom_end,
            end - 18,
            cx,
            999,
            36,
            WHITE,
            "按自己看到的新画面，每秒重算一块",
            5,
        )
        ok = row[key]["second"] and row[key]["first"]
        subtitle = (
            "完成    ·    指定物品稳定进篮"
            if ok
            else (
                "未完成    ·    曾抓起指定物品"
                if row[key]["lift"]
                else "未完成    ·    未检测到抓起"
            )
        )
        if not ok and row[key].get("snapshot"):
            subtitle = "最后已进篮，未满足末段稳定要求"
        elif not ok and row[key].get("finger"):
            subtitle = "未完成    ·    末帧仍接触夹爪"
        label(end - 18, n, cx, 999, 40, NEW if ok else OLD, subtitle, 5, 1)
    label(
        0,
        n,
        1143,
        1050,
        30,
        SOFT,
        "方格是第一个动作块中计划发出的十条夹爪命令，每格 100 毫秒。实际手指开合有延迟。",
        5,
    )
    (temp / "labels.ass").write_text("".join(events))
    ins = []
    for key in ("keep", new_arm):
        sub = temp / key
        sub.mkdir()
        for j, f in enumerate(seq):
            image = src / key / f"{f:04d}.jpg"
            assert image.exists()
            (sub / f"{j:04d}.jpg").symlink_to(image)
        ins += ["-framerate", "25", "-i", key + "/%04d.jpg"]
    ins += ["-loop", "1", "-framerate", "25", "-i", str(src / "views.png")]
    vf = []
    for i in range(2):
        vf.append(
            f"[{i}:v]crop=684:684:28:28,scale=680:680:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[v{i}]"
        )
    vf.extend(
        [
            "[2:v]crop=200:200:200:0,scale=288:288:flags=lanczos:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[w]",
            "[v0]pad=1920:1080:436:192:color=0x101F2E[p0]",
            "[p0][v1]overlay=1170:192:shortest=1[p1]",
            "[p1][w]overlay=50:694:shortest=1,ass=labels.ass[vid]",
        ]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-filter_complex_threads",
            "3",
            *ins,
            "-filter_complex",
            ";".join(vf),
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
            str(n),
            "part.mp4",
        ],
        cwd=temp,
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
        cwd=temp,
    )
    assert int(count) == n
    print(idx, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("movie", type=Path)
    a = p.parse_args()
    sources = sorted(f.parent.resolve() for f in a.images.glob("*/meta.json"))
    assert len(sources) > 0
    with tempfile.TemporaryDirectory(dir=a.movie.resolve().parent) as temp:
        root = Path(temp)
        entries = []
        for i, src in enumerate(sources):
            d = root / str(i)
            d.mkdir()
            compose(src, d, i, len(sources))
            entries.append(f"file '{i}/part.mp4'\n")
        (root / "parts.txt").write_text("".join(entries))
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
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
                str(a.movie.resolve()),
            ],
            cwd=root,
            check=True,
        )
