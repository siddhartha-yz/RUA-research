"""Side-by-side rendering of a teacher label or held-out policy comparison."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from touch_movie import HEADER, SOFT, WHITE, stamp

AMBER = "F9BD7C"
MINT = "73DED2"
MUTED = "9FB6C7"


def main(a):
    src = a.images.resolve()
    m = json.loads((src / "meta.json").read_text())
    teacher = m["kind"] == "teacher"
    if teacher:
        assert m["source"] == 1 and m["trial"] == 5 and m["target"] == "butter_1"
        assert m["take"] == 6 and m["inject"] == 2
    events = [
        HEADER.replace("PlayResX: 1728", "PlayResX: 1920").replace(
            "PlayResY: 972", "PlayResY: 1080"
        )
    ]

    def line(a, b, x, y, size, col, txt, align=5, bold=1):
        if a >= b:
            return
        c = col[4:] + col[2:4] + col[:2]
        events.append(
            f"Dialogue: 1,{stamp(a)},{stamp(b)},Main,,0,0,0,,"
            + r"{\an"
            + str(align)
            + rf"\pos({x},{y})\fs{size}\1c&H{c}&\b{bold}"
            + "}"
            + txt
            + "\n"
        )

    timeline = m["times"]
    assert len(timeline) == 201
    seq = []
    start = {}
    for n, time in enumerate(timeline):
        start[time] = len(seq)
        hold = 0
        if teacher and time == 180:
            hold = 24
        if teacher and time == 200:
            hold = 30
        if time == 100 * m["take"]:
            hold = 36
        seq.extend([n] * (1 + hold))
    end = len(seq)
    seq += [200] * 42
    length = len(seq)
    fork = start[m["take"] * 100]
    normal = start[2000]
    title = (
        "缺少黄油移位后的示范，怎么补？"
        if teacher
        else "加练纠偏示范后，动作怎么变了？"
    )
    tag = (
        "训练样本     /     仿真教师使用物体坐标"
        if teacher
        else "留出测试     /     两边都只给模型现场信息"
    )
    line(0, length, 45, 44, 34, MINT, "LIBERO      ·      " + tag, 4)
    line(0, length, 44, 109, 53, WHITE, title, 4)
    line(0, length, 1875, 44, 30, SOFT, "交接后仿真时间     /     10 Hz 控制", 6, 0)
    left = "继续发原示范的命令" if teacher else "原动作头重看现场"
    right = "从手的当前位置重新对准" if teacher else "加入纠偏示范后重看现场"
    line(0, length, 490, 182, 42, AMBER, left)
    line(0, length, 1430, 182, 42, MINT, right)
    for n, i in enumerate(seq):
        if n and seq[n - 1] == i:
            continue
        until = n + 1
        while until < length and seq[until] == i:
            until += 1
        suffix = (
            "定格"
            if until > n + 1
            else ("0.5 倍速" if timeline[i] < 2000 else "1 倍速")
        )
        line(
            n,
            until,
            1872,
            109,
            43,
            WHITE,
            f"{suffix}       {timeline[i] / 1000:.2f} 秒",
            6,
        )
    if teacher:
        line(
            0, start[200], 960, 956, 42, WHITE, "模型先按黄油原来的位置伸手，前两步一样"
        )
        line(
            start[200],
            fork,
            960,
            956,
            42,
            WHITE,
            "黄油被挪动 30 毫米，手继续按原计划走",
        )
        line(
            fork,
            fork + 37,
            960,
            956,
            42,
            MINT,
            f"{m['event']} 毫秒确认接触，{m['take'] * 100} 毫秒从同一状态试两种后续动作",
        )
        line(
            fork + 37,
            normal,
            960,
            956,
            42,
            WHITE,
            "看右侧夹爪，先抬起，移到黄油上方，再落下合爪",
        )
        line(
            normal,
            end - 14,
            960,
            956,
            42,
            WHITE,
            "仿真器继续执行，检查能否抓起、搬运、松手并稳定放好",
        )
        line(
            0,
            length,
            960,
            1032,
            33,
            SOFT,
            "右侧用来生成训练标签。部署时撤掉这个能读取真坐标的程序。",
            5,
            0,
        )
    else:
        line(0, fork, 960, 956, 42, WHITE, "两边执行相同的初始动作，物体在发令前已移位")
        line(
            fork,
            fork + 37,
            960,
            956,
            42,
            MINT,
            f"{m['event']} 毫秒确认接触，{m['take'] * 100} 毫秒同时重看现场",
        )
        line(
            fork + 37,
            normal,
            960,
            956,
            42,
            WHITE,
            "两边接收相同的画面、指令和手部状态，分别预测剩余动作",
        )
        line(
            normal,
            end - 14,
            960,
            956,
            42,
            WHITE,
            "两边每秒根据各自的现场继续预测，仿真等待推理",
        )
        line(
            0,
            length,
            960,
            1032,
            33,
            SOFT,
            f"Qwen4-35B-A3B-FP8     /     留出起点 {m['source']:02d}     /     扰动 {m['trial']}     /     未提供物体坐标",
            5,
            0,
        )
    for j, v in enumerate(m["results"]):
        okay = v["first"] and v["second"]
        caption = ("稳定进篮" if okay else "未稳定放对") if v["lift"] else "没有抓起"
        line(
            end - 14,
            length,
            490 + j * 940,
            956,
            41,
            MINT if okay else AMBER,
            caption + f"    ·    最高升高 {v['peak']:.0f} 毫米",
        )
    with tempfile.TemporaryDirectory(dir=a.movie.resolve().parent) as folder:
        root = Path(folder)
        (root / "labels.ass").write_text("".join(events))
        inputs = []
        filters = []
        for k in range(2):
            (root / str(k)).mkdir()
            for n, i in enumerate(seq):
                img = src / str(k) / f"{i:04d}.jpg"
                assert img.is_file()
                (root / str(k) / f"{n:04d}.jpg").symlink_to(img)
            inputs += ["-framerate", "25", "-i", str(k) + "/%04d.jpg"]
            filters.append(
                f"[{k}:v]crop=920:680:0:134,scale=920:680:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1[v{k}]"
            )
        filters.extend(
            [
                "[v0]pad=1920:1080:30:224:color=0x101F2E[p]",
                "[p][v1]overlay=970:224:shortest=1,ass=labels.ass[vid]",
            ]
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-filter_complex_threads",
                "3",
                *inputs,
                "-filter_complex",
                ";".join(filters),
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
                str(length),
                "-movflags",
                "+faststart",
                str(a.movie.resolve()),
            ],
            cwd=root,
            check=True,
        )
        print(length, length / 25.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("movie", type=Path)
    main(p.parse_args())
