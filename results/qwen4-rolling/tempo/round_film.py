"""Four annotated excerpts from prior, verified 20 Hz frame sequences.
Needs original cinema frames and trial logs. Does not run any policy or simulation.
"""

import argparse
from pathlib import Path

import pro_film
import pulse_fast_film
import reveal_test_film
import site_film
from film import assemble

PARTS = (
    (pulse_fast_film.panel, 0, 440, "时间    /    推理过程中插入五组双相机画面"),
    (reveal_test_film.scene, 0, 351, "语言    /    固定指令、图像和前四秒动作"),
    (pro_film.panel, 0, 394, "组合    /    同一只手学过五种取放，没练过这一种"),
    (site_film.panel, 2, 394, "反例    /    家具换位后的失败与成功"),
)


def segment(root, index):
    make, choice, count, label = PARTS[index]
    clip = make(root, choice)
    assert clip.length == count and clip.n == 3
    assert r"\pos(46,42)" in clip.ass[1]
    clip.ass[1] = (
        clip.ass[1].split("}", 1)[0]
        + "}"
        + f"Qwen4     {index + 1:02d} / 04     ·     {label}\n"
    )
    if index == 1:
        target = "选取三组实测轨迹，按 20 Hz 重放。第二秒才公布地点，第四秒统一交付最终决定，不测模型速度。"
        assert sum(target in row for row in clip.ass) == 1
        clip.ass = [
            row.replace(
                target,
                "这段是干预回放。第二秒才公布地点，第四秒统一交付决定，包括后来才算出的答案。不计实时成绩。",
            )
            for row in clip.ass
        ]
    if index == 3:
        target = "按成败挑选三个例子。五道题合计 100 次，看图更新位置的 Qwen4 和 Ora 各做成 44 次，π0.5 做成 17 次。"
        assert sum(target in row for row in clip.ass) == 1
        clip.ass = [
            row.replace(
                target,
                "本片按结果选例。换布局五题共 100 次，Qwen4 和 Ora 语言端各做成 44 次，π0.5 做成 17 次。",
            )
            for row in clip.ass
        ]
    print(index + 1, count, clip.paths, flush=True)
    return clip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assemble(a.root, a.output, [lambda root, i=i: segment(root, i) for i in range(4)])
