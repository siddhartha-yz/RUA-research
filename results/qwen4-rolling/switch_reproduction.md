# 改令与滚动候选实验怎样复算

[结果解释](switch.md) · [最初方案](switch_probe_protocol.md) · [看到结果后的检查](switch_checks_protocol.md) · [发现重复输入差异后的方案](switch_repeat_protocol.md)

## 只核对公开分数

在本目录运行以下命令。需要 Python 和 NumPy，实测使用 3.12 和 2.5.5。请保留 Python 断言。

```bash
OPENBLAS_NUM_THREADS=1 python switch_release.py
```

程序读取 [匿名统计量](switch_moments.json.gz)，重新进行 5,000 次配对重采样，核对 [归档交叉](switch_archived.json)、[串行交叉](switch_serial.json)、[共同起点](switch_shared.json) 中的 shared 部分，以及 [共同起点配对差](switch_differences.json)。数据不含文本、图像、模型向量、坐标、命令、文件名或会话标识。不能从这些汇总验证请求、动作标签或机器人轨迹。冷启动整段分数、交换候选分量和一拍干预只能查看汇总或重跑。

压缩 JSON 分 archived、serial、shared。每组的 pairs 为各匿名示范来源的样本数。sums 的轴为短窗和全程、训练种子、七维及平移、1 至 10 次及自始使用目标、示范来源、六个统计量。依次保存 D·Δ、Δ·Δ、D·d、d·d、D·D、(D−d)·(D−d)，对每个样本先在四份噪声上平均，再对同来源求和。byseed 和 pooled 是各自的配对胜数，后者先合并种子再取符号。报告的 rows、columns 标出行列含义，置信区间只反映示范来源变化。

## 重跑模型

先依 [原复算说明](REPRODUCE.md) 生成 prepared、changed、embeddings、alternatives、train_tail、pack 和 tail。用同一份冻结 Qwen4-35B-A3B-FP8 和原版 2,000 步动作头。切勿覆盖以前的特征目录。本例假定脚本和上述目录均在当前目录。设好模型路径、GPU 和临时随机本地服务凭据，按原说明在独立终端启动单卡、TP 1、无前缀缓存、无图像缓存的服务。

```bash
Q4_NO_IMAGE_CACHE=1 Q4_COMPACT_TRANSPORT=1 Q4_HEADLESS_GRAPH_TEST=1 Q4_PNG_FILTER_ZERO=1 bash serve.sh breakable
```

客户端使用同一服务、同一私有凭据。单个客户端先串行发送 378 × 3 条，再以 4 线程发 96 × 2 条。在原来 759 对直接改令中只重编码留出的 248 对，每对 3 条。下面的筛选只控制哪些观测送去编码，标签不进入模型。

```bash
set -eu
mkdir switch-run
mkdir switch-run/clean
export Q4_COMPACT_TRANSPORT=1 Q4_PNG_FILTER_ZERO=1
C="$PWD/switch-run/clean"
python switch_reencode.py --model "$Q4" --out "$C/serial"
python switch_reencode.py --model "$Q4" --out "$C/concurrent" --concurrent-check
python - <<'PY'
from pathlib import Path
import json
import numpy as np
from selection import split
dest = Path("switch-run/partial")
count = 0
for src in sorted(Path("prepared").glob("train-*/observations/inputs.json")):
    out = dest / src.relative_to("prepared")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in json.loads(src.read_text()):
        name = item["id"]
        with np.load(src.parent.parent / "targets" / (name + ".npz"), allow_pickle=False) as z:
            group = split(str(z["task"]), int(z["demo"]))
        if group not in ("test", "novel"):
            continue
        rows.append(item)
        for tag in ("prior", "current"):
            image = name + "_" + tag + ".png"
            (out.parent / image).symlink_to((src.parent / image).resolve())
    out.write_text(json.dumps(rows))
    count += len(rows)
assert count == 248
PY
python encode.py --model "$Q4" --jobs 1 --data switch-run/partial --dest "$C/direct"
ln -s "$PWD/changed" "$C/changed"
ln -s "$PWD/prepared" "$C/prepared"
ln -s serial "$C/alternatives"
ln -s direct "$C/embeddings"
python switch_repeat.py --session . --clean "$C" > switch-run/switch_repeat.json
```

实测 2,070 次请求在一张报告 49,140 MiB 的 RTX 4090 上完成。SGLang 1.0.0，Torch 2.14.1+cu130，Transformers 5.26.0，FP8 主干，单次请求保留 9 × 2,048 个数，落盘为 FP16。三轮发送及落盘分别约 104.2、11.2、70.3 秒，不含服务启动、权重装载及各客户端初始化。四线程是独立诊断，不能假定每批为四条。这里只用同一进程复查特征，时间没有包括机器人和仿真器。

动作头重放单独使用 RTX 5070 Ti Laptop GPU、Torch 2.14.0+cu132，矩阵乘禁用 TF32，未重训模型。使用 20261219、20261220、20261221 三个训练种子和 18031、62193、72247、91214 四个 CUDA 采样种子。每种条件都有相同数量的计算，未使用仿真成功标记。不同软件或硬件可能改变浮点结果。这里只需要出现在 [原训练流程](tail_train.py)中的 last.pt。

```bash
export OPENBLAS_NUM_THREADS=1
C="$PWD/switch-run/clean"
for mode in archived serial; do
  f=.
  if [ "$mode" = serial ]; then f="$C"; fi
  python switch_probe.py --features "$f" --train train_tail --out "switch-run/$mode.npz"
  python switch_summary.py --input "switch-run/$mode.npz" --out "switch-run/switch_$mode.json"
  python switch_checks.py --session "$f" --full . --summary "switch-run/switch_$mode.json" --out "switch-run/switch_checks_$mode.json"
done
python switch_shared.py --session . --clean "$C" --train train_tail --out switch-run/switch_shared.json --moments switch-run/shared.npz
python switch_release.py --folder switch-run --pack switch-run/archived.npz switch-run/serial.npz switch-run/shared.npz
```

[switch_probe.py](switch_probe.py) 用真实 `Expert.step` 更新，并绕过 step 另用前向速度和显式移位核对抽取的路径。相同条件应完全相等，全部 19 次都换成目标条件也应回到参考输出。[switch_checks.py](switch_checks.py) 从前九次历史开始另建四条路径，核对第十次与主分析吻合。它报告的第 1、20、40 次仍各自有 9 次历史，故第 1 次和主表的 m=1 有不同的前缀长度。追加检查中的符号比例使用模型控制输出最后一维的正负，没有检查实际手指接触。暂未对原训练缓存重新编码，输入批处理依赖的影响仍可能存在。
