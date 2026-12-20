# 如何核对第一秒的伸手实验

[读结果](location_check.md) · [两篇论文](location_transfer.md) · [最初六组](location_plan.md) · [随后三组遮挡](location_followup.md) · [最后四组定位](location_unmarked.md)

## 直接复算

在此目录中，用 Python 3.11 以上和 NumPy 即可。无需显卡、仿真器、模型权重或登录。

```bash
python location_score.py --check location_results.json
python location_score.py > my_results.json
```

[匿名记录](location_rows.json.gz)可用 Python 的 gzip 和 json 直接读。表中每个样本是一对「要拿不同的东西，都放到同一个篮子里」的要求。64 对里有 16 对来自训练来源，物理检查后只实际加训 14 对。48 对来自 22 个留出来源。评测过程中反复查看了这批留出结果，用于排查机制，不能替代新数据的独立验证。

- `config` 记录种子、硬件和样本顺序。`training` 记录前九组的归一化参数、训练损失与随机数状态摘要。最后四组复用已经训练好的动作头，没有另训运动端。
- `rows[*].tag` 的下划线前是来源编号，后面是该来源里配成一对的两条要求的组合编号。`train` 标识来自训练划分，`used` 标识实际参与本次加训。不能将被排除的两对加入留出数据。
- `dxy` 是原位两件物体相对模型所见手位的水平偏移，单位毫米。`reset_minus_feature` 是复原物理状态时手位与模型输入手位的水平差，最大约 0.048 毫米。`demo_mm` 是原位重放两种示范时手的水平位移。
- `move_mm` 记录实际执行后的手部位移。轴依次为 13 种输入、3 个训练种子、4 次噪声采样、2 种摆法、2 条要求、2 个水平坐标。方法顺序见 `modes`。共 39,936 段模拟，含重复训练场景。统计单位始终是样本对或来源。
- `estimate` 和 `weak` 保存各自估计的偏移、交叉验证的折内数值和最终选择。48 对乘两种摆法、两条要求，得到 192 次定位查询。图像和请求之间有重复。
- `both_gt0_10_50` 是分别要求两种摆法有向间距都严格大于 0、10、50 毫米的对数。`by_seed_gt10` 对每个训练种子单算，每个只平均其四次采样。`per_trial_both_gt10_fraction` 先在各次采样上判再平均，口径不同。
- `mean_distance_closed_mm` 是每次仿真单独算距离缩短再平均。`posthoc` 开头的补充指标在看过数据后添加，用每种情况的平均终点判方向和距离。目标位置取伸手开始时的水平位置。
- 差值区间用种子 20261220 对留出的 22 个来源有放回抽样 10,000 次，每次带上被抽到的来源中所有物品对，按对数加权。报告 2.5% 和 97.5% 分位数。它们只反映按来源重采样的变化，未作多重比较校正，也无法覆盖新的训练任务和环境。

## 重新训练和物理回放

从头运行还需要受原许可约束的 LIBERO-OmniDuplex 数据、Qwen4 权重和前一轮中间文件。公开记录可以重算结果，不包括原始数据、仿真存档或权重。先按[前一阶段步骤](coverage_reproduce.md)完成 repair、swap 和 balance。模型端实际使用 PyTorch 2.14.0+cu132 和 RTX 5070 Ti Laptop GPU 处理已存下的 Qwen4-35B-A3B-FP8 向量。物理回放使用 LIBERO、robosuite 1.4.1 和 MuJoCo 3.8.1，不开渲染。没有用小语言模型代替 Qwen4。

令 `C` 为前一轮数据目录，`L` 为新输出目录，`LP` 为 LIBERO 环境的 Python 路径。以下用单机目录结构演示。实际计算和回放分开进行，传输时只需要命令和仿真起点等数据。若多进程运行，`location_replay.py` 的 `--worker` 从 0 起，到 `--count` 减 1。

```bash
export C L LP
python location_train.py --root "$C" --out "$L"
python location_train.py --root "$C" --out "$L/followup" --followup
python location_predict.py --root "$C" --work "$L"
python location_predict.py --root "$C" --work "$L" --weak
python - <<'PY'
import json,os
from pathlib import Path
from coverage_swap import records
c,l = Path(os.environ['C']),Path(os.environ['L'])
(l/'cue_order.json').write_text(json.dumps(records(c)))
PY
ln -s "$C/swap" "$L/swap"
ln -s "$C/before_turn" "$L/before_turn"
for folder in followup estimated weak; do
    for file in "$L/$folder"/*.npz; do ln -s "$file" "$L/"; done
done
"$LP" location_replay.py --root "$L"
"$LP" location_replay.py --root "$L" --modes xy_hide_hand xy_hide_context xy_hide_both
"$LP" location_replay.py --root "$L" --modes estimate_both estimate_only weak_both weak_only
python location_collect.py --root "$C" --work "$L" --followup --estimated --output "$L/rows.json.gz"
python location_score.py --data "$L/rows.json.gz" > "$L/results.json"
```

以上命令要求 `C`、`L` 为绝对路径，新训练目录事先不存在。前六组加上三组输入遮挡，共 27 份动作头。所有组都有相同的 1,163,687 个原动作头参数和额外 1,600 个位置支路参数。比较时以本轮统一重训的无位置组为准。即使额外输入为零，新计算路径重训得到的命令也没有与[之前单独的 14 对实验](coverage_balance.py)逐位相同。两种无位置组的命令最大绝对差分别为 0.068 和 0.168，方向符号都通过的计数仍为各 12 对。

### 估计器如何选

先按训练折将最后一个提示向量和八个区域拼成的视觉向量分别去中心，各自的内积除以该折原型向量去中心后的平均平方长度，得到两个相似度。分别试两者之和，以及和再加乘积。通过核岭回归拟合桌面世界坐标，对每个训练来源依次整组留出，平均七次定位误差选取正则系数和核。这一步从不读取最终评测来源的物体位置。第二版固定使用带乘积的核及网格内最弱正则项。每种方法的动作头都只练过正确坐标，位置估计有误时也未替模型纠正。

### 重建两段视频

在配置好 EGL 的仿真环境运行第一行，成片用 Node 22、@napi-rs/canvas 0.1.100、Noto Sans CJK SC 和 FFmpeg。

```bash
"$LP" location_film.py --root "$L" --out "$L/film"
node location_movie.cjs "$L/film" "$L/qwen4-location-check.mp4" "$L/first.jpg" "$L/results.json"
node location_movie.cjs "$L/film" "$L/qwen4-where-to-reach.mp4" "$L/second.jpg" "$L/results.json" --position
```

字幕中的具体读数针对本次存档。更换模型或种子后要重新核对字幕。录像每 20 毫秒取一个真实仿真状态，以 25 帧每秒播放，开头结尾有停留。渲染时重新执行命令并核对手部终点。用于俯视轨迹的手部位置与控制器每 100 毫秒保存的位置在此次重放中相差不超过 0.6 毫米。没有在仿真途中执行文本解码。
