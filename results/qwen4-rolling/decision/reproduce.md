# 怎样核对这些结果

[回到实验](README.md) · [社区资料](community.md) · [Ora 源码和实测记录](ora.md) · [相关工作](field.md)

## 只用公开数字复算

在本目录运行。统计脚本只用 Python 和 NumPy，实测为 Python 3.12.14、NumPy 2.5.5。不要用 `python -O`，脚本用断言核对记录。只有重新跑图文推理、物理仿真或训练才需要专用环境。

```bash
set -euo pipefail
umask 077
scratch=$(mktemp -d)
python result_tables.py
python match_score.py
python time_view.py results "$scratch/clock.html"
cmp clock.html "$scratch/clock.html"
python audit_view.py results "$scratch/ora.html"
cmp audit.html "$scratch/ora.html"
```

- [第一份程序](result_tables.py)重算第一秒方向、对照图、语言选择、运动控制和交换决定。输出须与 [metrics.json](results/metrics.json) 中相应字段完全相符。[第二份程序](match_score.py)把两次生成按题目和原始调度配回去，检查收到结果所需的拍数、开始使用的时刻、控制时长及终点。[matched.json](results/matched.json)中 `source` 是原始实测的时机，`difference` 是两份连续命令第一次逐元素不一致的拍号，0 起算。`by_question` 对每道题把两次早做是否成功减去晚做是否成功，再统计净增的分布。
- `results/*.json.gz` 直接用 `json.load(gzip.open(path,"rt"))` 读取。`frozen` 是第一秒的模拟位移与选择。`checks` 保存灰图和重复核对。`choices` 存五位置的读出与开发集训练曲线。`orders` 存三档推理的结果和长度。[training.json](results/training.json)是训练记录摘录，含定位器各步指标、运动样本筛选、三组种子、商品高度及最后一层数值核查。训练统计不靠成功数倒推。
- 其他压缩文件是全程实验。每行一个控制过程，`i` 为起点，`events` 为语言调用，`actions` 为执行段，`rhythm` 为命令到达的毫秒数。`at`、`observed`、`required`、`used` 分别是发起、收到、允许执行、实际使用的控制拍。`prompt` 在订单记录中只存输入长度。`matched` 前两项标有 `replayed`，其耗时来自原记录。`audit` 是第二次仿真逐步核验的摘要。`causal_paths.json` 记录替换前后的路径误差。
- [时间图表程序](time_view.py)用每局的稳定时刻、第二次判断时使用的帧号、[对照摘要](results/paired_views.json)和 `lift_mm.json.gz` 重建曲线。后者每组 141 个数，是改令时和后续 140 拍的新目标高度减去初始值，单位毫米。图中每拍按仿真时间间隔 0.1 秒定位。稳定时间另取实际墙钟与仿真时刻较晚者。[timing.json](results/timing.json)里的分位数列表依次是中位数、P95、P99、最大值，使用 NumPy 线性插值，小样本高分位尤其不稳定。
- 公开文件能核对计数、选择、配对和摘要内部的一致性。要独立验证图片相同、动作重放、奖励判据和所有轨迹细节，需要从下面的原始资料重新运行。没有上传模型权重、原始示范、隐藏向量或模型思考文本。

## 回到外部来源复算

需要联网和 curl。程序会缓存公开网页，重用工作目录会跳过已有文件。对比新的快照时请换空目录。

```bash
python ora_check.py "$scratch/ora" "$scratch/ora_audit.json" --fetch
python external_check.py "$scratch/site" "$scratch/external_audit.json" --fetch --per-run
python audit_view.py "$scratch" "$scratch/fresh.html"
```

[Ora 脚本](ora_check.py)下载项目页图表数据和 37 份公开演示日志，排除一份仿真记录。[外部评估脚本](external_check.py)读取 RoboColosseum 的匿名对照和榜单，以及 Robocurve 的公开总表。`--per-run` 还会请求 120 个单次运行页。程序只抽取数字与回查所需的标识。[可交互图表](audit.html)还会核对[反馈表](community.md)中 30 个不同编号与原始得分，按对手重算满分分布。比较 [Ora 快照](results/ora_audit.json)中的来源校验值及 [第三方快照](results/external_audit.json) 中的来源版本，在线内容和过滤口径可能改变。单条评语归纳需要回原页面阅读。

## 从头训练和执行

以下命令按一台机器、不同环境、单进程串行列出。实际训练与服务分开，部分不计时任务用了并行分片。计时控制没有把不同样本并在一起。调度、设备、数值和相机渲染会改变结果。下列重跑命令供复核，本次没有另外从空环境重训整套系统。

- 先按[第一阶段](../REPRODUCE.md)、[换物实验](../coverage_reproduce.md)与[上一轮定位实验](../location_reproduce.md)准备目录。沿用绝对路径 `I`、`C`、`SHARDS`、`Q4`、`LP`。`I` 有 prepared 和 changed，`C` 有 input、origins、locations.json、names_in、place_in、pictures、before_turn、swap 和 location_v1。`SHARDS` 放 [LIBERO-OmniDuplex](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949/demonstrations/shards) 的 train-00006 至 00011。`LP` 是仿真环境的 Python 可执行文件。需要同仓库的 [pairs.py](https://github.com/siddhartha-yz/RUA-research/blob/e7258881f2db1bfffdb44f219d6896031c77ee3a/results/omniduplex-audit/pairs.py)。
- 仿真使用 LIBERO、robosuite 1.4.1、MuJoCo 3.8.1、NumPy 1.26.4、PyTorch 2.7.0+cu128 和 EGL。另需 Pillow、h5py、requests 等。`python` 用于训练和模型服务。Qwen 端使用 SGLang 1.0.0、PyTorch 2.14.1+cu130、Transformers 5.26.0、safetensors 与能读取 Qwen4 的处理器。每个推理服务单卡，设备报告为 **RTX 4090，49,140 MiB**，不能直接套到 24 GB 版本。脚本依赖该版 Qwen4 具体类和词表。
- 设置 `CUDA_VISIBLE_DEVICES` 为一块空闲卡，`Q4_DECISION_PORT` 为未占用的本机端口，`Q4` 指向可信的 Qwen4-35B-A3B-FP8 目录。各终端共享同一组环境变量。下文 `W` 是新建的私有目录，不向 git 添加其中的内容。

### 一　训练定位和执行部分

```bash
set -euo pipefail
umask 077
export W=$(mktemp -d)
export PYTHONPATH="$PWD:$PWD/..:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
# 组合前期产物，不修改原有目录
mkdir "$W/raw"
for k in input origins locations.json names_in place_in pictures before_turn swap location_v1; do
    ln -s "$C/$k" "$W/raw/$k"
done
ln -s "$C/location_v1/cue_order.json" "$W/raw/cue_order.json"
base="$W/raw"
python fork_frames.py "$I" "$base" "$SHARDS" "$base" --collect
python prepare_motor.py "$I" "$base" "$base/trajectories" "$W/motor"
for i in {0..9}; do
    "$LP" random_scenes.py "$base" "$W/data" "$i"
done
python locate.py "$W/data" "$W/detector"
python heights.py "$W/data" "$W/height.json"
python servo.py "$W/motor/samples.npz" "$W/height.json" "$W/servo1"
camera="$W/detector/locator.pt"
control=("$base" "$W/motor/history" "$W/servo1" "$camera")
```

[取出原始轨迹](fork_frames.py)时校验分片摘要，恢复改口时刻。训练与评测按任务和演示号分开。每件商品的高度取训练照片的三维标签中位数。位置来自预测，真实坐标只用于标注、场景构建和验收。移动策略的三个种子为 20261219、20261220、20261221。定位器按开发集选检查点。整套系统在设计上用过这些测试场景，不当作盲测。

### 二　只看第一秒和普通改令

先在单独终端导出 `Q4_DECISION_WORK=$(mktemp -d)` 并让其他终端使用这个路径。运行 `Q4_FAST_DECODE=0 bash serve.sh`。服务只监听本机，目录内新生成的访问密钥不对外分享。关闭前缀复用、图片缓存与计算图，使用单条串行前向提取指定位置。待模型就绪后，另开终端运行 `python task_api.py`，供闭环程序请求。仿真环境不必安装 SGLang。

```bash
python evaluate.py "$base" "$W/frozen.jsonl" spoken negative ordinal spatial progress switch keep stop beside
python evaluate.py "$base" "$W/gray.jsonl" spoken spatial --gray
python repeat.py "$base" "$W/repeat.jsonl"
python picture_bank.py "$base" "$camera" "$W/data" "$W/pictures"
python reach_bank.py "$base" "$W/pictures" --generate "$C/location_v1/followup"
"$LP" reach_bank.py "$base" "$W/pictures"
"$LP" reach_check.py "$base" "$W/pictures" "$W/frozen.jsonl"
python reach_score.py "$base" "$W/pictures" "$W/frozen.jsonl" "$W/frozen"
seeds=(--seeds 20261219 20261220 20261221)
"$LP" closed.py "${control[@]}" "$W/train_frozen1" --train
"$LP" closed.py "${control[@]}" "$W/frozen_held" "${seeds[@]}"
"$LP" closed.py "${control[@]}" "$W/clock_frozen" --clock
"$LP" closed.py "${control[@]}" "$W/butter_frozen" --study butter "${seeds[@]}"
"$LP" closed.py "${control[@]}" "$W/exchange_frozen" --study transfer "${seeds[@]}" \
    --donor "$W/butter_frozen" --reference "$W/frozen_held"
python causal_paths.py "$W"
```

只有加 `--clock` 的组才按墙钟继续运行。第一秒表用已训练的短程动作模型，在同一个状态对所有可能的目标预先产生运动并回放。全程控制则每次使用当时的新图像和手部状态。

### 三　读出五个决定位置

继续用上一步的模型服务。训练前缀固定，缓存五处上游张量，用实际权重重算尾层。两个版本各自在开发集上以阶段加目标正确率选择。把适配权重放回同一服务，在完整前向中重测。训练端重算与部署内核有数值差，开发集前 16 条共 80 个位置上，两个适配版本的候选最高分词各有 78 个一致。最终结果按部署端计。

```bash
"$LP" finish_frames.py "$base" "$W/train_frozen1" "$W/finish"
for g in raw map; do
    extra=()
    dest="$W/adapter1"
    if [[ "$g" == map ]]; then
        extra=(--table "$camera")
        dest="$W/adapter_map1"
    fi
    cache=(python cache_slots.py "$base" "$W/data")
    md="$W/metadata/$g"
    "${cache[@]}" "${md}train" train "${extra[@]}" --finish "$W/finish" --details
    "${cache[@]}" "${md}dev" dev "${extra[@]}" --details
    python tail_lora.py "${md}train" "${md}dev" "$dest"
    cp "$dest/best.safetensors" "$Q4_DECISION_WORK/$g.safetensors"
    "${cache[@]}" "${md}check" dev "${extra[@]}" --details --adapter "$g"
    python tail_lora.py "${md}train" "${md}check" "$dest" --compare "$dest/best.safetensors"
    "${cache[@]}" "$W/${g}plain" test "${extra[@]}" --plain
    "${cache[@]}" "$W/${g}base" test "${extra[@]}"
    "${cache[@]}" "$W/${g}adapt" test "${extra[@]}" --adapter "$g"
    "${cache[@]}" "$W/${g}prior" prior "${extra[@]}" --adapter "$g"
done
```

### 四　订单推理，配对互换与重放

结束第二步的模型服务和 `task_api.py`。重新生成私有的 `Q4_DECISION_WORK`，启用 `Q4_FAST_DECODE=1 bash serve.sh`，载入原生模型和解码 CUDA 图。另一个终端用 `python actor.py` 接闭环请求。此处不加载前一阶段的适配。所有闭环组都从已夹住第一件物品、改令完整可用开始。

```bash
"$LP" order_images.py "$base" "$W/frozen_held" "$W/orderimg"
python reason_eval.py "$base" "$W/orderimg" "$W/orders.jsonl"
"$LP" closed.py "${control[@]}" "$W/orders_first" --clock --study orders
"$LP" match_live.py "${control[@]}" "$W/orders_first" "$W/matched"
for name in frozen_held clock_frozen butter_frozen exchange_frozen orders_first matched; do
    "$LP" audit_replay.py "$base" "$W/$name" "$W/audit_$name"
    if [[ "$name" != matched ]]; then
        python closed_score.py "$W/$name" "$W/$name" --audit "$W/audit_$name"
    fi
done
python match_score.py "$W" --pack "$W"
python result_tables.py "$W" --pack
python time_view.py "$W" "$W/clock.html" --extract "$base" "$W"
```

最后三个命令只用于从私有运行目录生成新的数值包，不能指向本仓库 `results` 目录。若模型第一次没有选择放回、生成跨过终点、先前训练轨迹发生变化或环境产生差异，部分针对原始记录的断言会停下。先检查对应失败，不能删掉该次后再声称样本相同。

### 五　重绘录像

使用 Node.js、`@napi-rs/canvas`、FFmpeg 与中文字体。三段成片见[发布页](https://github.com/siddhartha-yz/RUA-research/releases/tag/qwen4-explicit-decisions-2026-12-20)。展示的是仿真控制轨迹，已挑选说明具体问题的案例。第一秒片按十拍逐步取图，全程片由控制命令在原物理环境重放，按每秒 25 帧重新渲染。图中的时钟来自运行记录。

```bash
"$LP" witness_film.py "$base" "$W/pictures" "$W/witness"
node witness.cjs "$W/witness" "$W/qwen4-who-chooses.mp4" "$W/frozen.json"
"$LP" reel.py "$base" "$W/orders_first" "$W/orders_reel" --ids 24 \
    --labels short120 serial120 overlap120 short121 serial121 overlap121 overlap000
node orders_movie.cjs "$W/orders_reel" "$W/qwen4-reason-while-moving.mp4" "$W/orders_first.json.gz"
```

换物对照片还需要[之前直接用动作头的配对运行](../grip_reproduce.md)重放所得的 `011.npz`、`030.npz`，其中 `motion` 含每个控制周期内五次取样的仿真状态。令 `OLDER` 指向该目录。

```bash
"$LP" reel.py "$base" "$W/clock_frozen" "$W/reel1" --ids 11 30 --old "$OLDER"
node reel_movie.cjs "$W/reel1" "$W/qwen4-switch-clock.mp4" "$W/clock_frozen.json"
```
