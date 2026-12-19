# 复算说明

[换物、示范接管、输入对齐与物品换位](coverage_reproduce.md)有独立的匿名记录。在本目录运行 `python coverage_stats.py --check` 即可复核该轮全部汇总，需 NumPy。[报告](coverage_study.md) · [交互查看](coverage_view.html)

[松手、落点、命令历史与语言监测的完整复算步骤](grip_reproduce.md)包括独立的匿名数值与 HTML 查看器。在当前目录运行 `python grip_stats.py` 即可重算汇总并核对已有数字。

[旧候选、共同起点与输入一致性复查](switch_reproduction.md)另有独立的统计量和运行步骤。

在本目录操作，旁边需要有 [omniduplex-audit/pairs.py](https://github.com/siddhartha-yz/RUA-research/blob/cce683bebb6fa86247e898086a579e6fce5bb224/results/omniduplex-audit/pairs.py)。本地研究目录中也可以使用同级的 `dataset/pairs.py`。统计报告和脚本随仓库发布，原始数据、模型权重、特征、控制历史和服务配置保留在本机。所有命令使用新输出目录以免覆盖归档结果。解释器不要加 `-O`。不同版本的模型内核、图像渲染和调度抖动可能导致结果差异。

**不需要 GPU 的计时复核。** 本目录的 [clocks.jsonl.gz](clocks.jsonl.gz) 仅含相对时间、索引、实验条件和提交标记。运行 `python clocks.py` 即可按全部窗口、真实 Qwen4 改令及各条件重新统计并逐项对照 [live.json](live.json)，需要 Python 3.11+ 和 NumPy。该文件不能独立还原轨迹或验证终点距离。需要完整复算位置时请从原始数据重跑。新的运行可用 `python clocks.py --source run/paired1/live.jsonl --table run/clocks.jsonl.gz --report run/live.json` 导出时间戳。

## 环境

| 用途 | 实际环境 |
|---|---|
| 计算 | 单卡 RTX 4090，驱动 580.159.03，驱动报告显存 49,140 MiB。训练和评测不依赖其余七张卡。原始服务含 PLE 主机卸载仍占约 42 GiB 显存。普通 24 GiB 4090 不能照此单卡部署 |
| 推理和训练 | Python 3.12，SGLang 1.0.0，PyTorch 2.14.1+cu130，Triton 3.7.1，Transformers 5.26.0，NumPy 2.3.5，Pillow 12.3.0，requests 2.34.2。动作头训练用 BF16 autocast，测试允许 TF32 |
| 数据转换 | Python 3.11+，h5py、NumPy、Pillow、requests。分片内容与哈希由固定的上游索引验证 |
| 仿真 | 另一个 Python 3.11.16 环境，[LIBERO 对应提交](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)，robosuite 1.4.1，MuJoCo 3.8.1，gym 0.26.2，NumPy 1.26.4，Pillow 12.2.0，h5py 3.14.0，EGL 无窗口渲染 |
| 权重 | [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)。本次使用机器上已有权重，未据此推定来源仓库的精确提交。`config.json` 的 SHA-256 为 `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f`，索引文件为 `2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28`。文件索引校验不能替代每片权重校验 |

### 第一步　准备监督

[固定数据版本](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949)。建议先缓存 `demonstrations/shards` 的前 24 个 tar 文件，核心数据约 24.27 GiB。在 shell 中设置 `SHARDS` 指向其所在目录。下面两个读取分片的命令也支持把 `--shard-dir "$SHARDS"` 改成 `--download`，分别按需下载、核验并释放临时 tar。

```bash
mkdir -p run
python extract.py --shard-dir "$SHARDS" --out frozen --jobs 2
python pack.py frozen prepared
python branching.py frozen > run/branching.json
python selection.py --sets dev --number 2 > run/dev.json
python selection.py > run/plan.json
cmp run/plan.json plan.json
```

`observations` 是唯一需要送去提特征的部分。模型收到的只有已完成的用户文字与两张图像。本体反馈和标签单列，仿真器只在初始化时恢复物理状态，不给动作网络对象真值。选中 24 个实时场景的方案见 [plan.json](plan.json)。

### 第二步　部署冻结的主干

为模型与客户端选择同一张已分配的 GPU。设置 `CUDA_VISIBLE_DEVICES`、本地模型路径 `Q4` 及仅在本机使用的随机十六进制环境变量 `SGLANG_API_KEY`。服务端和客户端需要继承同一份密钥。不要把密钥写入日志或仓库。按机器配置好 CUDA 工具链，确认模型目录和 tokenizer 源码可信。`serve.sh` 是实测部署参数的可移植版本，替换了机器私有的路径、进程管理和配置。仅监听环回地址。需要独立的模型服务终端。

```bash
bash serve.sh eager
```

在另一终端测试热服务。服务健康后再运行下列命令，计时期间不要并行跑特征提取或机器人仿真。

```bash
python timing.py --model "$Q4" --end 12 --out run/eager.json
python encode.py --model "$Q4" --jobs 4
```

每对数据提取旧观测、保持和改令三份特征。可将 `serve.sh` 的参数换成 `breakable` 重启服务，运行 `python timing.py --model "$Q4" --end 12 --out run/graph.json`。原始部署中，breakable 也让多模态输入走 eager。`--disable-radix-cache` 使词表前各张量的布局检查简单可审计。图像缓存、主机 PLE 查表、CUDA 内核和 HTTP 都会影响计时。

### 第三步　训练与离线评估

```bash
python train.py --variants standard repair bit bit-repair
python evaluate.py --bit-repair --out run/expanded.json
python perf.py --plan run/plan.json --out run/expert.json
```

先训练的三种头为 standard、repair、bit。bit-repair 后加，单独训练用于公平比较修正目标。每次训练独立设种子。开发集一律按各头的滚动推理评分，之后比较不同部署方法。`retain+2` 在最初两步使用当前画面和原令条件，之后切换，和在线实验中沿用旧图的真实延迟不同。`stale` 也会看到分叉处新图，但不会看到新指令。`rebuild` 只在首次更新时做一次十步积分，随后播放整个块。`expanded.json` 保存所有模型及其训练记录。

### 第四步　重建旧轮次及其偏差

**只在复原原实验偏差时使用 `--gripper reset`。** 这个选项会让部分抓持失效。新的 `live.py` 默认用历史执行命令恢复夹爪，此处显式选择旧行为是为了可重复校验与反事实对照。新的 settings 会写入夹爪、通知和动作图回放配置，旧归档中缺失的字段表示初版默认使用 reset、固定时刻和动作头逐算子执行。

配置好 LIBERO 资源及路径，`LP` 指向单独模拟器环境中的 Python。设置 `MUJOCO_GL=egl` 和 `PYOPENGL_PLATFORM=egl`，EGL 设备号要和分配的 GPU 对应。仿真进程通过 Unix socket 与 GPU 进程通信。两进程共享同一台主机的单调墙钟。主进程使用推理环境的 Python。每次运行用一个新目录。

```bash
"$LP" replay_audit.py --plan run/dev.json --out run/replay_dev.json --freq 10 20 --render
"$LP" replay_audit.py --plan run/plan.json --out run/replay_test.json --freq 10 --render
python live.py --gripper reset --model "$Q4" --libero-python "$LP" --plan run/plan.json \
  --out run/paired1 --traces --modes standard/retain standard/flush repair/retain bit-repair/retain
python summarize.py --plan run/plan.json --run run/paired1 --out run/live.json --movie run/film.json
```

使用已保存的物理状态可重做三个案例的视频。先安装 Node.js、`@napi-rs/canvas`、Noto Sans CJK 字体及带 libx264 的 ffmpeg。

```bash
"$LP" views.py --traces run/paired1 --plan run/plan.json --dest run/frames --indices 17 21 2 --width 640
(cd run && node --expose-gc ../video.cjs comparison.mp4)
```

### 第五步　比较两条不同的替代指令

```bash
python diverge.py --shard-dir "$SHARDS" --out changed --jobs 2
python targets.py encode --model "$Q4" --jobs 4
python targets.py score --out run/targets.json
```

`diverge.py` 找到第一次出现不同动作的时刻。`targets.py encode` 只读观测目录，`score` 才读标签。首步诊断从同一噪声、同一初始进度开始。完整十步诊断也使用同一噪声，仅替换语言。比较两个目标在首次需要分辨时有没有可用的动作信号，不能据此报告任务成功率。

## 图回放与在线重测

最初的计时使用前 12 个分片的数据，指定 `--end 12`。首次不带该参数的 24 分片试跑单独归档。严谨的比较固定相同分片前缀和随机顺序。`Q4_HEADLESS_GRAPH_TEST`、`Q4_COMPACT_TRANSPORT` 都默认为关闭。以下仅在独立的环回服务使用，限已核对的 SGLang 1.0.0、TP 1、embedding、无前缀缓存。与上面一样，常驻服务单独占一个终端，切换服务前先停止上一实例。

1. 原服务设为 `bash serve.sh breakable`。在客户端执行 `python parity.py --model "$Q4" --dest run/orig_dev`，再加 `--ref run/orig_dev.npz` 并换 `--dest run/repeat_dev` 重测。
2. 服务端用 `Q4_HEADLESS_GRAPH_TEST=1 bash serve.sh breakable`，客户端仍用旧传输。以 `--ref run/orig_dev.npz --dest run/experimental_dev` 运行同一 `parity.py`。验证无偏差后，用 `python timing.py --model "$Q4" --end 12 --out run/replay_matched.json`。核对日志中实际的 `cuda graph: True`。
3. 两端另设 `export Q4_COMPACT_TRANSPORT=1`，服务端仍打开上述 graph 实验开关。客户端执行下列指令，务必先检查 `compact_dev.json` 与开发集基线相等。该实验没有修改已安装的 SGLang 或原始 Qwen4 权重。

```bash
python parity.py --model "$Q4" --ref run/orig_dev.npz --dest run/compact_dev
python timing.py --model "$Q4" --end 12 --out run/compact.json
python live.py --gripper reset --model "$Q4" --libero-python "$LP" --plan run/plan.json --out run/paired2 \
  --traces --lead 25 --revise 6 --modes standard/retain standard/flush repair/retain \
  standard/retain+late standard/flush+late repair/retain+late
python summarize.py --plan run/plan.json --run run/paired2 --out run/fast.json
python clocks.py --source run/paired2/live.jsonl --table run/fast_clocks.jsonl.gz --report run/fast.json
python compare.py --dir run --output run/comparison.json
```

不需要重跑 GPU 就能核对归档时间戳和统计。

```bash
python clocks.py
python clocks.py --table fast_clocks.jsonl.gz --report fast.json
python compare.py --output /tmp/checked-comparison.json
cmp /tmp/checked-comparison.json comparison.json
```

## 无图像缓存与仿真接管修复

后续只用以下配置启动主干，客户端也需 `export Q4_COMPACT_TRANSPORT=1`。服务端在独立终端执行。

```bash
Q4_HEADLESS_GRAPH_TEST=1 Q4_COMPACT_TRANSPORT=1 Q4_NO_IMAGE_CACHE=1 bash serve.sh breakable
```

客户端先核对一致性。`zero_dev.json` 的 `vs_eager.exact_rows` 应为 1566。以下每个实时调用按顺序运行，同一时间只跑一个计时客户端。

```bash
export Q4_COMPACT_TRANSPORT=1
python parity.py --model "$Q4" --ref run/orig_dev.npz --dest run/zero_dev
python timing.py --model "$Q4" --end 12 --out run/zero.json
modes=(standard/retain standard/flush repair/retain standard/retain+late standard/flush+late repair/retain+late)
python live.py --model "$Q4" --libero-python "$LP" --plan run/plan.json --out run/paired3 \
  --traces --gripper reset --lead 25 --revise 6 --modes "${modes[@]}"
python summarize.py --plan run/plan.json --run run/paired3 --out run/uncached.json
python clocks.py --source run/paired3/live.jsonl --table run/uncached_clocks.jsonl.gz --report run/uncached.json
python compare.py --run uncached --dir run --output run/no_cache_comparison.json
"$LP" contact.py --plan run/plan.json --original run/paired1 --traces run/replay_bowl --out run/contact.json
python live.py --model "$Q4" --libero-python "$LP" --plan run/plan.json --out run/paired4 \
  --traces --gripper history --lead 25 --revise 6 --modes "${modes[@]}" bit-repair/retain bit-repair/retain+late
python summarize.py --plan run/plan.json --run run/paired4 --out run/restored.json
python clocks.py --source run/paired4/live.jsonl --table run/restored_clocks.jsonl.gz --report run/restored.json
python bowl.py --contact run/contact.json --restored run/paired4 --out run/bowl.json
python coverage_audit.py --out run/coverage.json
python integrity.py --root run --out run/integrity.json
```

`contact.py` 重放时逐支重置，`replay_audit.py` 复原旧报告时会跨支复用环境。`bowl.py` 核对旧接管方式是否能准确回放旧视频，具体误差可能依平台变化。若数值未通过，先核对版本和逐支原始记录。实际运行中不含渲染的接管重放与第四轮前段有时间重叠，不含视觉推理。三轮关缓存实验没有重新选择头或训练权重。

## 持续读图和对更新频率的干预

先核验固定滤波、动作头图回放的结果，与初始逐元素参考比较。使用同一关闭图像缓存的服务。只在开发校验通过后执行后续时钟测量。

```bash
Q4_PNG_FILTER_ZERO=1 python parity.py --model "$Q4" --ref run/orig_dev.npz --dest run/filter_dev
python replay_action.py --out run/replay_action.json
options=(--collect --model "$Q4" --libero-python "$LP" --plan run/plan.json)
python sustain.py "${options[@]}" --source run/sustain.jsonl.gz --out run/sustain.json
python sustain.py "${options[@]}" --action-graph --source run/sustain_graph.jsonl.gz --out run/sustain_graph.json
python sustain.py "${options[@]}" --action-graph --events --source run/events.jsonl.gz --out run/events.json
python rates.py --model "$Q4" --libero-python "$LP" --plan run/plan.json --out run/rates
python frequency.py --plan run/plan.json --run run/rates --table run/rates.jsonl.gz --out run/frequency.json
```

单独核对仓库中的时钟和成对统计无需模型或仿真器。在新临时目录输出结果。`rates.jsonl.gz` 提供每段的派生运动指标、分支和时间戳。核查计算这些指标所依赖的控制和物体原始状态需从数据集重新运行。

```bash
check=$(mktemp -d)
for name in fast uncached restored; do
  python clocks.py --table "${name}_clocks.jsonl.gz" --report "$name.json"
done
python compare.py --run uncached --output "$check/no_cache_comparison.json"
cmp no_cache_comparison.json "$check/no_cache_comparison.json"
for name in sustain sustain_graph events; do
  python sustain.py --source "$name.jsonl.gz" --out "$check/$name.json"
  cmp "$name.json" "$check/$name.json"
done
python frequency.py --out "$check/frequency.json"
cmp frequency.json "$check/frequency.json"
```

## 复做三路提速视频和黑碗对照视频

依赖同前，先完成 `paired1` 原片的图像渲染，再继续。视频展示原记录中选定的案例，字幕和解读依据本轮实测。环境、输入或结果改变后应重审说明文字。

```bash
"$LP" views.py --traces run/paired2 --plan run/plan.json --dest run/frames2 \
  --indices 17 21 2 --modes repair_retain repair_retain+late --width 640
(cd run && REPORT_DIR="$PWD" node --expose-gc ../speed.cjs speed.mp4)
"$LP" views.py --traces run/replay_bowl --plan run/plan.json --dest run/bowl_frames \
  --indices 2 --modes expert_reset expert_history recorded_reset recorded_history --width 640
"$LP" views.py --traces run/paired4 --plan run/plan.json --dest run/bowl_frames \
  --indices 2 --modes repair_retain+late --width 640
(cd run && node --expose-gc ../bowl.cjs bowl.mp4)
```

## 实验性双帧输入

这是专用的本地服务，**仅限这两种分辨率和这个客户端**。384×192 解释为一张拼好的双视角图。384×384 解释为两张相邻的双视角图，先拆开再按时间合并。不要把普通方图送进该端点。停止上一服务后在服务终端重新启动。

```bash
Q4_TWO_FRAME_PATCH=1 Q4_HEADLESS_GRAPH_TEST=1 Q4_COMPACT_TRANSPORT=1 Q4_NO_IMAGE_CACHE=1 bash serve.sh breakable
```

客户端仅在重复图能逐元素复现原版、不同图交换顺序有差异时继续。服务端应有 `two-frame patcher enabled` 标记。直接继承之前的 `Q4_COMPACT_TRANSPORT=1`。

```bash
python paired_check.py --model "$Q4" --ref run/orig_dev.npz --out run/paired_check.json
python rates.py --model "$Q4" --libero-python "$LP" --plan run/plan.json --out run/twoview --temporal
python temporal_metrics.py --plan run/plan.json --run run/twoview --table run/twoview.jsonl.gz --out run/temporal_results.json
```

独立核对本目录汇总结果用 `python temporal_metrics.py --out "$check/temporal_results.json"`，再用 `cmp temporal_results.json "$check/temporal_results.json"`。`check` 是上面用 `mktemp -d` 创建的目录。
## 双帧顺序与动作干预

这里需要上述 `twoview` 的完整本地记录和先前训练的检查点。先用模拟器环境以原控制指令重放，确认所有状态与原采样一致。保存双视角画面，依据预处理配置与存储的权重计算第一层差异。

```bash
"$LP" pair_frames.py --run run/twoview --plan run/plan.json --images run/order7
python order_signal.py --images run/order7 --model "$Q4" --out run/order_signal.json
```

随后在相同的双帧服务上采集六种输入。确认服务已用上节开关启动，客户端启用二进制传输。提取结束后可释放 Qwen4 服务。动作重放只需较小的 GPU 空间。下列评测刻意核验原命令，在不同机器上可能受内核或数值精度影响。若校验失败，先排查版本、场景和时钟，勿绕过。

```bash
export Q4_COMPACT_TRANSPORT=1
python order_readout.py --model "$Q4" --run run/twoview --plan run/plan.json --images run/order7 --cache run/order_cache
python order_readout.py --run run/twoview --plan run/plan.json --cache run/order_cache --table run/order_private.json --commands run/two_commands.npz
python order_metrics.py --raw run/order_private.json --table run/order_distances.jsonl.gz --out run/order_results.json
"$LP" order_physics.py --run run/twoview --plan run/plan.json --commands run/two_commands.npz --out run/order_physics.jsonl
python fork_metrics.py --source run/order_physics.jsonl --plan run/plan.json --table run/order_physics.jsonl.gz --distances run/order_distances.jsonl.gz --out run/fork_results.json
```

仅用 Python 3.11+ 和 NumPy，可从公开的差值重新计算分位数、相对变化和按起点重采样的物理误差区间。第一条读取已发布的投影统计，不能替代取权重重算。

```bash
check=$(mktemp -d)
python order_signal.py
python order_metrics.py --out "$check/order_results.json"
cmp order_results.json "$check/order_results.json"
python fork_metrics.py --out "$check/fork_results.json"
cmp fork_results.json "$check/fork_results.json"
```

在线调度会随硬件负载变化。顺序诊断和两拍重放针对固定 24 个初态。每支有三次双帧机会，脚本按实际日志构建比较集合，完整跳过的双帧在 not_used 中列出，本次实际采用了 143 对图。若发生延迟到第二拍才开始采用、采用后不足两拍或一个分支完全没有可用时刻，就不再满足这里的两拍配对设计，脚本会提示检查。不能把两个时序不同的运行当成完全相同的试验。

## 改令后全程训练

[完整设计](tail_protocol.md)和[实验结果](tail.md)分开记录。下列复算直接使用已发布的匿名指标。需要 Python 3.11+ 和 NumPy，建议固定 BLAS 线程数。前两组分别核对主试验和追加的等量补样试验。第三组从仿真结果及相对时间复算，无法单靠汇总表重新判定物体接触。

```bash
export OPENBLAS_NUM_THREADS=1
check=$(mktemp -d)
python tail_history.py
python tail_matches.py --out "$check/tail_matches.json"
cmp tail_matches.json "$check/tail_matches.json"
python tail_history.py --extra --table extra_history.jsonl.gz --scores extra_scores.json
python tail_matches.py --extra --table extra_pairs.jsonl.gz --scores extra_scores.json --out "$check/extra_matches.json"
cmp extra_matches.json "$check/extra_matches.json"
python tail_online.py --out "$check/tail_online.json"
cmp tail_online.json "$check/tail_online.json"
```

### 从头生成缓存和数值

在新的工作目录里保留本目录全部脚本和原始 plan.json。需要上述步骤中的 prepared、embeddings、checkpoints、changed、alternatives，尤其是按开发集选出的三份 repair 权重。前 24 份数据分片及固定 manifest.json、shards.json 可放在同一个可写的 `$SHARDS`。脚本核对上游 SHA-256。缓存中保留了文字、原始影像或控制历史，限本地使用。下面从生成缓存到两次训练，概括本次使用的各个阶段。

```bash
python tail_pack.py --shards "$SHARDS"
python tail_audit.py --out run/tail_audit.json
python tail_reference.py --shards "$SHARDS"
export Q4_COMPACT_TRANSPORT=1 Q4_NO_IMAGE_CACHE=1 Q4_PNG_FILTER_ZERO=1
unset Q4_TWO_FRAME_PATCH Q4_HEADLESS_GRAPH_TEST
```

另一个终端继承相同模型、GPU、环回密钥和传输环境变量，运行 `bash serve.sh eager`。客户端运行下列第一条命令，结束后即可释放主干显存。实际记录的编码与前面各分片的解包并行，脚本也接受全部解包完成后顺序运行。后两组脚本只用已有特征，动作头在 CUDA 上训练。追加的两组在本次主闭环开始后才设计，不参与部署筛选。

```bash
python tail_encode.py --model "$Q4" --jobs 8
python tail_train.py
python tail_score.py
python tail_add.py
python tail_score.py --extra --train train_extra --out offline_extra
python tail_matches.py --root . --scores offline_tail/tail_scores.json --table run/tail_pairs.jsonl.gz --out run/tail_matches.json
python tail_history.py --data prepared --scores offline_tail/tail_scores.json --table run/tail_history.jsonl.gz
python tail_matches.py --extra --root . --offline offline_extra --scores offline_extra/tail_scores.json --table run/extra_pairs.jsonl.gz --out run/extra_matches.json
python tail_history.py --extra --data prepared --offline offline_extra --scores offline_extra/tail_scores.json --table run/extra_history.jsonl.gz
```

### 完整后段实时验证

控制器与仿真器均使用修正后的历史接管。服务端另启 `Q4_HEADLESS_GRAPH_TEST=1 bash serve.sh breakable`，沿用关闭图像缓存、紧凑传输、单帧输入。客户端继承相同传输和 PNG 环境变量，`$LP` 为前文所述 LIBERO 环境的解释器或启动包装。单独执行闭环，避免与训练、模型加载、渲染或其他 GPU 计算争用。每次使用新的输出目录。前述追加训练可放到闭环之后。

```bash
python tail_live.py --model "$Q4" --libero-python "$LP"
"$LP" tail_replay.py
"$LP" tail_measure.py --mode references --out ref_measures.json
"$LP" tail_measure.py --mode live --out live_measures.json
python tail_online.py --root . --clocks run/tail_clocks.jsonl.gz --outcomes run/tail_outcomes.jsonl.gz --out run/tail_online.json
```

模型编号、执行顺序、动作缓冲初始化、模拟器独立时钟、每步提交及可选改写见 [tail_live.py](tail_live.py)、[live.py](live.py) 和 [simulator.py](simulator.py)。评估在记录结束后读取物理状态。[物体与抽屉检查](tail_goals.py)依赖给定 plan.json 顺序，评分器会核对文件摘要。逐次状态可能因仿真、调度和设备版本而异。

第 2 号黑碗影片用同一场景每 20 ms 的状态按实测墙钟重新渲染，模型运行中无视频编码。另需 Node.js、@napi-rs/canvas、Noto Sans CJK 和 FFmpeg。脚本的字幕根据这次的轨迹写成，更换运行记录必须复核字幕中的动作、时刻和终态。输出含 11 秒 1 倍速运动及 3 秒标明的末帧停留。录像和逐帧原图保留在本地。

```bash
"$LP" tail_film.py --dest run/film2
node tail_film.cjs run/film2 run/tail.mp4 run/tail.jpg
```

### 复核终态可能掩盖的掉落

在按上面步骤生成 live_measures.json 后，运行下列脚本。第一条逐一复核两组中符合新终态的所有分支，以及相同初态的改令示范重放。后两次渲染制作试验后挑出的三个案例。第 8 号和第 15 号分别改用侧面机位，两支重绘使用相同视角，避免原视角被柜子和夹爪遮挡。所有模型运行时使用原有相机。重新运行时请先核查物理事件、时刻和字幕是否一致，再编码。

```bash
"$LP" tail_contacts.py --out run/tail_contacts.json
"$LP" tail_contacts.py --film run/contrasts
"$LP" tail_contacts.py --film run/butter --butter
node tail_contrast.cjs run/contrasts run/contrast.mp4 run/contrast.jpg run/butter
```

### 黄油第 15 号的事后复查

[案例与结果](butter.md) · [设计](butter_plan.md) · [分支和调度](butter_repeat.py) · [物理检查与计数](butter_check.py)

单独复算汇总表只需要 Python 与 NumPy。从公开的逐拍帧编号、图龄和评分事件重算，无法替代从仿真状态重新判定接触。

```bash
check=$(mktemp -d)
python butter_check.py --out "$check/butter_results.json"
cmp butter_results.json "$check/butter_results.json"
```

有前文生成的 prepared 和 plan.json 即可核对训练池中的文字重合。按输入侧实际使用的两条字符串逐字比较，不含模糊匹配。在原任务相同的子集内逐元素检查分叉处保存的状态是否完全一样，跳过模拟器时间。

```bash
python butter_overlap.py --out "$check/butter_overlap.json"
cmp butter_overlap.json "$check/butter_overlap.json"
```

从头复做须先完成全程训练和 [96 条主试验](tail.md)，保留 train_tail、live_tail、embeddings 和 prepared。服务端与主试验相同，关闭图像缓存的单帧模式。每次从新的轨迹目录开始，不要同时跑下面两个命令。若复做机器调度不同，保留实际帧号和漏拍情况。第一次生成的 30 条覆盖原调度与固定调度，追加的 20 条只给首拍提前机会。原视频中的两支另从 live_tail 读取。

```bash
# 服务端使用独立终端
Q4_HEADLESS_GRAPH_TEST=1 Q4_COMPACT_TRANSPORT=1 Q4_NO_IMAGE_CACHE=1 bash serve.sh breakable
```

```bash
mkdir -p run
export Q4_COMPACT_TRANSPORT=1 Q4_PNG_FILTER_ZERO=1 Q4_NO_IMAGE_CACHE=1
python butter_repeat.py --model "$Q4" --libero-python "$LP"
python butter_repeat.py --model "$Q4" --libero-python "$LP" --early-first --out butter_first
"$LP" butter_check.py --folder butter_trials --first-folder butter_first \
  --events run/butter_events.json --out run/butter_results.json
```

侧面机位重放第 0 组的三条改令。字幕依据已报告的实测事件。若本次用图或结局不同，先更新文案并核实事件。影片脚本会拒绝与原事件不匹配的主要时刻、用图计划或末态。导出 6 秒过程加 3 秒末帧停留。原片、训练数据、权重、完整动作和物理状态保留在本地。

```bash
"$LP" butter_film.py --out run/butter_clip
node butter_film.cjs run/butter_clip run/butter_events.json run/butter.mp4 run/butter.jpg
```

## 语言观察与改令时机

[语言与控制对照](observer.md) · [语言检查的设计和范围](observer_protocol.md) · [允许仿真等待的时间实验](reaction_protocol.md)

### 用公开记录核算

只需 Python、NumPy。表格可从命令差异发生的拍号、物理事件和回答分类重算。核对原始措辞、图像、回答全文、逐步动作或从头判定接触，需要私有文件或从冻结版本重新生成数据。

```bash
check=$(mktemp -d)
python reaction_baseline.py --out "$check/reaction_baseline.json"
cmp reaction_baseline.json "$check/reaction_baseline.json"
python observer_scores.py --out "$check/observer_results.json"
cmp observer_results.json "$check/observer_results.json"
python observer_curve.py --out "$check/observer_timing.json"
cmp observer_timing.json "$check/observer_timing.json"
python reaction_scores.py --out "$check/reaction_results.json"
cmp reaction_results.json "$check/reaction_results.json"
python clause_scores.py --out "$check/clause_results.json"
cmp clause_results.json "$check/clause_results.json"
python object_scores.py --out "$check/object_results.json"
cmp object_results.json "$check/object_results.json"
```

### 数据准备与控制侧

沿用前文 train_tail/full/repair-20261219/last.pt、plan.json、prepared、pack、embeddings 及 live_tail。对照不更新权重。使用同一个单帧、关图像缓存的动作服务和客户端设置。不同服务应绑定各自的空闲显卡和独立凭据。以下可串行运行，结束一个服务后再为下一个服务使用该卡。如果像本次实验那样另用一个专门的控制服务做黄油措辞检查，可以把端口改为 19386，在 word_motion.py 和 word_swap.py 中追加 `--url http://127.0.0.1:19386/encode`。不需要把地址暴露到本地环回接口之外。

```bash
mkdir -p run
export Q4_COMPACT_TRANSPORT=1 Q4_PNG_FILTER_ZERO=1 Q4_NO_IMAGE_CACHE=1
python reaction_baseline.py --live live_tail/live.jsonl \
  --rows run/reaction_start.json --out run/reaction_baseline.json
"$LP" observer_images.py --out observe_frames
# 另一个终端运行 Q4_HEADLESS_GRAPH_TEST=1 bash serve.sh breakable
python reaction_run.py --model "$Q4" --libero-python "$LP"
"$LP" reaction_measure.py --out run/reaction_events.json
python reaction_scores.py --source run/reaction_events.json \
  --table run/reaction_trials.jsonl.gz --out run/reaction_results.json
"$LP" observer_frame.py --image fork.png
cmp fork.png observe_frames/015.png
```

[控制程序](reaction_run.py)与[等待命令的仿真进程](reaction_world.py)用本地进程间连接通信。按相同输入字节、相同话语在单个起点内复用干净的特征，不跨场景混用。用 `--indices 15` 可在全新目录只复核黄油一项，评分时同样指定 `--indices 15`。所有初始图像都需匹配预先还原的像素摘要。物理分叉点、原噪声、首条新条件前的每一条动作与画面相同等断言失败时应先检查渲染、物理或权重差异。

### 只读词表投影与独立回答

先单独运行原生生成服务 [observer_serve.sh](observer_serve.sh)，默认监听 127.0.0.1 上的 19385 端口。在前文环境和本地密钥设置下运行 `bash observer_serve.sh`。其客户端应与该服务使用相同的 SGLANG_API_KEY。语言分支的回答仅单独记录，不进入控制器。以下命令的输出文件放在新目录，避免覆盖公共记录。

```bash
export Q4_PNG_FILTER_ZERO=1
python observer_run.py --model "$Q4" --image fork.png --private run/responses.json
python observer_grid.py --model "$Q4" --images observe_frames --private run/grid.jsonl
```

停止原生生成服务，恢复上面的控制侧环境与相应密钥，另启单帧动作服务。最初的轻量观测只使用已保存的末位置特征和原词表矩阵，无须运行语言模型服务。word_motion.py 需要在控制侧额外装入约 0.95 GiB 的原生词表参数。观察记录的“最高分词”仅指原始末位置投影。两个关闭观察的复跑不计为新的独立初态。

```bash
python observer_logits.py --model "$Q4" --out run/observer_logits.json
python word_motion.py --model "$Q4" --libero-python "$LP" --out run/word_motion
python word_swap.py --model "$Q4" --libero-python "$LP" \
  --ref run/word_motion --out run/word_swap
"$LP" reaction_measure.py --words --folder run/word_motion --out run/words_events.json
"$LP" reaction_measure.py --swap --folder run/word_swap --out run/word_swap_events.json
python observer_scores.py --private run --rows run/observer_rows.json \
  --words run/words_events.json --swap run/word_swap_events.json \
  --logits run/observer_logits.json --out run/observer_results.json
```

黄油的语言和控制对照片使用录制的物理状态。重跑后先核实语义、接触时刻和镜头，再使用原字幕脚本。验证字幕的断言只检查部分必要条件，不能代替阅读真实回答。

```bash
"$LP" word_film.py --folder run/word_motion --out run/word_clip
node word_film.cjs run/word_clip run/words_events.json run/words.mp4 \
  run/words.jpg run/responses.json
```

### 松手前的语言复查

先完成上面的 word_motion.py 和对应的物理判定。控制服务和生成服务可以分时使用同一张 GPU。离线重放 `observer_replay.py` 只需要仿真环境。运行 `observer_series.py` 之前重新启用标准生成服务和对应客户端密钥。图像和自由回答留在自己的实验目录。页面生成器会把图像嵌入输出文件。

```bash
"$LP" observer_replay.py --folder run/word_motion --out run/observer_replay
python observer_series.py --model "$Q4" --images run/observer_replay \
  --folder run/word_motion --private run/trace_language.jsonl
python observer_curve.py --private run --events run/words_events.json \
  --rows run/observer_curve.json --out run/observer_timing.json
node observer_view.cjs run/observer_replay run/observer_curve.json \
  run/words_events.json run/playback.html
```

查看器用 Node.js 内置模块，无外部依赖。它校验发布时的三条终态及首次张开命令拍号。若复现时有差别，先查看完整的实测记录，不能沿用原来的视频结论。短回答重复运行时有措辞与停止位置的变化。

### 三个使用同一桌面片语的初态

`clause.py` 使用生成服务。`clause_motion.py` 使用控制服务和之前的 reaction 目录，直接读取其十份历史特征。在对应服务启动时分别运行，原令及数据原句的闭环不重跑。`clause_measure.py` 需要原始记录和仿真环境。`clause_scores.py` 默认使用随文的 24 个起点语言汇总。若自行重做全部实验，传入自己得到的结果。原始二选一共有 12 项需要前后一致，断言失败时应报告复测差异。

```bash
# 标准语言服务
python clause.py --model "$Q4" --private run/clauses.jsonl
# 单帧控制服务
python clause_motion.py --model "$Q4" --libero-python "$LP"
# 无须模型服务
"$LP" clause_measure.py --out run/clause_events.json
python clause_scores.py --source run/clauses.jsonl --answers run/clause_answers.json \
  --events run/clause_events.json --baseline run/reaction_trials.jsonl.gz \
  --observer run/observer_results.json --audit run/clause_overlap.json --out run/clause_results.json
```

[时间与控制结果](reaction.md) · [语言和逐拍观察](observer.md) · [追加检查的选择过程](observer_protocol.md)

### 第 11 号的判定复查

初次扫描时间对照后发现第 11 号在两种条件下达到新终态。以下检查使用已保存的状态重新计算手指、桌面、盘子接触，每 20 ms 取一次。水平距离用碗和盘子自由关节位置计算。`--film` 为可选参数，只有生成插图和视频时才需要。脚本读取先前重放的专家命令轨迹 `replay_tail/011_replay_1.npz`，不需要运行 Qwen4。录制代码依赖 Node.js、@napi-rs/canvas、Noto CJK 字体和 ffmpeg。使用原片字幕之前须核对下列数值与实际画面。

```bash
"$LP" plate_replay.py --out run/plate_checks.json --film run/plate_clip
cmp plate_checks.json run/plate_checks.json
node plate_film.cjs run/plate_clip run/plate_checks.json run/plate.mp4 run/plate.jpg
```

[第 11 号的接触与距离](plate_checks.json)保留完整八组和示范重放。主表不因这次事后复查修改分数。

### 换物后夹爪有没有碰到新物体

第 3、7、12、13、14、16、17、18、19、21、22、23 号需要改拿另一物体。每个起点有 2 条原实时、8 条时间干预和 1 条改令示范重放。按之前的 `tail_goals.py` 选择目标物体，沿 20 ms 物理记录逐帧核对。`object_scores.py` 同时检查这 132 条记录和上面 9 条盘子复查，要求原有的终态判定逐条一致。

```bash
"$LP" object_contact.py --out run/object_events.json
python object_scores.py --events run/object_events.json --plate run/plate_checks.json \
  --trials run/reaction_trials.jsonl.gz --observer run/observer_results.json \
  --out run/object_results.json
```

核对初次采样时的例外后，对同样的记录加查原物体的首次、最后接触与新旧物体之间的首次接触。已有的新物体接触和终态一致。看过第 16 号后还按 100 ms 本体时间表重算了末端与新物体起点的最小距离、拍号和首末距离。移动中的物体不会改变参考坐标。距离以毫米保留三位小数，差值在此精度计算。`object_contact.py` 生成包含补充项的版本。第 16 号是事后选择的代表性案例，命令重放、立即改令与重算候选从同一物理状态开始。第一帧目标标注为事后添加，只用于说明画面，重绘前要检查镜头与物体。

```bash
"$LP" object_film.py --out run/object_film --events run/object_events.json
node object_film.cjs run/object_film run/object_events.json \
  run/milk.mp4 run/milk.jpg run/observer_results.json
```
