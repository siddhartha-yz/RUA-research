# 复算说明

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
python timing.py --model "$Q4" --out run/eager.json
python encode.py --model "$Q4" --jobs 4
```

每对数据提取旧观测、保持和改令三份特征。可将 `serve.sh` 的参数换成 `breakable` 重启服务，重测为 `run/graph.json`。原始部署中，breakable 也让多模态输入走 eager。`--disable-radix-cache` 使词表前各张量的布局检查简单可审计。图像缓存、主机 PLE 查表、CUDA 内核和 HTTP 都会影响计时。

### 第三步　训练与离线评估

```bash
python train.py --variants standard repair bit bit-repair
python evaluate.py --bit-repair --out run/expanded.json
python perf.py --plan run/plan.json --out run/expert.json
```

先训练的三种头为 standard、repair、bit。bit-repair 后加，单独训练用于公平比较修正目标。每次训练独立设种子。开发集一律按各头的滚动推理评分，之后比较不同部署方法。`retain+2` 在最初两步使用当前画面和原令条件，之后切换，和在线实验中沿用旧图的真实延迟不同。`stale` 也会看到分叉处新图，但不会看到新指令。`rebuild` 只在首次更新时做一次十步积分，随后播放整个块。`expanded.json` 保存所有模型及其训练记录。

### 第四步　检查环境并做闭环测量

配置好 LIBERO 资源及路径，`LP` 指向单独模拟器环境中的 Python。设置 `MUJOCO_GL=egl` 和 `PYOPENGL_PLATFORM=egl`，EGL 设备号要和分配的 GPU 对应。仿真进程通过 Unix socket 与 GPU 进程通信。两进程共享同一台主机的单调墙钟。主进程使用推理环境的 Python。每次运行用一个新目录。

```bash
"$LP" replay_audit.py --plan run/dev.json --out run/replay_dev.json --freq 10 20 --render
"$LP" replay_audit.py --plan run/plan.json --out run/replay_test.json --freq 10 --render
python live.py --model "$Q4" --libero-python "$LP" --plan run/plan.json \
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
