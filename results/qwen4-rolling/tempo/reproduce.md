# 复算开发结果

[回到正文](README.md) · [评分定义](protocol.md)

## 用发布的数字复算

在本目录用 Python 3.12 与 NumPy，保留断言。三条命令都不需要显卡或登录凭据。对照按原始目录名分组。picompose 是 RLinf π0.5，live0 是初版，live1 是使用全部共同抓法的版本。

~~~bash
python report.py dev_runs.json.gz \
  --versus live1/parallel,picompose/direct-skip \
  --versus live1/parallel,live0/parallel \
  --versus live0/parallel,live0/wait \
  --versus live0/parallel,live0/off \
  --versus live0/parallel,picompose/direct-skip > check.json
cmp check.json dev_metrics.json
python counter.py dev_intervention.json
~~~

- [逐次记录](dev_runs.json.gz) 为 gzip 压缩的 JSON。training 内的 demonstrations 每行是训练布局编号、目标、是否成功、长度和初态摘要。substitutions 每行是布局编号、尝试次序、是否成功、共享到哪一步及总长度。fits 给出实际样本数和配置。runs 以实验名分组。
- [汇总](dev_metrics.json) 的 timed 按方法及题型统计，oracle 单列给定答案的诊断，confidence 报每类题型内按起点、有放回抽取相同数量的起点 10,000 次的百分位区间。表中所有比例的计数单位为指令或成对的仿真起点。每次模拟独立重置，不能把每个物理步当成样本。
- 字段 goal 是 A 到 E 对应的 0 至 4。choice 是限定五个选项的原生词表投影，formatted 是自由生成的可见回答只含一个有效字母时的编号，其他为 −1。ok 是指令最终是否按时完成，first 是首次原生谓词为真的步号，wrong 是其他去向达到稳定的编号。motion_ms 从发令到首条非零位姿命令。frame_to_issue 记录相机可用到该次预测实际发出指令的中位数、95 分位和最大值，单位毫秒。after 为通过后加 50 步的末步能否再次通过，drift 为这段时间的最大位移，单位毫米。missed_steps 指仿真计算跨过该步应结束的时刻。时间分辨率由 20 Hz 控制环限制。
- [干预表](dev_intervention.json) 每条记录一份原语言信号的一种用法。identical 逐项重算原动作，flip 换同题另一种顺序的最终向量，wait 撤掉提前信号，mute 撤掉最终信号。arrival 和 changed 分别为激活到达与首次动作差异的零起始步号。前缀摘要 pre 包含发令前的重置状态。除 identical 外，重放遇到任一目的地稳定即结束，最长 240 步。它们均不计入联机速度。
- 发布的数字能复算指标。完整图像、隐向量、训练权重、语言生成内容及私有工作目录都不含在数据包中。图像摘要与初始状态摘要只能用于本次结果的对照核验。

## 重跑所需环境

这是一份研究复现实录。下列命令展示实测时使用的参数，未在一台空白机器从零安装验证。运行原始试验需要相应模型、环境和数据许可。

- 仿真与动作端用 Python 3.11.16、PyTorch 2.7.0+cu128、MuJoCo 3.8.1、robosuite 1.4.1、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 版本 8f1084 开头的检出、EGL、Pillow、SciPy 及 NumPy。LP 指向该环境的 Python。机器人每步 25 个 2 毫秒物理子步。每个布局预先做 10 个稳定步，从随后相机和请求就绪起计时。
- 教师用独立的 Python 环境。PI_PY、PI_PATH 分别为其解释器和模块路径。使用 RLinf v0.4.0、PyTorch 2.7.1+cu128、OpenPI、PaliGemma 分词器。PI05_MODEL 指向 [RLinf 的权重](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT)，model.safetensors 的 SHA-256 前 16 位为 4d9089c941793f17。本机使用的 physical-intelligence/libero/norm_stats.json 摘要前 16 位为 dae37d79a22108af。教师执行流匹配 5 步，一次预测 10 个动作，示范采集通常用前 5 步。联机对照在还剩两步时请求下一块，跳过预测里已由旧计划覆盖的步数。没有强行停下等模型。为图捕获把布尔常量及掩码写入留在 GPU，在初始化时按同一批输入和噪声核对结果。PI_GRAPH=0 可禁用，PI_CHECK=1 会逐次额外跑原函数核对，勿用核对模式计时。
- 语言端独立环境用 Python 3.12、PyTorch 2.14.1+cu130、SGLang 1.0.0、Transformers 5.26.0。Q4 指向本机的 Qwen4-35B-A3B-FP8，QLM_PY 为语言端解释器。设置 PYTHONPATH 包含本目录和上级目录以导入 [encode.py](../encode.py)。在两种环境使用不同依赖的情况下保留各自的库路径。每次联机任务只使用一张报告型号为 RTX 4090、可见显存约 48 GiB 的卡。语言端与动作端同卡，未在常规 24 GiB 单卡复现。采集和训练分派到多卡上的独立进程。
- [语言服务](launch.sh) 绑定回环接口，使用新建私有目录内的随机密钥。与 [插件](capture.py) 配合取最终归一化后、送入词表投影前的状态。要求对应 SGLang 版本中存在这些内部接口。开发表沿用服务默认的请求缓存，独立请求不共享对话。正式比较可用 --clear 在每次试验前清空本实验专用实例的前缀缓存。图像经 256 方形原始相机到 128 方形的平均缩小，再拼成一张图重采样为 384×192 送入语言端。两台相机均按 OpenPI 惯例旋转 180 度。动作端只使用 128 方形输入。

## 重建示范与训练

在单独的空数据目录执行，变量 src 设为本目录绝对路径。设置好上述环境变量及显卡。数据按完成标记续跑，训练输出目录必须是新目录。采集按布局和目标轮流分进程，实测每种分布各两个进程。

~~~bash
for rank in 0 1; do
  PI_GRAPH=0 "$LP" "$src/demos.py" teach --start 50 --count 96 --workers 2 --rank "$rank"
  PI_GRAPH=1 "$LP" "$src/demos.py" jitter --start 200 --count 180 --workers 2 --rank "$rank" --spread 0.020
done
"$LP" "$src/branch.py" routes --start 50 --count 330 --render --upright
"$LP" "$src/student_train.py" . fit0
for kind in matched route; do
  if [ "$kind" = matched ]; then stem=match; else stem=pair; fi
  "$LP" "$src/student_train.py" . "${stem}pilot" --rack "$kind" --intersection --only-pairs
  "$LP" "$src/student_train.py" . "${stem}1" --rack "$kind" --intersection --only-pairs \
    --nominal 96 --jitter 180 --steps 12000
done
"$LP" "$src/student_train.py" . teacherall --nominal 96 --jitter 180 --steps 12000
"$LP" "$src/student_train.py" . routeall --rack route --only-pairs --nominal 96 --jitter 180 --steps 12000
~~~

初版与小批训练均用 32 个普通布局和 56 个扰动布局。大批用完整 276 个布局。动作网络 8,074,660 参数，AdamW，batch 128，学习率峰值 0.0004，余弦衰减和权重滑动平均。32% 的批样本不给目的地。后续到达正确目的地的仿真诊断不调用语言模型。示例重跑大批量的两组配对比较。

~~~bash
for stem in pair match; do
  "$LP" "$src/oracle.py" "${stem}1/12000.pt" "dev${stem}1" --count 8 --labels 34 --arrive 0,48,65 --cap 240
done
~~~

## 重跑计时

在独立终端启动服务。以下变量需在客户端可见，服务目录使用新目录，每次只供这一项实验使用。脚本不会向外网传图。

~~~bash
export Q4_DECISION_WORK="$PWD/instance" Q4_DECISION_PORT=19428
mkdir -m 700 "$Q4_DECISION_WORK"
bash "$src/launch.sh"
~~~

在同一数据目录的另一个终端调用。lookup.json 固定原开发实验取用的示范画面编号。初版语言识别方向只用 400 条简单训练请求的物品标签。两个干跑布局供语言开发调参。

~~~bash
PI_GRAPH=0 "$LP" "$src/demos.py" dry --start 0 --count 2
"$QLM_PY" "$src/collect.py" dev lang
"$QLM_PY" "$src/collect.py" train lang --image-map "$src/lookup.json"
"$QLM_PY" "$src/early.py" lang read48.npz --cut 48 --reg 0.1
"$LP" "$src/clockwork.py" picompose --count 5 --methods skip --prompts direct,raw
"$LP" "$src/joint.py" live0 --count 5 --weights fit0/6500.pt --readout read48.npz
"$LP" "$src/joint.py" live1 --count 5 --weights routeall/12000.pt --readout read48.npz --modes parallel
"$LP" "$src/replay.py" audit live0 live1 picompose
"$LP" "$src/intervene.py" live1/parallel effect1 routeall/12000.pt read48.npz
python "$src/counter.py" current.json --from-dir effect1
python "$src/extract.py" . current.json.gz picompose live0 live1 --audit --labels
python "$src/report.py" current.json.gz
~~~

[渲染器](film.py) 需要 ffmpeg、libass 和 Noto Sans CJK SC。先用 replay.py cinema --movie 后接要渲染的试次前缀。film.py 的默认、--branch、--causal 分别读取正文三个固定案例，在结果改变时会触发断言。GPU、库版本及采样顺序不同可能改变模型输出，墙钟测量还受同机负载影响。
