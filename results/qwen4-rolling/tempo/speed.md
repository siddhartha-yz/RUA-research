# 为什么答对了手没听懂，加速后又省了多少时间

同一批 [80 道算术题](price.md)，把正确的抓放目标直接告诉关闭思考的 Qwen4。此前机器人只做成 51 次，容易误以为不思考就连简单指令也不会做。**让接口专门学会读关闭思考时的隐藏状态，成功数就到了 77。** 再把含有数字和条件的完整题交还给它，只能做成 28 次。允许 Qwen4 思考、同样等到答案形成再动手，做成 57 次。

这是原测试之后的追加实验，包含重新计时的 640 次测试和 160 次开发运行。原始主结果保留。只在这组五种动作的范围内解释，不能代表通用推理能力。[逐次记录](speed_runs.json.gz) · [汇总与区间](speed_metrics.json) · [原比较](bill_metrics.json)

## 先排除接口读不懂

表中“目标对”指在截止前送到手上的物品和地点都正确。“两题都成”指 40 个起点中，两句要求相反的指令均完成。其余计数分母为 80。完整题要求选积分居中的一单。短句已经把物品和地点都告诉了模型。中位数只统计成功任务，均值把每次失败计 12 秒。

|语言与输入|接口训练时是否思考|目标对|放稳|两题都成|中位秒|均值秒|
|---|---|---:|---:|---:|---:|---:|
|Qwen4 关，短句|开|56|51|18|5.40|8.04|
|Qwen4 关，短句|关|80|77|37|5.35|5.92|
|Qwen4 关，完整题|开|27|27|2|5.85|9.89|
|Qwen4 关，完整题|关|29|28|3|5.63|9.87|
|Qwen4 高思考，完整题，等答案|开|66|57|22|7.70|9.16|
|Amazon Ora 关，短句|关|80|78|38|5.30|5.71|
|Amazon Ora 关，完整题|关|27|26|1|5.28|9.92|

1. 语言模型与动作网络都冻结。使用原来的 400 个查找题和 320 个换卡题，关闭思考，重新采集状态。两个模型各自都取得 720 个有效样本。用准备说出答案时的一个向量分别拟合物品和位置。之前开思考时，物品用最近 16 个状态的平均值。**状态来源和可用的窗口长度一起变了**，无法从这里单独分解这两项。每次现场重跑，轨迹并未固定。
2. 换接口后，短句成功率增益为 32.5 个百分点，按起点重抽的 95% 区间为 20 到 45 个百分点。完整题增益只有 1.25 个百分点，区间为 −11.25 到 13.75。比较高思考等待版与重新拟合后的关思考版，成功率增益为 36.25 个百分点，区间为 23.75 到 48.75。说明完整题上还有实质的推理差距。读出拟合、推理长度和表达方式均有差异，不能把它解释为多写一个词的因果效应。
3. Ora 使用 [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16) 的语言端和同一个单臂动作网络。开思考版此前只做到 12/80，存在超时及状态拟合样本不完整的问题。不能推断原生双臂 Ora 的得分。

## 能把多想花的时间省回来吗

投机解码先猜后面两个词元，再由 Qwen4 一起验证，动作网络只能看到已确认部分。另一种尝试是提前读更多次。从第 32 个状态起，每过 8 个状态再看一下最近 32 个向量，有把握就伸手。两项单独测也合起来测。表中 Qwen4 均为高思考。时间从收到问题和第一帧算到物体放稳，含图像处理、推理、执行和检查。比值先按同一要求、同一初态配对，对两边都成功的试次逐个相除，再取中位数。

|方法|及时选对|放稳|两题都成|成功中位秒|含失败均值秒|相对已知答案的 π0.5|
|---|---:|---:|---:|---:|---:|---:|
|官方 π0.5 已知答案|—|75|35|5.15|6.00|1|
|官方 π0.5 完整题|—|18|0|5.63|10.72|1.178|
|Qwen4 等答案|66|57|22|7.70|9.16|1.459|
|Qwen4 等答案，投机|71|66|27|6.90|7.98|1.300|
|Qwen4 可提前抓|65|59|25|6.85|8.31|1.207|
|Qwen4 可提前抓，投机|67|63|25|6.55|7.85|1.149|
|Qwen4 多次读|66|61|23|7.10|8.38|1.291|
|Qwen4 多次读，投机|62|60|23|6.38|7.91|1.202|

- 投机解码把可提前抓版本的决定送达中位数从 2.63 秒降到 1.70 秒，包含失败的平均总时间减少 0.47 秒，95% 区间从节省 0.96 秒到增加 0.06 秒。两个版本使用独立的同型号显卡和独立服务。两批生成不同，成功数之差不能归因于速度。现场每次都用一张驱动报告约 48 GiB 的 4090，语言和动作共用。本表没有把不同机器的吞吐量折算成得分。
- **尽管 1.149 达到事先关注的用时范围，仍差 12 次成功。** 提前知道拿什么时，投机解码版做成 36/40，共同成功用时比 1.104。还要先算出拿什么时只有 27/40，用时比 1.327。后者平均 9.05 秒。和同样投机但等答案的版本相比，可提前抓只省 0.14 秒，区间跨零，反而少做成 3 次。
- **一直读中间状态未必值得。** 在必须计算物品的 40 题中，同时开投机和多次读，提前发了 23 次物品，只有 17 次对，提前量中位约 0.58 秒。开发题里不开投机时这一组提前发 18 次全部对，正式题不开投机时 21 次中有 4 次错。开发中尝试过 648 种滚动参数，回到同一正式题上追加比较有选择偏差。不能据此替换之前登记的主结果。
- [GPT-6 Astra](matched.md) 仍只列原始直接任务的结果，等待模型时允许物理环境暂停。当前没有它对这组算术题的同题记录。

## 状态有没有对齐

[服务端改动](accepted_states.py)仅针对单请求、单卡、每层只保留一条猜测链的 NEXTN。验证一次可能一起返回多个词元，必须把每个确认词元对应的、进入 LM head 前的向量按原顺序取出，不能把最后一个向量广播给前面的词元。草稿模型自己的输入仍走原路径。

在八道开发题上逐位置接回 Qwen4 的 LM head，检查实际发出的词元是否处于最大 logit。普通解码 2,184/2,184，投机解码 2,247/2,247。两次各自全部对齐，生成长度不同。首词到末词的吞吐中位从 121.6 到 190.0 词元每秒，首词延迟中位 175 和 172 毫秒。这只检查同一请求内的匹配，允许并列最大，未保证两种执行数值轨迹完全相同。测试时动作端没有用词表分数。

多次读的第一次看前 16 个状态，分差绝对值至少 0.70 才放行。后面使用单独的线性映射预测两个物品的有符号分数，连续两次同号且绝对值至少 0.65 才发出。训练只用物品明确的原训练题，每题的所有窗口合计权重相同。只发一次提前选择，最终答案到达再清掉待执行动作。这个方法仍不能在尚未产生答案时反复改向。

## 复算

从本目录运行 `python speed_trial.py speed_runs.json.gz`，同时读取前两份算术实验归档。重新采集时沿用[原实验配置](price.md)和[开发题](bill_dev.md)。分别运行单卡实例，在每段切换到对应模型目录、端口和环境。投机服务与客户端都设 `TEMPO_MTP=1 TEMPO_NDRAFT=2 Q4_EVENT=0`，普通 Qwen4 服务使用 `TEMPO_MTP=0`，Ora 使用 `TEMPO_ORA=1 TEMPO_MTP=0`。适配器对 SGLang 版本敏感，先做状态检查。下面的 shell 片段使用 src 指向代码、LP 指向仿真 Python，保存的原始图像与向量留在本机。

~~~bash
set -euo pipefail
export TEMPO_SAVE_INPUTS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_arm() {
  "$LP" "$src/hidden_motor.py" "$1" --weights combined/20000.pt --readout "$2.npz" --script "bills-$3.json" --modes "$4" --minimum "$5" --effort "$6" --factor
}
fit_off() {
  for split in train cards fit; do
    python "$src/calibrate_off.py" "$1" "$split"
  done
}
# 普通 Qwen4 服务
"$LP" "$src/compatibility.py" pictures points_frames
python "$src/verify_rows.py" serialrows.json
python "$src/compatibility.py" points depth --style verify --high --both --limit 1536
python "$src/during.py" depth/verify moving-h
python "$src/stream_gate.py" depth/smooth.npz moving-h/32_stable_5.npz depth/gate7.npz --immediate .70 --threshold .65 --span 2
run_arm rollplay depth/gate7 dev parallel 0 high
run_arm billroll depth/gate7 new parallel 0 high
fit_off offq
run_arm offq2 offq/off new off,short .5 low
# Qwen4 投机服务
python "$src/verify_rows.py" mtprows.json
run_arm mtpsmooth depth/smooth dev parallel .5 high
run_arm billmtp depth/smooth new parallel,wait .5 high
run_arm billroller depth/gate7 new parallel 0 high
# Amazon Ora 服务
fit_off offora
run_arm offora2 offora/off new off,short .5 low
runs=(mtpsmooth rollplay billmtp billroll billroller offq2 offora2)
"$LP" "$src/replay.py" audit "${runs[@]}"
"$LP" "$src/durability.py" durable "${runs[@]}"
python "$src/speed_trial.py" extra.json.gz --root .
python "$src/speed_trial.py" extra.json.gz > measured.json
~~~
