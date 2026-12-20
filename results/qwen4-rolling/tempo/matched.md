# Astra 在相同五种直接指令上花了多久

2026 年 12 月 20 日。[事先的方案](camera_plan.md) · [Astra 的逐次数字](astra_public.json) · [本地逐次数字](matched_runs.json.gz) · [分项表](matched_metrics.json) · [不同平台的真机计时](../decision/task_time.md)

**GPT-6 Astra 的 50 次公开尝试中有 44 次碰到任务成功条件。这 44 次中，真实耗时中位数为 153.52 秒，模拟器里的手臂只走了 8.575 秒。** 50 次全部相加，真实耗时 2 小时 18 分 58 秒。仿真允许停下来等待策略。把轨迹视频按 20 帧每秒播放会漏掉绝大多数等待。

这里对齐的是已经告诉机器人拿什么、放到哪里的短句。它们无法测量订单推理能力。**我们没有在本地调用 Astra**，也没有这批订单或中途变色题上的 Astra 成绩。

## 能对齐到哪一步

[Agent as Policy 的公开仿真记录](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim)包含 3,300 次 LIBERO 及变体。对其中 11 个原始文件核对摘要，取原版 LIBERO-Goal 的任务 8、1、4、9、2，各用初态 0 到 9。五项在我们的动作训练范围内。我们预先看到了 Astra 的分数，之后才在服务器测另外几种方法。

- [原始记录](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/tree/0286d531c69037c3a23f25784cc010a58eb20375/libero/meta)的模型名为 gpt-6-astra，推理强度 high。每项前六次可以走 300 步，后四次可以走 600 步。任务首次满足 LIBERO 条件就结算，不要求证实已经松手或能继续放稳。成功的 44 次中，42 次在 240 步以内，44 次在 300 步以内。失败的 6 次全部是把酒瓶送上酒架。
- 本地为每项加载原任务文件与初态文件，比对两种文件的 SHA-256 前 96 位、每次七个初始关节角到小数点后六位、原始要求、控制步数和预算。两项柜顶指令的原始记录使用 drawer，本地也按该措辞输入。每步核对原生成功谓词和环境自身判定。额外记录[抬起、松开和连续稳定](protocol.md)所需时间。
- 两边都是 20 Hz、10 步初始稳定。Astra 用 MuJoCo 3.2.3，有工具，前方和腕部相机为 512 像素见方。本地 MuJoCo 3.8.1，物理世界按墙钟推进。相机输入、物理实现、硬件和推理服务均有差别。只能说任务文件、起点编号、预算及原生条件对齐，无法将两边的时间差全部归给模型。

## 先比较原生任务条件

每格分母 10。右侧时间为满足条件的那些试次的中位数。Astra 取记录中的整次运行时间，本地取首次满足条件的控制步结束时刻。计时起止细节仍有差异。

|方法|碗到盘子|碗到炉子|碗到柜顶|酒瓶到酒架|酒瓶到柜顶|合计|真实秒|模拟秒|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|GPT-6 Astra，外部记录|10|10|10|4|10|44|153.52|8.575|
|官方 JAX π0.5|10|10|7|10|10|47|4.40|4.40|
|Ora 语言端，关思考|8|9|8|7|9|41|4.65|4.65|
|Ora 语言端，开思考|7|9|8|7|8|39|5.70|5.70|
|Qwen4，关思考|8|8|8|8|9|41|4.80|4.80|
|Qwen4，开思考|8|8|5|6|8|35|4.75|4.75|
|Qwen4，追加新版动作网络，关思考|10|10|10|10|9|49|4.70|4.70|
|Qwen4，追加新版动作网络，开思考|10|9|8|9|10|46|4.83|4.825|

π0.5 和 Astra 同时满足条件的有 41 次。只看这 41 次，π0.5 真实时间中位数 4.35 秒，Astra 为 149.16 秒，Astra 的模拟时间为 8.45 秒。另有 6 次只有 π0.5 做成，3 次只有 Astra 做成。直接读全样本里的平均速度倍数会忽略这些差异。

Astra 成功试次的真实耗时范围为 77.36 至 274.71 秒。逐次把计时表各项工具用时相加，中位数 8.26 秒。逐次从整次运行扣除该合计后，中位剩余 145.47 秒。余下时间还包括服务和评测开销，不能把它当成解码时间。原始 episode_metrics 中 tool_requests 中位数为 15.5，带时间的 tool_timing 记录条数中位数为 11.5，两种记录口径不同。未将同一时间内的不同操作视作独立的推理次数。

## 再看本地要多久能真正松手

每行 50 次。稳定时间中位数只计成功。平均时间把 12 秒内未放稳的尝试都记为 12 秒。同题耗时比先按每个共同完成的任务与 π0.5 相除再取中位数。最后一列是成功后再等 2.5 秒，末尾仍满足严格条件的次数。

|方法|12 秒内放稳|成功秒|含失败平均秒|同题中位比|共同完成|再等后仍通过|
|---|---:|---:|---:|---:|---:|---:|
|官方 JAX π0.5|47|5.10|5.97|1.000|47|43|
|Ora，关思考|41|5.30|6.73|1.031|39|37|
|Ora，开思考|39|6.55|7.74|1.224|36|36|
|Qwen4，关思考|40|5.45|6.94|1.062|38|38|
|Qwen4，开思考|35|5.50|7.53|1.068|34|33|
|Qwen4，追加新版，关思考|48|5.48|5.81|1.061|45|41|
|Qwen4，追加新版，开思考|46|5.60|6.21|1.071|44|42|

[Amazon Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16) 使用 Qwen3.5-9B 语言权重。它和 Qwen4-35B-A3B-FP8 用同一套旧动作网络，各自读出。原生 Ora 双臂没有在这里运行。两行追加试验用了[改变起手姿势分布后训练的版本](arm.md)，未列入原先锁定的比较。所有带语言读出的试次都及时选中了正确目标。开思考的各行都在选好去向前开始动作，关思考则先得到完整决定，动作端接收到的时刻与途中路径不同。**在直接目标上，差异来自执行，无法据此判定关掉思考也能解复杂题。**

本地的 350 次运行共 59,478 步，23 步的物理计算越过该步预算。都计入结果。从初态按原命令回放核验了每一步物理状态与判定。没有为 Astra 补出缺失的放稳分数。

## 复算

[Agent as Policy](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/blob/0286d531c69037c3a23f25784cc010a58eb20375/README.md) 的仿真数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。此处抽取选定试次的指令、任务索引、起始关节、文件摘要和数值，运行时间保留到微秒，重算分组与时间。不分发图像、对话和轨迹。

~~~bash
set -euo pipefail
python anchor.py matched_runs.json.gz | cmp - matched_metrics.json
# 如已取得原始的 collect-0000 到 collect-0010 文件
python astra_source.py reconstructed.json --collect "$libero_meta"
cmp reconstructed.json astra_public.json
~~~

按[复现说明](main_reproduce.md)配置环境、read1、orabase1 及模型，切换语言模型时也切换私有实例。另按[起手实验](arm.md)重建 nom96vary。当前目录为实验数据目录。

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TEMPO_SAVE_INPUTS=1
export TEMPO_ORA=0 TEMPO_QUESTION=brief
"$LP" "$src/matched.py" matq --weights routeall/12000.pt --readout read1.npz
"$LP" "$src/matched.py" matv --weights nom96vary/6500.pt --readout read1.npz
export TEMPO_ORA=1 TEMPO_QUESTION=base
"$LP" "$src/matched.py" mato --weights routeall/12000.pt --readout orabase1.npz
# 切到原版 OpenPI 的 PI_PY、PI_PATH 和 OPENPI_LIBERO
unset TEMPO_ORA
"$LP" "$src/matched.py" matp
"$LP" "$src/replay.py" audit matq mato matp matv
python "$src/anchor.py" local.gz --root . --extra
python "$src/anchor.py" local.gz
~~~
