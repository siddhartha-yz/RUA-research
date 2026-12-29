# RUA-Research · 让机械臂边推理边行动

[实验报告](results/qwen4-rolling/tempo/finish.md) · [四段对照录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/tempo-controls-2026-12-27) · [训练方法](results/qwen4-rolling/tempo/permit_learning.md) · [数据与复算](results/qwen4-rolling/tempo/finish_runs.md) · [Neso 与早期实验](HISTORY.md)

机械臂开局就知道要拿酒瓶，第二秒才收到决定放置位置的新图和问题。等 Qwen4 算清楚酒瓶该放哪儿，机械臂可能已经把它拿起来了。

本仓库记录了从 Neso 复现到 Qwen4 实时控制的 Robot-Use Agent 实验。笔者在 LIBERO 仿真里改写模型算出的中间结果，观察手会把物品放到哪里。再让仿真时钟持续走，测量提前伸手究竟能省多少时间。

## 改掉 Qwen4 算出的一个数字

Qwen4 先算出 Keith 花了 **85**。后来它才知道要跟 Fred 的 **82** 比，低于 82 就把酒瓶放到酒架，否则放到柜顶。笔者只改模型写下的个位数，一次减 4，一次加 4。**改成 81，酒瓶去了酒架。改成 89，酒瓶仍放在柜顶。**

[![三次回放的最终落点。把 85 改为 81，酒瓶去了酒架。保留 85 或改为 89，酒瓶都去了柜顶。](results/qwen4-rolling/tempo/figures/amount-replay.jpg)](https://github.com/siddhartha-yz/RUA-research/releases/tag/tempo-controls-2026-12-27)

*图取自 `cinTest.mp4` 第 13 秒。三栏的题面、图像和前 4 秒动作完全相同。下一题把比较对象换成 87，这次只有 89 会改变答案。*

[256 道账单题](results/qwen4-rolling/tempo/finish_amount.md)都按原题判分。改写后金额大小关系不变时，有 **119** 次在原目标放稳。大小关系翻转后，只剩 **39** 次。逐题看，**64 次从原目标换到另一处，反向只有 1 次**。这说明 Qwen4 的中间计算确实影响了这批任务的落点。16 道无法按规则编辑的题，两组都沿用原数，仍计入分母。

这是**固定时刻回放**。为了单独看决定对动作的影响，回放统一在第 4 秒把决定交给机械臂。有些决定在实测中要更晚才能算出来。不改数字、按真实耗时执行，账单题完成了 **103/256**。

## 实时控制的速度与成功率

另一组任务要求模型根据铁路或库存信息，以及第二秒出现的盘子颜色，决定拿什么、放到哪里。每行用同一批 **256 题**，共 32 种摆法，每种 8 个变体。从收到题目到正确抓取、放稳并松手，仿真全程不停表，失败计 12 秒。

| 策略 | 8 秒内完成 | 12 秒内完成 | 曾举错物品 | 平均总耗时 |
|---|---:|---:|---:|---:|
| Qwen4 分别决定抓取和放置 | 29 | **171** | 30 | 10.16 秒 |
| Qwen4 先靠近，确认后抓 | 73 | 167 | 35 | **9.68 秒** |
| Qwen4 先靠近，允许直接抓 | 74 | 129 | 105 | 9.93 秒 |
| π0.5 读原题 | 49 | 53 | 128 | 10.79 秒 |
| Ora 语言端接共用动作网络 | 0 | 6 | 34 | 11.98 秒 |
| π0.5 开局就给正确目标，仅作速度参照 | 222 | 244 | 0 | 6.09 秒 |

**提前 2.65 秒伸手，整道题平均只省了约半秒。** 对比前两行，首次运动的中位时间从 3.20 秒提前到 0.55 秒。8 秒内多完成 44 题，到 12 秒却少完成 4 题。即使只看开局就有足够信息决定拿什么的 128 题，第一次也只朝对了 67 次。

**过早闭爪容易抓错。** 对比第二、三行，允许直接抓，8 秒内只多完成 1 题，举错物品却多了 70 次。固定同一次推理和指令到达时刻再回放，最初朝错方向走的 120 题里，等确认再抓能做成 76 题，直接抓只能做成 31 题。[闭爪时机与反例](results/qwen4-rolling/tempo/finish_approach.md)

**两项[预设目标](results/qwen4-rolling/tempo/finish_plan.md)均未达到。** Qwen4 的最高成功率为 66.8%，目标是 90%。最快方案平均用时 9.68 秒，目标是已知答案的 π0.5 用时的 1.2 倍以内，即 7.31 秒。

π0.5 读原题时只看当前图像。Ora 只测了语言端配合共用的单臂动作网络。各组的输入、训练和运行批次有差异。[完整同题比较](results/qwen4-rolling/tempo/finish_pi.md)

## 从隐状态到动作

- **语言模型**　冻结 Qwen4-35B-A3B-FP8，在开局和第二秒各接收一组双相机画面。模型生成推理文字时，机械臂可以同时行动。
- **决策**　一个[线性层](results/qwen4-rolling/tempo/permit.py)每隔 8 个 token 读取最近 16 个隐状态的均值，分别判断何时可以靠近、抓取和放置。[训练时](results/qwen4-rolling/tempo/permit_learning.md)用最终目标监督，把不同发送时刻的收益按概率加权求和，无需逐个标注推理 token 对应哪一步动作。
- **执行**　[动作网络](results/qwen4-rolling/tempo/act.py)接收取放目标、当前图像和机械臂自身状态，不读账单或文字答案。控制频率为 20 Hz，每次预测 8 步、执行 4 步。[新的决定到达时](results/qwen4-rolling/tempo/permit_live.py)，可以撤掉还没执行的旧动作。

这套控制器只学过碗和酒瓶的五种取放组合。铁路与库存题中，成功率最高的 Qwen4 方案也只在 32 种摆法中的 2 种做对了全部八个变体。新物体、新动作和任意时刻改令的泛化能力仍待验证。

## 复算主要结果

从仓库根目录用 Bash 运行。以下命令从逐次记录重新计算实时成绩和落点变化，再与仓库里的汇总逐字节比对。复算无需 GPU 或模型权重，已用 Python 3.12 和 NumPy 2.5.5 验证。

```bash
set -eo pipefail
cd results/qwen4-rolling/tempo
python3 finish_check.py live | cmp - finish-live.json
python3 finish_check.py am27 | cmp - am27-check.json
python3 amount_stats.py am27-words.gz --physics am27-phys.gz | cmp - am27-effect.json
echo "三组统计一致"
```

[完整复算说明](results/qwen4-rolling/tempo/finish_runs.md)包含计时、配对统计和仿真重跑所需的环境。公开数据可用于复算，重新执行全部轨迹还需原始仿真存档和模型权重。[9,344 条轨迹的复核记录](results/qwen4-rolling/tempo/finish-audit.json)

## 其他实验

- [第二条消息到达后的两种推理方式](results/qwen4-rolling/tempo/finish_reveal.md) · 同样的 192 题，重读两条消息完成 137 题，接着原来的思考完成 112 题。
- [改令后，语言说对了，手却还在执行旧目标](results/qwen4-rolling/grip_decision.md) · [物品换位置后的失败](results/qwen4-rolling/coverage_study.md) · [Qwen4 实验索引](results/qwen4-rolling/README.md)
- [LIBERO-OmniDuplex 数据审计](results/omniduplex-audit/README.md) · [异步控制与整局计时](results/async-control/README.md) · [固定同一起点的复查实验](results/recheck_fork_v1/v1_main/paired_results.md)
- [Neso 复现、成功信号屏蔽、PEAR 与早期训练记录](HISTORY.md) · [原始配对数据](results/paired-100-report.json) · [实验脚本](scripts/)
