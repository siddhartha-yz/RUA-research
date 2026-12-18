# LIBERO-OmniDuplex 的时间轴、配对与评测协议

2026-12-19 · 独立数据审计 · [上游数据快照](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949) · [索引统计](evidence.json) · [分片抽样](shards.json) · [样例核对](streams.json) · [全部配对](pairs.json) · [全部评测场景](cases.json)

**使用这份数据训练在线控制策略时，有三处时间容易混淆。** 控制每 100 ms 一步，但记录的双视角画面通常隔约 1 秒才更新。用户说清新目标时，两条示范可能还在执行相同的命令。默认评测在模型计算时冻结仿真，无法据此判断模型能否赶上连续运行的环境。

本目录报告公开数据上的核验结果。未训练或评测任何策略，不含模型成功率、吞吐或机器人实测反应时间。

## 1　画面、动作和推理各用哪一个时钟

| 范围 | 读取到的事实 | 对评测的影响 |
|---|---|---|
| 全部 224,851 个索引窗口 | 所有决策起点都能被 10 整除，跨度均为 10 个控制步 | 默认索引把动作按秒分组。可以另采样起点，但不会增加新的相机信息 |
| 每个训练分片的第一条轨迹，共 44 条 | 44 条均为 10 Hz 控制。直接读取 `rgb.npz`，38 条的相邻图像严格相隔 10 个控制步，另 6 条在整秒外还有少量图像 | 按 `ticks` 取不晚于决策时间的最近一帧。没有图像时应保留缺失标记，不能拿未来第一帧补齐 |
| [上游预览说明](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/preview/README.md) | 10 Hz 预览使用模拟器状态重新渲染，1 Hz 预览使用采集到的策略观测 | 不应将预览视频帧率标成训练相机帧率 |
| [评测配置 v1](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/benchmark/eval_profile_v1.yaml) | 仿真物理步 20 Hz，`freeze_sim_during_inference: true`，同时记录墙钟时间，交接片段为 1 秒 | 取消暂停会改变分布和计分条件，连续实时时钟的成绩需要另列 |

这是按分片顺序选取的确定性样本。不能按 38/44 估计全库频率分布。样本中 18 条首帧位于第 10 步，26 条位于第 0 步。在 `train-00000` 的首条轨迹中，图像时刻从 `0, 7, 10, 20, 30` 开始。仅用帧序号乘 10 会错位。带额外图像的 6 条轨迹的 `sampling_hz` 字段缺失，JSON 汇总中的 `null` 对应这个情况。

## 2　全部 2,562 对分支何时分化

这次按训练清单抽出含配对的全部 24 个 core 分片，核过每个 tar 的 SHA-256，读取 6,000 条轨迹的 RGB 时间戳，直接比较 [配对统计](pairs.json) 所用的逐步数组和录音。这里覆盖全部**有标注的配对**。另外 20 个分片的 4,000 条单路工作流未做同等核验。

以 24 kHz 采样点的整数值计算。令 $s$ 是干预事件的 `determination_sample`，$k_f$ 是标注的 `physics_fork_tick`。**全部 2,562 对**的 $s$ 都等于该事件的 `voice_offset_sample`，且严格满足

$$
k_f=10\left(\left\lceil s/24000\right\rceil+1\right).
$$

即语音结束向上取整至秒后，整整再过一秒才到标注分叉点。这是该快照上实测到的规律。标注没有告诉我们人最早能在第几个词辨出意图。

分别对两支 `actions` 和 `executed_actions` 取最早一行，条件为任一维差的绝对值超过 $10^{-6}$。2,561 对两种数组均在分叉步首次分化。唯一例外来自 `paused_switch`，标注第 200 步，两个数组第 205 步才首次分化。下表用执行命令的首次差异时刻减去 $s/24000$，单位为秒，按对等权。

|干预|配对数|family 数|P05|中位数|P95|
|---|---:|---:|---:|---:|---:|
|direct_switch|759|759|1.006|1.230|1.903|
|multibranch_switch|378|126|1.016|1.398|1.958|
|paused_switch|741|741|1.044|1.503|1.928|
|paused_cancel|242|242|1.042|1.545|1.950|
|pause_resume|253|253|1.032|1.370|1.920|
|afterdone_same_object|189|189|1.054|1.479|1.958|
|合计|2,562|2,310|1.015|1.390|1.937|

最短 1.000083 s，最长 2.341042 s。没有一对在上述锚点后一秒内出现相异命令。这意味着在语音结束后的首个整秒上取 10 步的监督目标，两个分支仍然完全一样。只用这一窗口做行为克隆，无法直接监督模型在这段时间内根据新指令产生不同的执行命令。对模型内部的意图更新、最优控制时机、闭环反应时间和上游延迟档位得分，均不能从中直接下结论。官方延迟事件还取决于实际完成的物理或语音里程碑。

**画面供给**　在这 6,000 条中，5,520 条相邻 RGB 采样严格相隔 10 步。所有相邻间隔都不超过 10 步。5,505 条首帧在第 10 步，495 条在第 0 步。总共 122,603 个采集时刻、1,269,170 个执行步。仅用默认示范无法还原其间真实看见的每一帧。

### 分叉点能不能只靠视觉和自身状态区分两支

对所有配对复算上游的前缀摘要并做分支间比较。逐项覆盖分叉步前的动作和执行命令、截至分叉步的本体与仿真状态、RGB 图像和采样步，以及截至独立音频分叉点的两路 PCM。以上字段全部匹配。未重算两个文本摘要。继续比到物理分叉步对应的音频边界时，所有配对的用户录音均不同、机器人录音均相同。分叉步都有新 RGB，随后含当步的 10 步两支监督掩码均有效。

因此可以在不训练策略的前提下，给出一个与后续实验直接相关的误差下界。对一个只看上述视觉、自身状态、历史执行和自身 PCM 的预测器，两支输入 $x$ 相同。排除用户音频、文字、分支编号、元数据、下游动作和任何泄漏分支的旁路。以 2,562 对等权、每对两支等概率采样，重复的参考分支也按对计入。令 $a,b$ 是从分叉步起 $H$ 步的未归一化 7 维动作标签，$p$ 是仅据 $x$ 作出的一次开环预测。对每一对都有

$$
\frac{\|p-a\|^2+\|p-b\|^2}{2\cdot7H}
=\frac{\|p-(a+b)/2\|^2}{7H}+\frac{\|a-b\|^2}{28H}.
$$

取第二项的经验平均，单步每元素 MSE 至少 **0.0217204108**，十步至少 **0.0535879797**。随机输出但不依赖分支的预测器对随机性取期望也满足同一下界。换归一化、换采样权重、允许中途再观测或按多次采样择优都要重算。数值不对应米、成功率或策略误差实测。达不到下界以下不能断言模型没有听指令，若明显低于下界则优先检查信息来源和评估协议。

### 680 个评测案例有多少真的打断了回答

逐一读取 [680 个公开场景定义](cases.json)，共 2,280 个事件，`t_det_sample` 均等于 `voice_offset_sample`。640 个案例安排事实问答，问题按原文去重后只有 51 种，其中 40 种跨不同机器人任务重复。同一问题在全部出现位置都只有一套可接受答案列表。带 `interrupts_answer` 标记的案例共 200 个，其中暂停 120、恢复 40、直接换目标 40。最后 40 个仅覆盖 10 个 `base_id` 和 10 种绑定初态的哈希。它们是任务脚本，实际运行是否触发及是否打断了正在说话的模型还需看日志。

这批数据适合验证听令、行动、回答与打断的配合。单凭事实问答分数，不能证明控制决策依赖持续推理。建议对直接换目标的子集分别记录计划事件、实际触发、响应、误触发和最终成功，按初态聚类。要验证视觉证据能否更新推理，还需另设只有新画面能消除歧义的任务。

### 先前的 7 对样例

对 [sample](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949/sample) 中 12 条轨迹、5 个 family 的全部 7 对分支进行对齐。使用干预分支标注的 `determination_sample / 24000` 作为数据标注的时刻。逐维比较两支 `executed_actions`，第一次有任意维绝对差大于 $10^{-6}$ 的控制步记为 $k$。表中间隔为 $k/10-t_\mathrm{det}$，取三位小数。

| 干预类型 | 标注时刻（秒） | 首个不同控制步 | 间隔（秒） |
|---|---:|---:|---:|
| 同前缀多分支切换 1 | 8.413 | 100 | 1.587 |
| 同前缀多分支切换 2 | 8.693 | 100 | 1.307 |
| 同前缀多分支切换 3 | 8.993 | 100 | 1.007 |
| 直接切换 | 4.917 | 60 | 1.083 |
| 暂停后取消 | 11.681 | 130 | 1.319 |
| 暂停与恢复 | 11.130 | 130 | 1.870 |
| 暂停后切换 | 18.301 | 200 | 1.699 |

这 7 对中，在声明分叉点之前，两支的示范动作、执行命令逐元素相等，本体状态相等至分叉点。两支在分叉步的动作掩码都有效，示范动作与执行命令各自第一次跨分支出现差异的时刻都与声明的分叉步吻合。检验范围不含配对音频、全量 RGB 字节和模拟器状态的逐项哈希复算。

**这段时间只描述两条记录何时出现不同命令。** 如果新旧任务的前半段运动相同，保持这段运动完全可能是正确行为。它不能直接衡量人或模型反应有多快，也不能把所有差异都视作无效等待。前 3 行共享同一个参考分支，7 行不独立。全量清单中 2,562 个物理分叉点都在整秒，音频前缀分叉点与指令可辨时刻定义不同，不能用前者推算全库的上述间隔。

## 3　样本数、划分和统计单位

- 训练有 10,000 条轨迹、7,438 个 family、2,562 对分支，配对来自 2,310 个 family，全部在最初的 6,000 条中。后续 4,000 条 workflow 轨迹没有标注配对。
- 按 `(task_key, scene.demo_id)` 分组有 1,755 个键，其中 1,654 个出现在多个 family，最多一个键关联 41 个 family。每个 family 只对应一个这样的键。它是来源标识，无法单凭键相同断言轨迹字节相同。内部验证可按此分组，同时检查初态与前缀，减少由共同来源带来的过拟合。
- 评测 680 个案例来自 170 个 `base_id`，每个 4 个变体，17 个工作流各 40 例。直接换目标 120 例来自 30 个基础实例。比较两个策略时先在同一基础实例内配对，置信区间按基础实例聚类。
- 训练和评测的 `task_key` 均为相同 40 个。训练 117 个、评测 17 个 `source_program` 标识没有交集。评测话术和脚本均标未见，声音已见和未见各 340 例。这里支持测试组合、表达和说话人变化，单凭这些划分无法声称新物体或全新技能泛化。

## 4　复核方法

要求 Python 3.11 或更新版本。本次核验使用 Python 3.12。下列命令在本目录运行，只读取公开数据并将复算结果写入新目录。最初的抽样核验需要数百 MB 网络流量。`audit.py` 仅依赖标准库，后两步需要 Hugging Face 端支持 HTTP Range。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy h5py requests
mkdir -p check
.venv/bin/python audit.py --cache check/cache > check/evidence.json
.venv/bin/python shard_check.py > check/shards.json
cmp shards.json check/shards.json
.venv/bin/python verify_streams.py > check/streams.json
cmp evidence.json check/evidence.json
cmp streams.json check/streams.json
```

[audit.py](audit.py) 读取 train、benchmark 清单，训练窗口索引与评测配置，输出源文件 SHA-256。[shard_check.py](shard_check.py) 按固定版本的 44 个 tar 文件取首条 episode 元数据。[verify_streams.py](verify_streams.py) 依照已核对的 [shards.json](shards.json) 读取首条 RGB 文件的时间戳，另读 12 条 sample 轨迹的 HDF5 和事件信息，输出内容摘要及时间差。所有检查默认开启 Python 断言。完整训练分片约 45.18 GiB，此处未执行全库 `dupla verify`。SDK 的 [格式约定](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/sdk/FORMAT.md) 和 [验证指南](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/sdk/SDK_GUIDE.md) 说明了更完整的检查范围。

**全量配对与评测核验**　[cases.py](cases.py) 读取公开评测声明文件和全部场景 JSON，按清单顺序汇总摘要，不输出问句和答案。[pairs.py](pairs.py) 首次下载约 24.27 GiB，逐个分片校验后只留中间测量值，建议预留至少 2 GiB 临时磁盘及数 GiB 可用内存。已有原始分片时可将 `--download` 换成 `--shard-dir /path/to/shards`。如需从头验证请使用空的工作目录，断点续跑会信任本地已存在的测量值。

```bash
.venv/bin/python cases.py --cache check/eval > check/cases.json
cmp cases.json check/cases.json
.venv/bin/python pairs.py --work check/core --download > check/pairs.json
cmp pairs.json check/pairs.json
.venv/bin/python pairs.py --work check/core --summarize-only > check/resummary.json
cmp pairs.json check/resummary.json
```

**来源与许可**　统计和时间戳依据下列公开材料提取和重算。habaniu 发布的 [LIBERO-OmniDuplex, 2026](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/README.md)，数据依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。原始任务来自 [Liu 等，LIBERO, 2023](https://github.com/Lifelong-Robot-Learning/LIBERO)。语音使用 CosyVoice2、VCTK、LibriTTS、AISHELL-1 与 ELLSA 的资源，详见上游署名和许可。本目录没有重新分发原始画面、音频或完整轨迹。
