# LIBERO-OmniDuplex 的时间轴、配对与评测协议

2026-12-19 · 独立数据审计 · [上游数据快照](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949) · [索引统计](evidence.json) · [分片抽样](shards.json) · [实际时间戳和轨迹对比](streams.json)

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

## 2　语义确定后，示范什么时候改变动作

对 [sample](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949/sample) 中 12 条轨迹、5 个 family 的全部 7 对分支进行对齐。使用干预分支标注的 `determination_sample / 24000` 作为指令可辨时刻。逐维比较两支 `executed_actions`，第一次有任意维绝对差大于 $10^{-6}$ 的控制步记为 $k$。表中间隔为 $k/10-t_\mathrm{det}$，取三位小数。

| 干预类型 | 可辨时刻（秒） | 首个不同控制步 | 间隔（秒） |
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

要求 Python 3.10 或更新版本。本次核验使用 Python 3.12。下列命令在本目录运行，只读取公开数据并将复算结果写入新目录。首次运行需要数百 MB 网络流量。`audit.py` 仅依赖标准库，后两步需要 Hugging Face 端支持 HTTP Range。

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

**来源与许可**　统计和时间戳依据下列公开材料提取和重算。habaniu 发布的 [LIBERO-OmniDuplex, 2026](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/blob/2c073f829d3b058643badf22ac3abde4ae53d949/README.md)，数据依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。原始任务来自 [Liu 等，LIBERO, 2023](https://github.com/Lifelong-Robot-Learning/LIBERO)。语音使用 CosyVoice2、VCTK、LibriTTS、AISHELL-1 与 ELLSA 的资源，详见上游署名和许可。本目录没有重新分发原始画面、音频或完整轨迹。
