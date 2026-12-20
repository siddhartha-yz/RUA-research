# Ora 的手还在动时，下一组动作已经请求了吗

[逐次查看双臂与请求时间线，下载后打开](overlap.html) · [真机任务总耗时](task_time.md) · [Ora 的训练和控制方式](ora.md) · [匿名逐次计时](results/action_overlap.json)

**Ora 的底模是 [Qwen/Qwen3.5-9B](https://huggingface.co/Amazon-FAR/Ora-BF16)。这批 RoboColosseum 中能核对请求时刻的 11 次 Ora 运行都启用了动作执行与下次请求重叠的调度。** 上一批动作可以撑约 167 毫秒。新请求的往返时间中位数为 519 毫秒，最快一次也要 446 毫秒。下一批来不及接上。

对前一次统计需要更正一点。**92.4% 是从观测就绪到客户端拿到动作这些时段合计占整轮时间的比例。不能据此说手停了 92.4% 的时间。** 各任务的累计时间没有变化。

## 一次实测

把面包片放进盘子。对应[公开评测编号 a10b9e](https://robocolosseum.ai/api/eval/review/assignments/ev_76efd2c1949a3937f96b2517baa10b9e/datasets)。选公开数据顺序中第一个具备完整事件的 Ora 尝试，取开场拿到初始五步以后的第一次请求。以第 1 步实际下发为零点。

| 经过时间 | 事件 |
|---:|---|
| 0 ms | 下发第 1 步 |
| **12.5 ms** | **发出下一组请求** |
| 34.3、68.9、100.5、133.6 ms | 陆续下发第 2 至 5 步 |
| 166.9 ms | 维持 30 Hz 的话，该下发第 6 步了 |
| 460.2 ms | 客户端收到新结果 |
| 498.5 ms | 实际下发第 6 步 |

这次机械臂仍在执行前一组，客户端就发出了请求。系统本来可以用中间约 154 毫秒等结果。这一轮往返实际用了 447.7 毫秒。返回结果和下发命令之间也有开销。只数模型在 GPU 上跑了多久，解释不了整个过程。

## 三个模型各自如何调度

比较同一台机器人计时的请求和双臂命令时间。每次尝试的第一个请求没有上一组动作，统计时去掉。π0.5 与 Ora 同题 6 次，GR00T 与 Ora 同题 5 次，共 11 对、22 轮。表中的分母是后续请求数。相邻请求有强相关性，不能把这些数字当成独立任务数。

| 模型 | 上一组最后一步前就发出下次请求 | 发出请求相对上一组最后一步的中位时差 | 请求到返回中位数 | 最后一步到下一组第 1 步中位间隔 |
|---|---:|---:|---:|---:|
| Ora | 1,590 / 1,590 | 提前 127.3 ms | 518.7 ms | 431.6 ms |
| π0.5 | 0 / 156 | 晚 35.0 ms | 207.0 ms | 245.1 ms |
| GR00T N1.7 | 0 / 245 | 晚 34.3 ms | 205.0 ms | 240.2 ms |

- Ora 有 1,589 次在第 1 步与第 2 步之间发起请求，1 次在第 2 步与第 3 步之间发起。按观测就绪而非请求发起的时刻重数，或者只取左臂、只取右臂，是否早于最后一步的结论都没变。
- 把上一组最后一步加上 1/30 秒当作下一步理想下发时刻，1,590 次结果均晚到，中位晚约 359 毫秒。这里计算的是每次自己的时差，再取中位数。此次假设只用于衡量能否接上 30 Hz。服务端完成推理的时刻未知。
- 有 1 次拿到结果后任务结束，没有下发下一组。所以实际跨组间隔能算 1,589 个。**431.6 毫秒包括正常需要的 33.3 毫秒**，也包括收到响应后到发出下一组第一步之间的时间。相邻两组第 1 步的中位间隔为 566.1 毫秒。
- 全体 64 份可查 Ora 记录的运行配置名为 `rl169-yam-linear-fp8-20261204`。没有文件哈希证明该版本等同于公开 FP8 权重。另 53 份缺少请求和命令事件的联合记录，其中包含与 Astra 的全部可计时对照。它们能显示每五步之间存在间隔，无法由此判断请求是先发还是后发。RoboCurve 另有一套环境，120 份摘要也没有提供同样的联合证据。

## 机械臂究竟有没有停

同一目标可能被底层控制器反复发送，机械臂也可能在下发新目标前继续移动。为此又检查了 11 次 Ora 的末端位置反馈。每次后续请求发出后，取最早落在请求区间内的连续 100 毫秒，再取返回前最后一个完整的 100 毫秒。每个窗口各算左右末端三维净位移，取较大的一个。

| 窗口 | 1,590 次净位移的中位数 |
|---|---:|
| 请求刚发出 | 2.47 mm |
| 响应快返回 | 0.34 mm |

1,396 次后窗位移较小。按每轮任务分开看，11 轮的后窗中位数都更小。这支持动作往往在等待后段减缓。末端净位移不覆盖夹爪开合、原地转动或回到原点的运动。没有把小位移算成完全静止，也没有根据这些数据单独判定减速由哪个环节造成。

## 为什么读通用客户端会看反

[RoboColosseum 在 12 月 7 日公开的通用循环](https://github.com/RoboColosseum/robocolosseum-client/blob/9b71d641665f742201d85d833c8fff94c51341af/src/colosseum_client/evaluation.py#L534-L613)每步读取一次传感器。动作数组耗尽后才调用 `client.infer`，返回再继续。这里有两个容易混淆的地方。读取传感器不表示把这份数据发给模型，Python 的 `await` 允许事件循环处理别的工作，但同一循环内后面的动作仍要等结果。

这能解释 π0.5 和 GR00T 的请求顺序。**直接将这段通用循环套到 Ora 上，会与实际日志冲突。** 公开记录没有唯一指定运行时所用的代码提交、适配层实现及服务器内部时序。能确定客户端请求与控制重叠，不能确定服务器在这段时间内何时启动 GPU 计算，也不能把慢全部归因于评测平台或底模。

## Ora 到底在哪一层并行

1. **机器人执行和请求下一组动作可以并行。** [官方模型卡](https://huggingface.co/Amazon-FAR/Ora-BF16)将直接底模列为 `Qwen/Qwen3.5-9B`。[原生控制说明](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/docs/workflows/trt-inference.md#L24-L28)指出，在第 t 步看到画面，预测第 t+5 到 t+9 步。持续运行时 t 到 t+4 的命令来自前一轮。5 步以 30 Hz 下发，组周期约 166.7 毫秒。启动时需先拿到第一组。公开权重把[预测起点偏移和再次规划间隔](https://huggingface.co/Amazon-FAR/Ora-BF16/blob/88b958391af7f29bcbbd166727d104d45391b713/ora_config.json)都设为 5。
2. **运行环境决定能否重叠。** [原生调度器](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/server.py#L437-L450)检查[模型偏移和平台能力](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/server.py#L628-L631)。符合条件时，机器人端在[开始执行时就送出画面](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/station_server.py#L414-L457)，[调度器发送给模型](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/server.py#L805-L824)。连接较慢时需要留出传输和下发时间，167 毫秒不能全部拿来运行模型。代码还用[四个步间隔约 133 毫秒](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/server.py#L693-L698)估算提前一行交接时的预算。
3. **同一条长推理能否随时接收新画面，是另一个问题。** 公开服务的[观测入口](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/inference/streaming/session.py#L192-L224)在忙时保留一份最新待处理观测，[当前轮结束后才取下一份](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/inference/streaming/session.py#L309-L334)。[自动控制里的文字分支](https://github.com/amazon-far/Ora/blob/c7198cb8c6ff0d595ae7601c99a8643bfa03511e/ora/playground/server.py#L736-L745)还会重发同一帧。不能据此声称当前生成到一半的推理已读入后来的图像。
4. **时延取决于部署。** [作者公布的演示日志复算](ora.md)中，连续动作 3,515 段的观测至返回中位数为 106.1 毫秒。文字后接动作的 204 段为 269.3 毫秒。这里从观测时钟开始计时。与上表的请求时钟、设备、传输条件和选择的任务不完全相同，不宜拿两组数字相除估算底模的加速比。

## 复算依据

使用[任务时间检查](task_time.md)中有完整事件的 11 对。`meta/episodes/chunk-000/file-000.parquet` 的 `roboeval/shared` 提供[推理事件](https://github.com/RoboColosseum/robocolosseum-client/blob/9b71d641665f742201d85d833c8fff94c51341af/src/colosseum_client/roboeval_shared.py#L67-L80)，`sample_monotonic_s` 是客户端记录的请求时刻，`action_ready_monotonic_s` 是客户端拿到结果的时刻。`roboeval/actions` 的 [`sent_command`](https://github.com/RoboColosseum/robocolosseum-client/blob/9b71d641665f742201d85d833c8fff94c51341af/src/colosseum_client/roboeval.py#L438-L458) 是成功提交 SDK 命令后的记录。同一步可能重复收到，分别取左右臂第一次，再取两臂较晚的时刻。每个控制步均核对计划编号和组内序号。只在同一轮中按同一个时钟比较。位移来自 [30 Hz 物理反馈数据](https://github.com/RoboColosseum/robocolosseum-client/blob/9b71d641665f742201d85d833c8fff94c51341af/src/colosseum_client/training_delivery.py#L121-L134)的 `observation.eef_position`。窗口端点与请求边界最多相差一个采样间隔。

```bash
# 在当前目录离线核对并重新生成交互图
scratch=$(mktemp -d)
python3 action_overlap.py --html "$scratch/overlap.html"
cmp overlap.html "$scratch/overlap.html"

# 联网读取公开评测日志。复算不需要模型、图像或 GPU
uv run --with pyarrow python action_overlap.py "$scratch/cache" --fetch --out "$scratch/overlap.json"
cmp results/action_overlap.json "$scratch/overlap.json"
```

[采集和统计脚本](action_overlap.py) · [时间数据](results/action_overlap.json) · [交互图模板](overlap_template.html)
