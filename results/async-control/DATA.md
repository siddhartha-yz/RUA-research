# 数据口径

[结果概览](README.md) · [视频索引](VIDEOS.md)

所有记录来自仿真。空白表示无记录或不适用。时间默认以秒表示，`_ms` 为毫秒。每一次尝试单独计时，没有把多个并行请求时长相加当作整局用时。`success` 使用所在实验的判据。不同目录存在相同轨迹的派生表，不能把行数相加作为总样本数。

## 逐局与逐事件

| 路径 | 键和内容 |
|---|---|
| [early](early/) | `cohort,seed,mode`。`pilot` 与 `retry` 用开发布局 4，正式两批为 `paired` 和 `confirm`。`base` 放红块到左盘，`redirect` 抓起后改为红右黄左。程序按动作推进仿真。`sim_s` 为仿真时间，`inference_s` 为推理统计，二者不构成实测整局墙钟。`actions.csv` 的 `reused` 表示两分支共享的前缀回复。首次与复测之间修正了空格解析及共用首帧的处理。 |
| [response](response/) | `seed,config`。D 直接根据图与指令给点，U 可拆为定位、目的地方向和视觉判断。数字为可用模型实例数。`stable` 无干预，其余 48 个布局测试途中改道。`fixed-subset.csv` 从首次接令起计，和含准备或记录开销的统计分开。`3159.csv` 是 U4 的任务问题摘要、返回动作和合并情况，`lane` 为图中的逻辑分路。 |
| [branch](branch/) | 两个实例按需 `on_demand` 或预先 `anticipate` 判断四种灯光下去哪一边。`switch` 是 48 个需转向的布局，`irrelevant` 与 `revision` 属于其他条件。提前生成的选择需由实际观测触发。 |
| [sequence](sequence/) | `seed,config`。7200–7247 各评测四种方式。`part` 为 A–D，`id` 为记录内请求编号。`attempt_s` 为实际时长，`settled_s` 为另一个物理端点，`capped_s` 把失败记满 36 秒，`wait_s` 为执行器等待。`calls.csv` 给出取图、发出、流式输出、返回、复核及采纳时间。`status` 区分采纳、遮挡、截断、刷新时不一致等。`geometry.csv` 的更严格几何复核和 `sensitivity.json` 不改原分。`development-7153.csv` 是独立开发示例。 |
| [recheck](recheck/) | 原 93 个三分支快照的事后统计。顺序 A 自然结束，B 识别到动作意图时停止思考，C 组内重排截断位置。分层相互重合，单位是快照。`tick` 为控制步。 |

### 怎么读早期响应时间

早期 300 局和 192 局的 `motion_ms` 从外部干预起算，手腕沿新方向累计移动 6 毫米，最近 40 毫秒仍推进至少 2 毫米，并保持夹持才确认。`decision_ms` 到目标采纳即止。`valid` 还要求原方向符合条件、无误释放和过期提交并且任务成功。`cost_ms` 对未有效纠正或超时的干预记满 1,500 毫秒。连续口令从最后一条起算。

两个 `events.csv` 使用本局首次发出指令为零点，预备事件可为负。`id` 和 `support` 可把提议关联回一条或多条请求。`rev` 用于区分指令版本。`REDACTED` 标记超出动作语法的文本，空白表示没有该字段或没有内容。只保留相对时刻、编号、状态、数值和允许的动作。事件表舍弃调试内容，不适合重放所有内部状态。

## LIBERO

任务为 `libero_spatial` 编号 2，初态编号从零计。两路相机分别提供外部、腕部视图。模型提前加载，未在这批数据上训练。选择的是历史 PEAR 记录表现好的单题。同步评测在推理期间不推进物理，连续评测在等待时发送保持控制。二者的墙钟起点和动作语义不同。连续评测每次最多 600 秒或 220 个实际动作步，保持步也推进物理、计入墙钟，但不占动作步数。另列 11 秒内完成数，以区分延长时钟和严格的 220 个实时步。

| 配置 | 模型与输入 | 输出与接续 |
|---|---|---|
| `qwen` | 单个 Qwen4-35B-A3B-FP8。任务、两张 512×512 图、末端六维读数与夹爪宽度、近期对话。low，温度 0。 | 最终回复解析为一条 JSON 相对运动目标。每次一条在途请求，伺服完成或受阻后更新观测。 |
| `pear` | Qwen3.8-27B-PEAR，具身任务专门训练过的权重。输入与单路 Qwen4 采用同一套协议。温度 1，top-p 0.95。 | 同一动作解析器。两个 RUA 在连续评测中都启用思考，每次上限 8,192 个输出词元。某次解析失败可能有多种原因，记录不足以还原具体措辞。 |
| `pi` | RLinf π0.5 LIBERO SFT。任务和两张 256×256 图，适配器打包本体读数。 | 原生 7 维动作。五次积分，取前五步，用完再请求。 |
| `r1` | 同一 π0.5 权重，观察到停等版部分结果后另行补测的连续预测配置。 | 零初始噪声、单次 Euler 更新、十步预测。执行三步后尝试预测，按已执行步数跳过过期前缀。至多一条在途请求。 |

### 读取记录的顺序

1. [实时逐局](libero/live-episodes.csv) 的 `wall`、`setup`、`active_sec` 与 `holding_sec` 分列接令后墙钟、准备、执行与保持。终止于成功、解析失败、步数限制或超时。`live-summary.json` 列出 PEAR 中断和未启动的初态。
2. 以 `kind,trial_id,turn` 连接 [实时请求](libero/live-requests.csv) 与 [本体观测和提议](libero/live-control-inputs.csv)。`turn` 从零计，视频编号从一计。`requested` 为请求时刻，`reply` 为返回，`dispatch` 为实际接入。空值不代表零延迟。`observed_` 与 `dispatch_` 为观测时和下发时的状态，`proposal_` 为解析出的 RUA 增量，位移以厘米、旋转以弧度表示，夹爪使用增量的符号决定方向。流式耗时包含调度与传输。
3. [π0.5 提议](libero/live-pi-proposals.csv) 给出保留的预测动作块，可能部分或全部未执行。[控制步](libero/live-controls.csv.gz) 是 gzip 压缩的 CSV。`step` 从零计，`start,measured,end,sim` 依次为步骤开始、物理调用返回、节拍结束和仿真时刻。`moving` 指是否执行模型动作，保持时物体仍会动。`u0` 到 `u6` 为给模拟器的控制向量。R1 的 `owner_turn,owner_offset` 对应预测块和块内步，负偏移表示保持。
4. [同步配对](libero/sync-paired.csv) 按 `trial_id` 匹配 [π0.5](libero/pi.csv) 和 [PEAR](libero/pear.csv)。各自 `wall` 含复位。`pi-calls.csv` 和 `pear_actions.csv` 分别记录请求与动作，后者轮次从一计。`sync-controls.csv` 给出 π0.5 执行和历史 PEAR 复放的数值控制。`neso.csv` 属于更早的单独记录。
5. [接触审核](libero/verified-contacts.csv) 保留当步环境判据与重新计算几何后的判据。`goal_gripper_contact` 表示存在接触，不能推断是否抓稳。`landing*.csv` 是终点位置的派生表。[观测到执行](libero/observation-to-action.csv) 与 [搬运对齐](libero/carry-alignment.csv) 是既有轨迹分析。`sync-archive` 指历史同步 PEAR。
6. [ideal-timing.csv](libero/ideal-timing.csv) 和名称含 `hypothetical`、`theoretical` 的列为理想化的时间重排，包括假定能提前知道以后动作的情况。未在环境中执行，不是实测加速结果。

## 复核范围

[校验表](SHA256SUMS) 覆盖本目录中除它自身外的文件。[视频清单](videos.csv) 单列公开附件的摘要、字节数、帧数、时长。运行 [核对脚本](verify.py) 不访问网络，不调用模型或仿真器。该脚本检查归档的一致性、配对和计时，不会从原始传感器重新判断任务。
