# 怎样核对训练抽样、换物与中途接管

[结果](coverage_study.md) · [最初设计](coverage_plan.md) · [几次追加对照](coverage_followup.md) · [逐条匿名数值](coverage_rows.json.gz) · [汇总](coverage_results.json)

## 复算公开数字

在本目录运行，Python 3.11 以上，需 NumPy。第一条重算并与保存的每个字段比较，包括样本、训练曝光次数、分组重采样区间、干预和接触事件。第二条生成单独的汇总。

```bash
OPENBLAS_NUM_THREADS=1 python coverage_stats.py --check
OPENBLAS_NUM_THREADS=1 python coverage_stats.py --out local-summary.json
OPENBLAS_NUM_THREADS=1 python coverage_view.py --out review.html
```

匿名数值可以复查统计口径。以下材料留在本地，包括完整转写、每张相机图、特征、完整控制和仿真状态序列、模型权重、服务配置。公开数字不能代替独立重新训练和物理复验。

第三条从相同记录生成独立的浏览器查看页，已在仓库提供[生成版](coverage_view.html)。在 GitHub 浏览文件时需先下载 HTML，再用浏览器打开。

### 文件字段

- `training.train` 是 453 对原始条目。按同一任务的同一示范编号生成匿名 `source`，同一份示范可能提供多个改令起点。`n` 是两条分支在分叉后的控制步数。`training.runs` 中每个模型每个种子按同一顺序存 `sample`，十列依次是分叉前、原令、改令三类窗口的抽取数，改令后第 0、1、2 步各自的抽取数，改令后前十步的合计，最后三列是第 0、1、2 步真正混入旧动作的次数。均为累计次数。第 0 步是读到改令之后、还没动的时刻。三种改抽样实验逐样本沿用原有分支抽取次数。
- `cases` 中 32 个编号对应 32 个不同初态和示范来源。`train` 为 19 个训练起点，`test` 为 8 个同初始任务新示范，`novel` 为 5 个留出初始任务。汇总里的 `test` 合并后两类。无第二句话的 `stay` 跑 60 步，有第二句话的 `go` 跑 140 步。`replay` 为原令和改令的示范重放，按各自记录时长跑。`assisted` 为提供一段正确动作后接管的 3 个附加条件，`forced` 是前多少步用示范。`contact_ms` 和 `contact_off_floor_ms` 三个数分别是第二件物体符合条件的 20 毫秒采样点数、最早、最晚时间。时间为仿真毫秒。后者只要求接触时脱离地板，不保证抓牢。`input_to_send_us` 与 `prepared_to_send_us` 分别从收到双视角画面和准备好动作头输入开始算到发出动作。是真实微秒，每条记录对应一拍。
- `start` 中每个模型的数组依次是 3 个训练种子、历史特征及年龄取存档或仿真、当前手臂状态取存档或仿真、当前图文取存档或在线或原图串行重算。数值是改令对第一条三维平移造成的改变，投影到示范差上再除以示范差的长度。手臂姿态、上条命令和噪声都不从未来读取。`matched` 依次比较存档与在线、存档与原图重算、原图重算与在线。每一对均有原令和改令。
- `offline` 只沿原示范的图像、手臂和已发命令走，输入后预测下一步。包含 34 条训练和 24 条留出换物示范。各模型有三份种子，每份内部已平均四个噪声。`alternative` 的 306 对保留两条不同的新要求。每份种子有四个值，分别让新要求参与最后一次、最后十次、全部十九次滚动计算，最后一列从纯噪声直接生成十个动作。前三列比较第一步，最后一列比较十步，均看七维动作。都没有让机械臂运动。
- `names` 只取下一件不同的 30 组三选一场景。每个场景三对比较按第 1 与 2 项、第 1 与 3 项、第 2 与 3 项排序。`same_place` 表示目标位置相同。`uniform` 和 `original` 是每个物名的语言端匹配标记。每种 `scores_*` 的维度依次为三个训练种子、两种措辞、三对、首步或十步、五个统计量。依次为按原顺序和交换顺序配对的平移均方误差、示范差的均方、模型差的均方、两个差相减的均方。用后者除以示范差的均方，再用一减去该值，得到相对完全无差异预测的误差降幅。负数表示更差。模型从同一噪声生成两条轨迹。
- `names.language` 按场景、措辞、三个回答开头和三个目标存放。0、1、2、3 分别表示首个物名是新物、第一件、其他已知物品或未匹配。开头的顺序见 [coverage_prompt.py](coverage_prompt.py)。`combination` 是第一件、两种新物和放置要求的组合编号。`known_categories` 表示两个目标类别是否都在 8 组追加训练样本中出现。`scores_category`、`scores_xy`、`scores_swapped` 分别是给类别、给相对位置、给错误位置。`scores_three` 也记录了给全零额外输入时的结果，两组逐值对过。
- `spatial.reference` 核对 90 条演示的物体持有记录、原任务判据和最后五个时刻的区域。`spatial.pairs` 中 `axis` 取 0 问左右、取 1 问上下，`lex_first_before` 表示按英文排序第一件的图像坐标是否较小。`gap` 是沿该轴的中心间隔，`vis` 为两个目标中较少的可见像素数。每个问题按第一件候选的两个选项顺序、第二件候选的两个选项顺序存四组数。三个数依次为正确选项对错误选项的对数概率差、实际生成的首词是否正确（−1 表示未生成选项）、两项的总概率。均把有无前导空格的写法合并。
- `lighting` 保存原渲染和 linear 渲染的初态差异、修色后每拍读图的自主结果、每秒一次视觉更新的自主结果。模型后缀 `fast` 为每拍读图，`slow` 为每十拍一次。相机是双视角。仿真器始终等待本次计算完毕。
- `gap_mm` 是第一件的最终水平位置与开始时的距离。`height_mm` 是手指最后一次接触第一件时，它比起初高多少。两项均以毫米计。仅在示范和自主改令中测量。`layout_gap_mm` 中的两个数分别比较初始时的第一件、改口时的第二件与同组合训练均值。只有 `same_pair_training` 非零时才有参考意义。
- `carry` 另存 6 种已抓起第二件后交回控制的结果。每个场景还要和 `cases.assisted` 的原版及加强纠错版合在一起看。后缀 `target` 指交接后只说送第二件进篮，`old` 指交接后只说送第一件进篮。按实际要求的第二件计分，未更改裁判。
- `trace` 用原仿真初态重放固定命令，不在运行中更新预测。每个起点的两支各有一条全程监督标签，改令支另有三种模型各五种分量替换。`all`、`arm`、`xyz`、`rot`、`grip` 分别替换示范实际命令中的七维、前六维、平移、旋转、夹爪。`at_close_mm` 和 `at_second_mm` 分别是示范开始合爪抓第二件时、改令满 1 秒时手部位置与实际示范重放的距离。`rms_cmd_xyz` 和 `rms_label_xyz` 分别对比重放的平移命令与实际示范、监督标签的均方根差。
- `focus` 检查只抽 19 对换物的训练。每个起点依次列出历史、保持、改令的窗口总数，以及改令第 0 步的窗口数和其中真正混入旧动作的次数。保留 453 对版的归一化常数。`only2` 和 `only8` 对应 2,000 与 8,000 步。对照中 2,000 步那一组取自 `lighting`。所有方法都用 linear 纹理、每十拍更新一次图片。
- `schedule` 记录给定示范输入、固定模型预测、再开动仿真的结果。`roll` 每拍更新一次十条命令并执行第一条，`first` 每拍重算十轮只发一条，`block` 每秒重算十轮顺序发完十条。已在 `trace` 出现过的三组 `roll` 预测复用原有仿真。`replan` 是自主控制下的后两种计算方式，对照来自 `lighting` 和 `focus`。
- `feedback` 测试让机械臂使用自己产生的信息。前四种配置为 `demo`、`command`、`pose`、`both`，依次换上自己的上一条命令和手臂状态的四种组合。接下来六种的手臂输入全部来自自身。`initial`、`serial`、`frame` 用存档中的一张历史图，`past`、`pastserial`、`prefix` 用修色后重拍的十张历史图。每组三种依次用改口时的存档、原图重算、修色后重拍。满一秒后这十种都给示范的图文向量。`self` 是同一时限的自主控制，截取自 `focus`。`at_03s_mm`、`at_1s_mm` 为手部参考点与示范在 0.3、1 秒时相差的毫米数。
- `refresh` 在训练时替换 19 对样本刚分叉时的输入。`samepic`、`rendered` 分别使用同一张原图重算和修色后重拍。保留按起点记录的两支输入是否逐项相同，训练中抽到相关片段的次数和自主控制时手部与示范在 0 至 1 秒间的逐拍距离。对照是 `focus` 中的 `only8`。
- `cross` 只重新跑一秒。每个起点有保持与改令两支，每个数是满一秒手部位置离示范的毫米数，按 3 个训练种子 × 4 套权重 × 6 个当前图文向量来源排列，顺序在同名字段中。前三套权重与前三种测试输入组成 3 × 3 表。后面三列只换消息结束位置、只换图像区域、只取舍入到 FP16 的输入。
- `route` 比较从分叉开始、训练中每秒的图文向量都重拍重算的模型。`fullview` 是自主控制，`diagnostic` 是仅含训练起点的配对检查，比较满一秒以后给示范图文或实际图文，均用原示范长度。`one_second_cosine` 是满一秒时重绘示范和实际运行两张图对应的末行、八个区域的余弦相似度。和只换第一张图版一样，所有重拍都在训练时进行，未调用独立运行的任何未来数据。
- `reach` 在示范已放回第一件、尚未下令抓第二件的这段时间，只用示范替换平移三维（`xyz`），或只替换转动和夹爪（`other`）。`full_steps` 是前面几步完全用示范，`forced` 是从第几步起完全由模型负责。`gap` 是示范下令合爪当步、发出动作以前手的位置与示范相差的毫米数，`hold` 是这一拍的命令是否夹紧。两种已有对照取自 `cases.assisted.s2`。
- `cases.motion` 比较自主运行和三种接管之后 100、500、1,000 毫秒时手部位置与正确示范的距离，及前五条命令是否让夹爪闭合。自主运行和刚放下第一件就接管两组另有夹爪碰到其他物品的采样点数。确认是否碰到目标的两套实现必须一致。扣除篮子和原来手里拿着的物体，只查接管之后的时刻。
- 汇总的 `diff_and_95` 第一项是左减右，后两项为 10,000 次按来源重采样的 2.5% 和 97.5% 分位数。比率用 0 到 1 的单位。每个场景保留成对结果，未将训练种子和噪声当成独立示范。`exact_two_sided` 只用于同一组物理起点的二值结果，按两种方法结果不同的起点数做双边二项检验。无不一致样本时该值为 1，不能据此断言两种政策等价。未做多重比较校正。零成功时另看单组 Wilson 区间，重采样同一批零不反映总体可能上限。

- `batches` 每组的 `check` 顺序为逐项相等、FP16 存档相等、末行的余弦相似度、其余八行展平后的余弦相似度。`archive_matches` 列出具体哪些条件在 FP16 下能复现原存档。
- `unique` 沿用同一格式。下划线分开两种提交方法。字母只代表照片，三条请求的词元序列相同。每次只比中间的 X。
- `batch_action` 沿用 `cross` 的种子与权重顺序。每个 `errors` 的四列对应单条、两条相同、三条相同、三条中只改首尾照片。`between` 前三列分别为其余三种对单条在满一秒时手位置相差多少毫米，末列为两种三条批次之间的距离。
- `layers` 在八个起点上逐层比较。`diff` 的每条记录表示发生过变化的词元数、第一个变化的位置、其中在图像前和 72 个图像位置及图像后的位置数、相对二范数和最大绝对差。没有差异时首个位置记为 −1。路由编号不记大小差。
- `swap` 的 `answer` 依次为两张布局、两条指令和两个选项顺序，值的三列与 `spatial` 相同。`along_mm` 把两条指令间手的末端位移差投影到原来甲指向乙的单位向量，维度为三个模型（首步纠错、同起点三种要求、另给真实位置）× 三个训练种子 × 四个噪声 × 三种重放（原样、交换图和物理位置、只换物理位置）。后两种向正确方向分开时这个数为负。`expert_mm` 只重放原位的真实命令。`max_physical_mm` 比较原样与只换物理环境的手位置最大差。`change_mm` 比较两种换位时手的平均位移。


- `balance.rows` 沿用 `swap` 的顺序。两个模式分别把原位练两次、原位和换位各练一次。每个 `along_mm` 是模式 × 训练种子 × 噪声 × 两种布局的分离量。原位正数、换位负数表示方向正确。`contacts` 为重放两组示范动作时在原位和换位触碰过的对象。`used` 表示实际用于这次加训。
- `words` 将同一物理起点匹配到同任务、同一对物品同顺序的训练起点。六行分别为原样、恢复初令、恢复改令、恢复两句、只换图、图文全换。`sights.tags` 前八项按二进制 4、2、1 位分别恢复画面中的机械臂、两件目标、其余物品，后四项分别换外部图、腕部图、消息末行、图像八行。两组都沿用上述分离量顺序。
- `anchor` 包含首个训练种子的五个配置。每秒看新图为 `fullview`、`ticked`，只用首图为 `fixed`、`seconds`。每组前者按每秒清零的时间训练，后者连续计时。`stop` 用 `fullview` 的同一权重临时停图。`confirm` 里 `seed` 为 0 到 2，对应 20261219 到 20261221。变体 0 为第二、三种子原任务的两条分支。1 到 4 分别改为橙汁、布丁、烧烤酱、番茄沙司。5 互换标点写法，6 核对首种子的两次运行。在 1 到 4 中，`success` 仍检查原来的罐子，不能直接作为改名任务成功。正确物品要从 `objects.inside[variant]` 取，索引 0 是罐子。`hits`、`lifts` 为夹爪接触、接触且物品离地的 20 毫秒采样点数。`speed` 里 `switches` 是首次松开和其后首次闭合的命令编号，每步 0.1 秒。缺失值不填入原始行。
- `watch` 在每秒更新画面的轨迹上单独复读。每行 `asked` 依次为明确问放回后要拿什么、简短目标开头、询问最新要求中的新物品。0 至 5 依次代表番茄酱罐、橙汁、布丁、烧烤酱、番茄沙司、黄油，−1 为其他或未解析。`timeline` 只用第一种问法，`top` 对应直接接语言头的最高分词元编号。首图相同的训练种子复用同一问答。
- `relocate` 中 `original` 是原位，`swapped` 为换位后用真实新图控制，`replayed` 为换位后重放原位命令。原位问罐子的一条轨迹在四种替代物的配对中复用。`touch_ms`、`n_touch` 和 `in` 依次对应罐子和替代物的首次接触时间、接触点数、篮内稳定状态。`site_gap_mm` 对应两件原来摆放的两个地点。手在第一件最后一次脱离夹爪以后，按每 0.1 秒一个点算最小水平距离。


## 从训练和仿真重新跑

沿用[最初环境与数据准备](REPRODUCE.md)、[两个不同改令的串行特征](switch_reproduction.md)、[夹爪试验](grip_reproduce.md)。本轮使用冻结 Qwen4-35B-A3B-FP8，SGLang 1.0.0，Torch 2.14.1+cu130，Transformers 5.26.0，NumPy 2.3.5，Pillow 12.3.0，LIBERO 提交 `8f1084e3132a39270c3a13ebe37270a43ece2a01`，robosuite 1.4.1、MuJoCo 3.8.1。本轮每个 Qwen4 实例用一张驱动报告 49,140 MiB 的 RTX 4090，三个实例平分不同场景。标准 24 GiB 卡需要另做内存安排。首轮原训练的特征缓存和本轮主分析保持一致。重建旧缓存时，并发顺序、硬件和精度可导致数值变化。[已有串行与并发复查](switch.md)记录了这种风险。部分严格的数值断言用于核对本次存档，移植到不同硬件时应报告偏移。

### 一　训练与离线检验

以下命令假设当前目录为本项目代码，`I` 指向第一轮的 `prepared`、`embeddings`、`changed`、`plan.json` 所在目录。`A` 包含完整后段 `pack`、`tail`、`train_tail/full`。`X` 为之前串行重算的 `clean` 目录，含 `changed`、`prepared`、`serial` 和指向 `serial` 的 `alternatives`。路径均用绝对路径。`C` 为新的私有运行目录。示例按单进程顺序运行，不必同时占用多卡。

`Q4` 指向本地的 Qwen4 权重目录，统计输入长度时会读取处理器。`SHARDS` 放置[同一数据版本的原始分片](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/tree/2c073f829d3b058643badf22ac3abde4ae53d949/demonstrations/shards) `train-00006.tar` 至 `train-00011.tar`。下面两个重读原始数据的程序在读之前逐个核对 SHA-256。需 NumPy、h5py、Pillow、requests 及相邻的 [pairs.py](../omniduplex-audit/pairs.py)。`I/changed` 用于读取或缓存两个索引。重读是为了找回第一件在被夹起前的位置、三种目标所在的画面和物理真值。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$C/trainroot"
ln -s "$I/prepared" "$C/trainroot/prepared"
ln -s "$I/embeddings" "$C/trainroot/embeddings"
python grip_pairs.py --session "$I" --pack "$A/pack" --out "$C/reference"
python coverage_cases.py --reference "$C/reference" --prepared "$I/prepared" \
  --pack "$A/pack" --out "$C/input"
args=(--data "$I/prepared" --features "$I/embeddings" --pack "$A/pack" --tail "$A/tail")
python coverage_fit.py "${args[@]}" --archive "$A/train_tail/full" --out "$C/fit"
python coverage_change.py "${args[@]}" --out "$C/fit"
python coverage_focus.py "${args[@]}" --inp "$C/input" --fit "$C/fit"
python coverage_offline.py "${args[@]}" --inp "$C/input" --fit "$C/fit" \
  --out "$C/offline" --tags s2 w2 s8 w8 onset repair later
python coverage_choice.py --root "$X" --fit "$C/fit" --out "$C/choice"
python coverage_recapture.py --inp "$C/input" --prepared "$I/prepared" --out "$C/pictures"
python coverage_recapture.py --inp "$C/input" --model "$Q4" --lengths --out "$C/lengths.json"
python coverage_names.py --root "$X" --inp "$C/names_in"
python coverage_places.py --root "$C" --session "$I" --shards "$SHARDS"
python coverage_return.py --root "$C" --session "$I" --shards "$SHARDS"
```

原小模型和宽模型分别用 `w160` 和 `w512` 作训练目录，2,000 步与 8,000 步分别对应 `s2`、`s8` 和 `w2`、`w8`。另三组 `onset`、`repair`、`later` 见[追加设计](coverage_followup.md)。历史目录名中也有 `repair-种子`，它是本轮 `s2` 的原始权重。本轮简称为 `repair` 的模型扩大了第 0 步纠错次数。

### 二　分批自主控制与接管

`LP` 指向配置好 LIBERO、EGL、NumPy 和 Pillow 的仿真 Python，`Q4` 指向本地可信权重。服务端按 [grip_serve.sh](grip_serve.sh)及[前次说明](grip_reproduce.md)启动，设置独立的本机随机密钥、GPU 和端口。每个服务一次只接一个客户端，客户端沿用相同环境变量。下列每批对 `j=1,2,3` 分别执行。端口为 19385、19387、19389，采集目录分别为 `$C/worker$j/capture`。不要在不同服务之间共用采集目录。单卡可依次跑三份，使用各自的捕获目录重启服务。

```bash
# 服务与客户端各自使用相同的 j 和路径，密钥仅保留在私有进程环境中。
export GRIP_PORT=$((19383+2*j))
export Q4_JOINT_CAPTURE="$C/worker$j/capture"
mkdir -p "$Q4_JOINT_CAPTURE"
# 另一个终端在相同环境启动 bash grip_serve.sh，等服务就绪。
worker=(--model "$Q4" --capture "$Q4_JOINT_CAPTURE" --fit "$C/fit"
        --simulator "$LP" --inp "$C/input" --worker "$j")
python coverage_run.py "${worker[@]}" --dest "$C/tracks" --phase size --all-baselines
python coverage_recapture.py --model "$Q4" --capture "$Q4_JOINT_CAPTURE" \
  --inp "$C/input" --out "$C/same" --pictures "$C/pictures" --worker "$j"
python coverage_run.py "${worker[@]}" --dest "$C/tracks" --phase sampling
if [ "$j" = 3 ]; then
  python coverage_names.py --model "$Q4" --capture "$Q4_JOINT_CAPTURE" \
    --inp "$C/names_in" --out "$C/conditions"
fi
python coverage_handoff.py "${worker[@]}" --dest "$C/transfers" \
  --runs "$C/tracks" --archive "$C/tracks"
```

这里给出每一对都重新跑的路径。本次为保留历史对照，原权重的 13 对留出试验复用了[原记录](grip_decision.md)，并单独重算第 23 号的两条轨迹。重算和原来每条命令、物理状态、图片摘要和动作头接到的九行向量完全一致。故本次默认画面部分新跑 424 条，另读 26 条旧记录，只计 448 条独立配置下的轨迹。重复的两条不进入分母。选择复用时把 13 对原控制记录保存在 `archive/编号/s2go`、`s2stay`，按 `coverage_sources.retained` 找到原始特征，给 `coverage_sources.py` 和 `coverage_extract.py` 同时加上 `--grip`，给接管程序指定相应的 `--archive`，旧记录用 `coverage_score.py` 单独评到 `old`。首次操作更适合全部重跑。

以下只需运行一次。仿真端设好 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl` 与对应 GPU。`coverage_colors.py` 用默认设置与进程内临时的纹理设置各重放相同的物理轨迹，不改变共享安装。

```bash
score=(--inp "$C/input")
"$LP" coverage_score.py "${score[@]}" --runs "$C/demos" --out "$C/ref" --demo
"$LP" coverage_score.py "${score[@]}" --runs "$C/tracks" --out "$C/checks"
"$LP" coverage_score.py "${score[@]}" --runs "$C/transfers" --out "$C/helped"
"$LP" coverage_contact.py --root "$C" --out "$C/contact"
"$LP" coverage_colors.py --root "$C" --out "$C/colors"
"$LP" coverage_places.py --root "$C" --project
"$LP" coverage_places.py --root "$C" --audit
"$LP" coverage_return.py --root "$C" --slices
"$LP" coverage_trace.py --root "$C"
python coverage_schedule.py --root "$C" "${args[@]}" --generate
"$LP" coverage_schedule.py --root "$C"
python coverage_sources.py --root "$C" --session "$I" --out "$C/sources"
python coverage_first.py --root "$C" --out "$C/first"
python coverage_first.py --root "$C" --out "$C/first" --serial
python coverage_contrast.py --inp "$C/names_in" --conditions "$C/conditions" \
  --fit "$C/fit" --out "$C/contrast"
python coverage_hint.py --root "$C"
```

待三份的自主控制、分段接管和第 3 份的物名记录都齐全，再按上面的端口和采集目录，给三个客户端分别设置好各自的 `j` 和 `worker` 数组。下列命令依次测语言分支改问法、修正纹理后的两种相机刷新频率、抓好后改指令、语言分支选名字和方位。后两项需要保留先前接管的所有图文记录、三条改令的原始特征和照片对应的投影坐标。

```bash
monitor=(--root "$C" --capture "$Q4_JOINT_CAPTURE" --model "$Q4" --worker "$j")
python coverage_prompt.py "${monitor[@]}"
python coverage_light.py "${worker[@]}" --root "$C"
python coverage_light.py "${worker[@]}" --root "$C" --slow
python coverage_carry.py "${worker[@]}" --root "$C"
python coverage_spatial.py "${monitor[@]}"
```

等所有客户端完成修色后的两种观测频率和原图重算，下面三个程序在训练环境各运行一次。它们不需要运行中的 Qwen4 服务。反馈试验可用 `--subset base`、`--subset cross` 分批计算，两组最终均需齐全。第三个程序要等第二个程序训练完成。

```bash
python coverage_feedback.py --root "$C" --simulator "$LP" --data "$I/prepared" \
  --features "$I/embeddings" --tail "$A/tail"
python coverage_refresh.py --root "$C" "${args[@]}" --train
python coverage_cross.py --root "$C" --simulator "$LP" --features "$I/embeddings"
```

然后再给三个客户端各运行一遍下列命令，沿用它们对应的环境、端口和目录。

```bash
python coverage_light.py "${worker[@]}" --root "$C" --slow --focus
python coverage_refresh.py "${monitor[@]}" --simulator "$LP"
python coverage_reach.py "${worker[@]}" --root "$C"
python coverage_replan.py "${worker[@]}" --root "$C"
```

最后只需要一个服务，使用上面第 3 个客户端的端口与采集目录，保留三份已经算好的历史输入。先拍摄 19 对示范分叉之后的 476 张双视角图并重算，训练后另起一次自主控制。相机路径在三个实例间复用前先核对首帧向量。另有一个辅助条件会一直看到对应训练示范的图文输入，只使用训练起点，保存到 `feedback` 的不同子目录。

```bash
"$LP" coverage_route.py photo --root "$C"
python coverage_route.py encode --root "$C" --capture "$Q4_JOINT_CAPTURE" --model "$Q4"
python coverage_route.py train --root "$C" "${args[@]}"
python coverage_route.py live --root "$C" --capture "$Q4_JOINT_CAPTURE" \
  --model "$Q4" --simulator "$LP"
python coverage_feedback.py --route --root "$C" --simulator "$LP" \
  --data "$I/prepared" --features "$I/embeddings" --tail "$A/tail"
```

### 单独复现推理批次和桌面换位

下面的实验与训练图文对齐共用 32 份起点或 30 份多目标来源。批次试验要使用额外的一套无语言输出的临时服务，和上面带语言监测的三个实例区分开。可依次运行，保留需要复用的各自采集目录。`Q4_BATCH_AUDIT` 用独立的私有目录。脚本要求仅监听回环地址，SGLang 的密钥由本地生成，不写到命令行。保持服务端与客户端的模型路径、该次采集目录和密钥相同。换一种服务模式时彻底停止前一个实例。

先在本地按同一版原始文件重新读取手部历史。控制器看到的上一步命令与已经提取的相同。渲染程序只在自己的进程改色彩空间。检查投影、可见掩码和接触关系。

```bash
python coverage_places.py --root "$C" --session "$I" --shards "$SHARDS" --history
"$LP" coverage_swap.py photos --root "$C"
```

按本地资源指定一张可以容纳完整模型的 `CUDA_VISIBLE_DEVICES`。新开一个私有 shell，生成同一组环境变量供服务和客户端使用。下例用 bash 后台启动，日志留在私有目录。等实例就绪确认正常再运行下面的客户端，结束后在服务终端正常关闭该实例。

```bash
umask 077
export SGLANG_API_KEY="$(python -c 'import secrets;print(secrets.token_hex(32))')"
export Q4_BATCH_AUDIT="$C/layout/log"
mkdir -p -m 700 "$Q4_BATCH_AUDIT"
unset Q4_AUDIT_LAYERS Q4_COMPACT_TRANSPORT
bash coverage_batch.sh >"$C/layout/service.log" 2>&1 &
# 核对服务就绪后，每次只开一个采集客户端。
python coverage_batch.py --root "$C" --model "$Q4"
python coverage_swap.py embed --root "$C" --model "$Q4"
```

批次试验在服务器端记录每一次前向的长度和原始输出。只有整批在一次前向完成，且客户端拿到的向量与记录逐元素相等才计入。若调度拆分则重试，重试次数也存档。更换推理栈、批次或硬件时，以实际输出为准。本次另外要求串行结果与原先的单条提取完全相符。

```bash
python coverage_cross.py --root "$C" --features "$I/embeddings" --simulator "$LP" --layout
python coverage_swap.py pred --root "$C"
"$LP" coverage_swap.py execute --root "$C"
```

最后一条也可以按 `--worker 1 --count 3` 至 `--worker 3 --count 3` 分组顺序跑。只重放一秒。要复算交换后的语言回答，再用先前的第 1、2 个语言监测客户端各做一次。确保两个客户端各自的服务空闲、对应的采集目录正确，仍用最初的服务凭证和端口。

```bash
python coverage_swap.py ask --root "$C" --capture "$Q4_JOINT_CAPTURE" \
    --model "$Q4" --worker "$j" --count 2
```

逐层排查使用独立的第二次无语言输出服务。完全关闭上一套同端口服务后换目录、换密钥。只用受控的合成批次。对前馈网络做干预的那一组故意破坏了两侧请求，服务不得与其他用户共用。

```bash
export SGLANG_API_KEY="$(python -c 'import secrets;print(secrets.token_hex(32))')"
export Q4_BATCH_AUDIT="$C/deep/log" Q4_AUDIT_LAYERS=1
mkdir -p -m 700 "$Q4_BATCH_AUDIT"
bash coverage_batch.sh >"$C/deep/service.log" 2>&1 &
# 确认就绪后运行，再关闭专用实例。
python coverage_layers.py --root "$C" --model "$Q4"
python coverage_unique.py --root "$C" --model "$Q4"
```


### 两种摆法加训、改口计时、换物与换位

保留上面的 `C/worker1/capture` 到 `C/worker3/capture`。下面的命令依次执行，用一个私有的 `grip_serve.sh` 语言监测实例和它的采集目录就够。每个前缀文件只写到其中一个目录。不能使用上面无语言输出的批次服务。先完成 `coverage_swap.py`、`coverage_route.py` 的各步。下面的 `args` 仍是第一节的四个路径。仿真、训练、服务可各自选择设备。多进程仿真按各程序的 `--worker j --count n` 划分起点时要跑齐 1 到 n。不要在同一采集目录同时放多个请求。

```bash
observer=(--model "$Q4" --capture "$Q4_JOINT_CAPTURE")
"$LP" coverage_balance.py check --root "$C"
python coverage_balance.py learn --root "$C"
"$LP" coverage_balance.py move --root "$C"
python coverage_words.py encode --root "$C" "${observer[@]}"
python coverage_words.py predict --root "$C"
"$LP" coverage_words.py move --root "$C"
"$LP" coverage_sights.py pictures --root "$C"
python coverage_sights.py encode --root "$C" "${observer[@]}"
python coverage_sights.py predict --root "$C"
"$LP" coverage_sights.py move --root "$C"

python coverage_anchor.py train --root "$C" "${args[@]}"
python coverage_anchor.py live --root "$C" "${observer[@]}" --simulator "$LP"
for j in 1 2
do
    python coverage_confirm.py challenge --root "$C" --part "$j" "${observer[@]}" --simulator "$LP"
    python coverage_confirm.py fresh --root "$C" --part "$j" "${observer[@]}" --simulator "$LP"
    python coverage_confirm.py frozen --root "$C" --part "$j" --simulator "$LP"
done
"$LP" coverage_confirm.py targets --root "$C"
python coverage_speed.py live --root "$C" --simulator "$LP"
"$LP" coverage_watch.py replay --root "$C"
python coverage_watch.py lm --root "$C" --model "$Q4"
python coverage_watch.py ask --root "$C" "${observer[@]}"

"$LP" coverage_relocate.py initial --root "$C"
python coverage_relocate.py ticked --root "$C" "${observer[@]}" --simulator "$LP"
python coverage_relocate.py seconds --root "$C" --simulator "$LP"
"$LP" coverage_relocate.py physics --root "$C"
"$LP" coverage_relocate.py score --root "$C"

"$LP" coverage_history.py initial --root "$C"
python coverage_history.py live --root "$C" "${observer[@]}" --simulator "$LP"
"$LP" coverage_history.py score --root "$C"
```

`coverage_anchor.py live` 包含从执行时才关掉新图的对照。原本每秒读图、计时清零的一组直接取 `route`。另两种种子和换名复核由 `coverage_confirm.py` 生成 602 份记录，包括其他种子 512 份、物名替换 72 份、标点改写 12 份和原样重复 6 份。这里不是 602 个独立起点。每次修改指令时，先读到的首份图文向量应在两种看图方式之间逐值相同。这个约束对不同推理实现可能不成立。额外的时间干预 192 次，物体换位后自主控制 144 次并重放原命令 144 次。换位路径与原位物理状态不同，所以单独评分。换位前 1 秒历史不改。

语言复核重放 45 条轨迹。45 × 14 个时刻，首图问答按 17 种起点和话语组合复用，故完整问法为 45 × 13 + 17 次，再加另两种问法各 17 次，共 636 次。重放时每步先核对两张相机图合并的摘要，生成回答之前核对动作头所用的全部 9 行。直接投影和补上回答开头后的语言结果分开计算。需要并行时，用独立服务和不重叠的 `--worker` 划分。`--start-at` 只用于跳过已分配给其他进程的一段，单进程不设置。


另一次干预回到改口前。把当时模型真正使用的十张图也按相同方式换位。恢复每个历史状态，检查交换的物品没有碰到地面以外的东西。复算原位图文向量，检查与原始记录完全一样。改口后的摆法分继续换位和恢复原位，72 段都交给每秒看图并连续计时的模型。三种训练种子共用同样的十张新图。比较时要求当前相机帧、九行向量、第一拍手部状态和仿真初态逐项相同。

`history` 有 36 行，`keep` 和 `return` 分别为保持新位置、恢复原位。`translation_change` 是对比只改历史前后的首条平移命令差值范数。`shift_ratio` 把手相对整段原位运行的水平位移投影到罐子的换位方向后，除以换位距离，取示范合爪的固定一拍。`prior_ratio` 在相同的当前布局下改用原有历史。距离为毫米，`touch_ms` 仍按物体身份排列，`site_gap_mm` 和 `at_demo_close_mm` 按原位置、交换后位置排列。

### 三　检查和导出

三份都结束后关闭专用服务，保管好私有记录。下列操作只需一次。数值导出过程核对示范前缀、首步动作、两种图像节奏使用的照片、实际发出的命令及真实墙钟，不需要再运行 Qwen4。

```bash
"$LP" coverage_score.py --inp "$C/input" --runs "$C/light" --out "$C/visual"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/carry" --out "$C/placed"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/focus" --out "$C/focused"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/reach" --out "$C/reached"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/refresh" --out "$C/refreshed"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/replan" --out "$C/replanned"
"$LP" coverage_feedback.py --root "$C" --trim
"$LP" coverage_score.py --inp "$C/input" --runs "$C/route" --out "$C/routed"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/anchor" --out "$C/anchored"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/confirm" --out "$C/confirmed"
"$LP" coverage_score.py --inp "$C/input" --runs "$C/speed" --out "$C/scaled"
"$LP" coverage_feedback.py --root "$C" --route --trim
python coverage_extract.py --root "$C" --session "$I" --out "$C/report.json.gz"
python coverage_stats.py --rows "$C/report.json.gz" --out "$C/report.json"
python coverage_view.py --rows "$C/report.json.gz" --report "$C/report.json" --out "$C/review.html"
```

### 四　从真实日志重制影片

使用 Node 22、`@napi-rs/canvas` 0.1.100、可显示中文的字体和带 libx264 的 FFmpeg 8。每组使用空白输出目录。下列三段使用 `--wall`，按保存的控制时刻逐拍重新渲染，每秒播放一秒墙钟时间。等计算时仿真画面保持，示范按仿真时间播放。不同列进度会不同。两段接管视频都先用示范驱动机械臂，前缀复用同批次中相同图片与文字的向量，速度不作自主控制延迟证据。影片只针对 114 和 24 两个黄油场景标注。

```bash
"$LP" coverage_render.py --root "$C" --out "$C/film" --ids 114 24 --wall --origin
node coverage_movie.cjs "$C/film" "$C/main.mp4" "$C/preview.jpg" originwall
"$LP" coverage_render.py --root "$C" --out "$C/film2" --ids 114 24 --wall \
  --arms s2dropgo s2reachgo s2carrygo
node coverage_movie.cjs "$C/film2" "$C/base.mp4" "$C/preview2.jpg" assistbasewall
"$LP" coverage_render.py --root "$C" --out "$C/film3" --ids 114 24 --wall \
  --arms repairdropgo repairreachgo repaircarrygo
node coverage_movie.cjs "$C/film3" "$C/help.mp4" "$C/preview3.jpg" assistwall
```

另有两组训练起点的画面回放。112 号改拿黄油，115 号改拿番茄酱罐。用分叉后第一秒分别取存档、重算原图、重拍图的已有仿真结果。三路都在满一秒后使用对应时刻的正确示范图文向量。视频按仿真钟对齐，并在满一秒时定格，方便核对位置。这里展示的是每一路实际走出的路径，显示的第三人称画面不等于送入模型的图片。

```bash
"$LP" coverage_render.py --root "$C" --out "$C/changefilm" --linear \
  --ids 112 115 --arms only8_past only8_pastserial only8_prefix
node coverage_movie.cjs "$C/changefilm" "$C/first.mp4" "$C/first.jpg" feedback
```

三列自主控制的短片放在 115 和 024 两个起点。三种训练配方都只用相同的 19 对，运行时使用同样的相机和刷新节奏。仅显示真实发生过的轨迹，保留实际等待。

```bash
"$LP" coverage_render.py --root "$C" --out "$C/routefilm" --linear --wall --origin \
  --ids 115 24 --arms only8slowgo renderedgo fullviewgo
node coverage_movie.cjs "$C/routefilm" "$C/changed.mp4" "$C/changed.jpg" trainingwall
```

另两段从 024 与 030 号的相同放回轨迹起步，比较接近下一个目标时只给部分命令的结果。三列在该抓第二件时都已由模型独立控制。

```bash
"$LP" coverage_render.py --root "$C" --out "$C/reachfilm" --wall \
  --ids 24 30 --arms s2dropgo s2otherreachgo s2xyzreachgo
node coverage_movie.cjs "$C/reachfilm" "$C/reach.mp4" "$C/reach.jpg" reachwall
```

最后四段都按仿真时间同步，省略计算等待，并有定格或局部慢放。每列都来自独立的自主控制。调换物品的一段从换位后的真实初态重新看图控制。程序复用位置和接触记录做标注。最后一段多显示一秒改口前的十个历史状态，控制从改口处开始。

```bash
"$LP" coverage_render.py --root "$C" --out "$C/anchorfilm" --linear --origin \
  --ids 27 24 --arms fullviewgo tickedgo secondsgo
node coverage_movie.cjs "$C/anchorfilm" "$C/clock.mp4" "$C/clock.jpg" clock
"$LP" coverage_render.py --root "$C" --out "$C/altsfilm" --linear --origin \
  --ids 24 --arms tickedgo checkticked0x3go checkticked0x4go
node coverage_movie.cjs "$C/altsfilm" "$C/wrong.mp4" "$C/wrong.jpg" replace
"$LP" coverage_render.py --root "$C" --out "$C/sitesfilm" --linear --exchange \
  --ids 27 30 --arms tickedgo moveticked0n2a0go
node coverage_movie.cjs "$C/sitesfilm" "$C/places.mp4" "$C/places.jpg" places
"$LP" coverage_render.py --root "$C" --out "$C/priorfilm" --linear --prior \
  --ids 24 --arms moveticked0n1a0go earlier0n1a1go
node coverage_movie.cjs "$C/priorfilm" "$C/history.mp4" "$C/history.jpg" history
```
