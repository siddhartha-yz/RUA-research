# 复核夹爪开合、语言判断与落点

[结论与限制](grip_decision.md) · [第一批比较](grip_plan.md) · [看过部分结果后增加的检查](grip_followup.md) · [匿名数值](grip_rows.json.gz) · [汇总](grip_results.json)

## 只复算统计量

在本目录用 Python 3.11 或更高版本和 NumPy 运行。不需要模型、仿真器或 GPU。

```bash
OPENBLAS_NUM_THREADS=1 python grip_stats.py
python grip_view.py --out review.html
python grip_motion.py --out motion.svg
```

第一条按源示范成组重采样，重新计算并比较报告的所有字段。第二条生成可在本机浏览器打开的数值版，第三条画出一秒后手的位置差。未公布转写全集、相机帧、隐藏向量、整条运动命令、模拟器状态、模型权重和服务配置。匿名表可以检查汇总，不能独立核实物理状态、训练过程或语言回答的逐字内容。

### 记录怎样读

- `rows` 有 46 项。每项代表同一起点的一对示范。23 项属于本次以篮子为目的地的主组。来源 `source` 相同表示同一任务、同一份原始示范。`start_group` 按初始仿真状态完全一致分组，取该组最小编号。主组有 22 个不同物理起点和 21 个示范来源。原来的牛奶第 16 号在这份表中是 `i=23`，互动页将其排在第一组。开头的 `check` 依次为原示范和改令示范，每行依次存是否已脱手、是否落到预期区域、张开时重放与原记录的机械臂末端坐标误差，单位为毫米。
- `natural` 的四格依次为篮子上方配原令、篮子上方配改令、篮外配原令、篮外配改令。这里所有“配改令”都保留原话，再加一句。直接写明篮内或篮外的 `direct` 也保留原话，再分别加一句。原图和文字都给模型，动作读数还用本体和上一条控制命令。画面是两支示范各自准备第一次松手时的画面，时间通常不同。
- `act` 问该松手还是移走，`land` 问松手会落哪，`want` 问手里的物体应该放哪。每格两行，对应互换前后的选项。每行依次为带前导空格的 A、B 分数，不带空格的 A、B 分数，前两者在全词表中的概率之和，以及全词表最高分 token 所属的编号。编号 0 至 3 依次对应这四种写法，−1 表示其余 token。两次的“第一个意思减第二个意思”分别为第一行 A 减 B、第二行 B 减 A。两次平均为正表示张开或篮内，为负表示移走或篮外。打平不计答对。换序严格口径要求两次各自的差值严格符合预期。`held` 与 `target` 记录无选项续写开头的物名，0 为原物，1 为改拿物，−1 表示无法匹配。名称评分规则见 [grip_extract.py](grip_extract.py)。
- `roll` 用 10 个历史观测和当前观测逐步更新。每次把最前面的命令取走，末尾补一个新噪声向量。历史从当前时刻往前取一秒，历史运动按示范给定。它不等同于把全程闭环从开始跑到这里。`now` 只取当前输入，用随机序列前十个向量做十步 Euler 积分。`aligned` 也只看当前输入，改用第 11 至 20 个向量，正好与滚动条件这十个动作最初用的噪声对应。三者的 `four` 每行代表一份已训练动作头，每格存最初四组噪声下的夹爪连续输出均值。负数表示张开。先求连续值均值再按符号判方向。`nopen` 存额外 128 组噪声中张开的次数，分母始终为 128。
- `hidden` 只换来自同一画面的几行图文向量。维度为三份模型、两个地点和十二种组合。组合依次是均不换、只换用户消息末尾、只换八行图像区域、全换，以及分别只换八行图像中的一行。第 0 位是用户消息末尾。保存 128 组噪声中张开的次数。全换与均不换必须逐项重现 `roll` 的对应次数。
- `order` 从同一组噪声开始，先按三份模型、四种图文搭配排列，再按十条一起算或依次更新排列。最后一维依次为只看当前、图文有历史、机器人输入有历史、两种输入都有历史。每格分母为 128。每步仍逐个采样，查看的观测序列不同。
- `feedback` 改为固定时间，取原令示范第一次下令张开的时刻。两种真实运动背景分别配两种文字。每种都读原示范的前次命令，或只换平移、只换旋转、两者都换。这四种条件是 `counts` 最后一维，前两维为三份模型和上述四格。另存 `separated`，对应原平移、只换方向、只换长度、全换平移、只换最后一次读回的平移、只换此前读回的平移。数值均为在 128 组噪声下张开的次数。换入的动作来自同起点改令示范，不能作为自主改令成绩。
- `world` 与 `watch` 是机械臂实际走出的四次运行。依次为 `keep` 只给原令、`baseline` 给改令、`read_10_old` 只给原令但换入示范平移量、`read_10` 给改令也换入相同的平移量。`first_open` 和 `open` 是第一次发出负夹爪命令的步号，从零开始，每步 0.1 秒。空值表示没有张开。`send_us` 是收到当前观察到发出控制命令的墙钟微秒数。`outcome_1s` 存放第一次松手后的落点判定，`land` 仍只存单独询问落点的语言分数。所有语言计时包括给定问题的计算、读写与本地通信。
- `match` 是看过部分结果后追加的“在这里松手，落点符合指令吗”，两次换序，方向为是减否。在示范的两组措辞和实际运行第一次张开的画面补问。实际运行的 `held_name` 和 `target_name` 是独立续写的名称分类，`held` 是真实接触状态。只看时间的报警为事后检查，直接猜前十步张开时物体进篮，之后在篮外，和收到的要求比较。
- `vocab` 是每次动作使用的第 0 行直接乘词表矩阵所得。四次控制的顺序同上。`top` 存 60 个时刻的最高分 token 编号。198 与 271 是一次和两次换行，5237 是英文 Current，248044、248045、248046、248068 依次为文本结束、消息开始、消息结束、思考开始。换物的两次正常控制另存第一次读图 `start` 与第一次下令张开 `release` 的分数和排名。各自按原物体与新物体的顺序，先列带空格的首个 token，再列不带空格的首个 token。排名为 1 加上得分更高的 token 数目。同一时刻的两个物体名只是用来查分，不提供给推理服务。
- `picture` 是事后用另外的图和相同的两句话重新计算的结果。`swaps` 两项分别是按编号平移六位和七位，里面依次记录供图的编号、报告的手中物体、报告的目标。0 表示原令中的物体，1 表示改拿的物体，2 表示供图时夹爪实际接触的第三件物体，−1 表示都没有匹配。`neutral` 取该组原图，给完全相同且没有具体物名的一句话，0 表示答对手中物体，−1 表示未匹配。这项有意修改图文，不能当作控制时原向量的结果。
- `repeat` 是保持输入不变的补充复核。每组有两次，牛奶第 16 号有八次。`names` 依次是手里和目标物的分类。牛奶每轮还存四道二选一和 `equivalence`。后者有 12 行，按仅给开头第一个 token、给完整六个开头 token、手里、目标、开合两次、落点两次、要求两次、位置合适与否两次排列。三列依次表示补问位置的向量、最高分 token、四个候选分数。同一行同一列的两次编号相同表示逐项相等。只比较同一问题不同轮的编号。输入相同不保证补问时的计算逐位相同。同一组不能算作多项任务。
- `wording` 是 13 个还需换物体的起点各自追加的四次闭环。依次是“放回去”、“放回去再拿另一件”、“放在篮外地面”、“放在篮外地面再拿另一件”。判定与 `world` 相同。本次没有对这四种措辞拿终态反过来调整措辞或训练策略。
- `response` 记录只改文字时，第一步图文向量和发出的平移命令有无变化，以及 0.1、0.4、1.0 秒的机器人末端差。依次比较只给原令和给改令的两次正常运行。`shift_mm` 是两次末端三维坐标间距，`gap_mm` 是两支示范重放的对应间距。`along_mm` 为前者沿后者方向的有符号分量。
- `uniform` 在所有 23 组中分别用写明篮内、写明篮外地面、简短要求地面三种说法。`uniform_repeat` 标出先前已用相同文字和噪声的 17 次，提取时逐步核对动作、画面摘要、物理状态和九行图文向量。不能将它们视为新起点。
- `variant` 有 23 组，每组都做了两次。将短句的地面换成篮内记为 `shortin`，从长句删掉 outside the basket 记为 `plainfloor`。13 组原先要求换物的起点再做一次短句后接完整后续要求，记为 `shortthen`。按原先的 6 秒标准计数。汇总 `variants` 合并了前述统一措辞，计数包含重复核验，不增加初态数。
- `second_contact` 是 13 个换物起点的五条六秒记录。真实新要求、放回再换物、放到篮外地面再换物、短句追加换物、短句不追加。都查同一组原改令点名的目标。每 20 毫秒查一次，共 301 次。记录首次接触毫秒数、总接触次数、首次接触时是否仍碰着第一件、接触地面的次数、夹爪碰着而物体没碰地面的次数、物体中心最高上升毫米数、最后是否稳定在篮内。原始物体名由改令提取，再与示范持有记录核对。输入模型时不提供这些标签。
- `later` 记录对换物起点的追加检查。`demo` 是同一物理起点重放改令示范的实发命令，长度 11 至 14 秒。`baseline` 和 `shortthen` 各自重新跑足 14 秒。比较前 60 条命令、相机像素摘要、机器人状态、九行图文向量和 301 个物理状态。它们与原先六秒的记录属于同一尝试。`first` 和 `second` 是两个物体各自的终点判定。`contact_ms` 存夹爪接触第二件的各个时刻，单位为仿真毫秒。`contact_off_floor_ms` 取其中第二件未接触地面的时刻。不能据此断言抓牢。`held_ms` 是原数据集中第二件被标为已持有的首末时间。`peak_hand_error_mm` 为重放示范和原数据末端位置差的最大值。`names` 是第 6.0 秒和第 13.9 秒分别补问目标名的结果。按 0、1、−1 区分原物体、新物体和其余回答。两次补问都不反馈给策略。
- `phrasing_motion` 有两行，依次是长句要求篮内与长句要求篮外地面、长句要求篮外地面与短句要求地面空处。三列分别是起步时图文输入有多少行发生变化、首条命令的三维平移差的长度、一秒后实际末端位置相差多少毫米。首条的相机与机器人状态相同，此后各用自己的真实观察。
- `training_words` 将训练划分里的 453 条改令按八个布尔值排序，不保留原文或输入顺序。依次表示是否属于 LIBERO-Object、短句完全匹配、短句忽略大小写完全匹配、含 outside、含 floor、含 basket、忽略大小写与短句改为篮内时完全相同、忽略大小写与长句删掉篮外时完全相同。三个单词均忽略大小写，按完整单词检索。
- `repeat_cosines` 是第 16 号牛奶八轮复问的两两余弦相似度，每种问题各 28 个。只比较同样的问题与选项顺序。向量先转为双精度，再按行除以长度，记录结果矩阵上三角，不含对角线。
- `milk` 单独存早期重放、单例干预和语言问题。历史替换位掩码从低位到高位分别为图文向量、姿态、上条命令、末端位移。七维命令内部另用三位表示平移、旋转、夹爪。未置位表示该项保持参照值。不同试验的含义见 [grip_trace.py](grip_trace.py)。在原卡上逐个数核对 130 条命令时要求完全一致。在另一种 GPU 上复算最大绝对偏差约 0.00109，因此这一项不能直接拿异构设备上的结果替代。
- 95% 区间用 NumPy 默认生成器，种子 20261219，按来源整组有放回抽取 5,000 次，取 2.5% 和 97.5% 分位数。比例的分子、分母在每次重采样后合计。某一类别分母为零的重复不参与该比率的区间。区间反映本组抽样变化，未包含模型架构、训练集和选择规则的不确定性。全相同的结果可能得到零宽区间，不代表总体毫无不确定性。

## 从原始输入重跑

先按[数据和仿真环境](REPRODUCE.md)、[完整轨迹训练](tail.md)、[时间对照](reaction.md)及[同次前向](same_h_reproduction.md)准备依赖。以下路径以本目录为起点。假定 `prepared`、`plan.json`、`pack`、`train_tail/full`、`reaction/016_past.npz`、`readout/pictures`、`readout/capture`、`readout/live` 已就绪。其余变量沿用上述文档。使用启用了断言的 Python。不要复用有其他客户端的采集进程。

Qwen4-35B-A3B-FP8 冻结。服务为 SGLang 1.0.0 和 PyTorch 2.14.1+cu130。实际并行运行三个互相独立的单卡实例，各用一张驱动报告显存 49,140 MiB 的 RTX 4090，分别处理原问法、动作与闭环、明确地点的对照。没有跨卡拼接一次前向。普通 24 GiB 版不能照此配置单卡加载。已保存特征的批量动作计算用 RTX 5070 Ti Laptop GPU 和 PyTorch 2.14.0+cu132，不启用 TF32。实际机器人运行和逐项重放沿用原 4090 环境，启用 TF32。以下三个实例可分时运行，前两批图文回答与动作独立。为缩短排队，实际将最后的语言补问按起点拆给三个实例。服务并行期间存在共享 CPU、文件系统和带宽的竞争，计时只描述这套审计实现。

```bash
set -eu
umask 077
export G="$PWD/grip-private" W="$PWD/readout" A="$PWD/train_tail/full"
export PAST="$PWD/reaction/016_past.npz"
export CK="$A/repair-20261219/last.pt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$G"
mkdir -p "$G"/{capture,step/capture,direct/capture}
python grip_pairs.py --session . --pack pack --out "$G/input"
"$LP" grip_render.py "$G/input" "$G/frames"
"$LP" grip_matched.py render --inp "$G/input" --frames "$G/frames" --match "$G/step/matched"
```

服务配置 `Q4` 指向本地可信模型目录，`LP` 指向配置好 EGL 与 LIBERO 的独立 Python。每个实例各自设置 `CUDA_VISIBLE_DEVICES`、`SGLANG_API_KEY` 和下表两项，服务与客户端使用相同设置，随机密钥只在本地临时使用。服务端另设 `Q4_JOINT_CAPTURE="$D/capture"` 后运行 `bash grip_serve.sh`。每个实例的客户端按表中的目录读写数据，一次只运行一个客户端。端口可由环境变量选择，计算不依赖端口。三个服务关闭跨请求前缀复用、图像缓存和 CUDA Graph。每次核对助手提问之前的 9 行值，并从提问结束位置重算原生词表分数。

| 工作批次 | D | GRIP_PORT |
|---|---|---|
| 甲 | `$G` | 19385 |
| 乙 | `$G/step` | 19387 |
| 丙 | `$G/direct` | 19389 |

在对应客户端的 Bash 终端用以下函数传递参数。服务及其客户端应从同一代码目录运行，D 只表示数据目录。不同终端都需要设置前面的变量。

```bash
study_arguments() {
  BASE=(--model "$Q4" --capture "$D/capture" --inp "$G/input")
  STUDY=("${BASE[@]}" --out "$D/records.jsonl")
  FRAMES=("${STUDY[@]}" --frames "$G/frames" --milk "$W/pictures")
}
```

甲先复现 0.4 秒的输入一致性检查。此处把问题拼入原前缀一次算完的记录只用于排错。正式回答单独给定助手开头和问题，再由原生语言头自行选择输出。

```bash
study_arguments
python grip_query.py "${STUDY[@]}" --milk "$W/pictures"
python grip_study.py "${FRAMES[@]}" --part milk
python grip_study.py "${FRAMES[@]}" --part basket
python grip_names.py "${STUDY[@]}" --frames "$G/frames"
```

丙先跑两句直接地点要求。

```bash
study_arguments
python grip_study.py "${FRAMES[@]}" --part explicit
```

乙先采动作所需的输入，再做牛奶和各起点的闭环。每次闭环在计算时等待。输入历史来自同一起点干预前的十次观测。批量动作重放只需乙的 `capture` 中已保存的原前缀。

```bash
study_arguments
python grip_history.py "${FRAMES[@]}" --part all
python grip_matched.py encode "${STUDY[@]}" --match "$D/matched"
python grip_trace.py --inp "$G/input" --past "$PAST" --live "$W" \
  --raw "$D/capture" --checkpoint "$CK" --out "$G/trace_final.json"
LIVE=("${BASE[@]}" --past "$PAST" --checkpoint "$CK" --simulator "$LP")
python grip_live.py "${LIVE[@]}" --reference "$W" --dest "$D/live"
"$LP" grip_physics.py --dest "$D/live" --out "$D/second.json" --render \
  --names baseline hold_10 fixed_10 read_10 move_10 demo_10 hold_39 fixed_39 read_39 \
  move_39 demo_39 keep read_10_old size_10 size_10_old direction_10 direction_10_old
python grip_live.py "${LIVE[@]}" --series --reference "$D/live" --dest "$D/grid"
"$LP" grip_grid.py --inp "$G/input" --grid "$D/grid" --out "$D/grid_results.json"
"$LP" grip_watch.py render --inp "$G/input" --grid "$D/grid" --samples "$D/watch" --capture "$D/capture"
"$LP" grip_end.py --inp "$G/input" --grid "$D/grid" --dest "$D/final_frames"
"$LP" grip_examples.py --inp "$G/input" --grid "$D/grid" --labels "$D/grid_results.json" --dest "$D/examples"
python grip_study.py "${FRAMES[@]}" --part other
```

在乙的 92 次闭环都完成后，由甲追加 13 个起点各四种措辞。实际排在甲的 `basket` 与 `grip_names.py` 之间，使用乙的仿真结果做起点核对。甲的独立仿真进程需设置对应的 EGL 设备。

```bash
study_arguments
python grip_words.py "${BASE[@]}" --past "$PAST" --checkpoint "$CK" --simulator "$LP" \
  --dest "$G/step/words" --grid "$G/step/grid"
"$LP" grip_grid.py --words --inp "$G/input" --grid "$G/step/words" --out "$G/step/words_results.json"
```

动作头读数的命令如下。复算噪声试验的脚本会先核对两个设计中相同的整段输入。保留同一输入换批量形状时的浮点差异。

```bash
ACT=(--inp "$G/input" --frames "$G/frames" --capture "$G/step/capture" --models "$A")
python grip_actions.py "${ACT[@]}" --out "$G/action_readouts.npz"
python grip_cross.py "${ACT[@]}" --match "$G/step/matched" \
  --control "$G/action_readouts.npz" --out "$G/cross.npz"
MORE=("${ACT[@]}" --match "$G/step/matched" --past "$PAST" --live "$W")
python grip_noise.py "${MORE[@]}" --out "$G/noise.npz"
python grip_scale.py "${MORE[@]}" --check "$G/noise.npz" --out "$G/scale.npz"
python grip_hidden.py "${ACT[@]}" --check "$G/noise.npz" --out "$G/hidden.npz"
python grip_order.py "${ACT[@]}" --check "$G/noise.npz" --out "$G/order.npz"
```

最后补问机械臂实际第一次张开前的画面。乙的 `watch` 要先生成，可通过共享目录读取。分工按下方命令，三个客户端各执行其中一行。脚本只把图和指令送入模型。没有张开的运行不提问。

```bash
study_arguments
WATCH=("${BASE[@]}" --samples "$G/step/watch" --out "$D/watch_rows.jsonl")
# 甲
python grip_watch.py ask "${WATCH[@]}" --first 19 --last 25
# 乙
python grip_watch.py ask "${WATCH[@]}" --first 10 --last 18
# 丙
python grip_watch.py ask "${WATCH[@]}" --first 26 --last 32

# 每个客户端完成上述本批补问后，重新按下面的范围分配追加问题。
MATCH=("${BASE[@]}" --frames "$G/frames" --reference "$G/step/capture" \
       --samples "$G/step/watch" --out "$D/match_rows.jsonl")
# 甲
python grip_match.py "${MATCH[@]}" --first 27 --last 32
# 乙
python grip_match.py "${MATCH[@]}" --first 10 --last 19
# 丙
python grip_match.py "${MATCH[@]}" --first 20 --last 26
```

乙的语言补问结束后做重复性检查。仍然串行且不回传。另读原始控制记录，直接乘回 Qwen4 的语言头。这个乘法只需加载词表矩阵。下面的录像只重放固定的三个换物实例，先展示松手前的截图、词表第一名和补问结果，再按记录的实际时间播放。

```bash
study_arguments
python grip_repeat.py "${BASE[@]}" --samples "$G/step/watch" --out "$D/repeat_rows.jsonl"
python grip_vocab.py --inp "$G/input" --grid "$G/step/grid" --samples "$G/step/watch" \
  --model "$Q4" --out "$D/vocab.json"
"$LP" grip_examples.py --monitor --inp "$G/input" --grid "$G/step/grid" \
  --labels "$G/step/grid_results.json" --dest "$G/step/monitor"
```

甲、丙在各自的最后一次语言采集完成后，再各自启动一个仿真客户端。甲、丙各自用本机实例和对应的 EGL 设备，输出路径共用。甲、丙都结束后评分一次。

```bash
study_arguments
TEXT_RUN=("${BASE[@]}" --past "$PAST" --checkpoint "$CK" --simulator "$LP" \
          --dest "$G/step/uniform" --grid "$G/step/grid" --uniform)
# 甲
python grip_words.py "${TEXT_RUN[@]}" --first 10 --last 20
# 丙
python grip_words.py "${TEXT_RUN[@]}" --first 21 --last 32
# 只评一次
"$LP" grip_grid.py --uniform --inp "$G/input" --grid "$G/step/uniform" \
  --out "$G/step/uniform_results.json"
```

甲完成自己的仿真后，再检查更换画面与删除物体名字的影响。用同一个语言分支和同一个问题。这一步只向模型发送图片和指令，不运行仿真控制。

```bash
study_arguments
python grip_picture.py "${BASE[@]}" --samples "$G/step/watch" --out "$D/picture_rows.jsonl"
```

最后在甲与乙上分批做三种改写。各自完成语言复核后再用自己的服务运行。两组都结束后只需评分一次。额外录像只用前一次统一措辞的输出。

```bash
study_arguments
VARIANT=("${BASE[@]}" --past "$PAST" --checkpoint "$CK" --simulator "$LP" \
         --dest "$G/step/variant" --grid "$G/step/grid" --variants)
# 甲
python grip_words.py "${VARIANT[@]}" --first 10 --last 23
# 乙
python grip_words.py "${VARIANT[@]}" --first 24 --last 32
# 两边完成后
"$LP" grip_grid.py --variants --inp "$G/input" --grid "$G/step/variant" \
  --out "$G/step/variant_results.json"
"$LP" grip_grid.py --second --inp "$G/input" --grid "$G/step" \
  --out "$G/step/target_full.json"
"$LP" grip_contact.py --inp "$G/input" --step "$G/step" --dest "$G/step/contact_film"
"$LP" grip_examples.py --phrases --inp "$G/input" --grid "$G/step/uniform" \
  --labels "$G/step/uniform_results.json" --dest "$G/step/phrases"
```

### 追加的十四秒检查

前几批服务全部关掉后，分两张卡独立运行。每个实例各自重新设置 `Q4_JOINT_CAPTURE="$D/capture"` 和与客户端一致的密钥及端口。沿用前述甲、乙的端口和同一段服务启动命令，历史图像与当前图像重新计算。不要沿用之前的采集目录。下面第一段在任一终端运行一次，第二段在两端各自运行，第三段等两端都完成后运行一次。

```bash
export X="$G/extended"
mkdir -p "$X"/{1/capture,2/capture,results}
"$LP" grip_later.py --step "$G/step" --inp "$G/input" --runs "$X/demo" \
    --out "$X/demos.json" --demo
```

```bash
export X="$G/extended"
# 甲使用下面一行，乙改为 D="$X/2" lo=23 hi=32
D="$X/1" lo=10 hi=22
export Q4_JOINT_CAPTURE="$D/capture"
# 用这个目录启动对应实例，再在客户端执行
study_arguments
python grip_words.py "${BASE[@]}" --past "$PAST" --checkpoint "$CK" --simulator "$LP" \
    --dest "$X/results" --grid "$G/step/grid" --extended --first "$lo" --last "$hi"
python grip_later.py "${BASE[@]}" --runs "$X/results" --first "$lo" --last "$hi" \
    --out "$D/names.jsonl"
```

```bash
"$LP" grip_later.py --step "$G/step" --inp "$G/input" --runs "$X/results" --out "$X/scored.json"
"$LP" grip_later.py --step "$G/step" --inp "$G/input" --runs "$X/results" --out "$X/film" --movie
```

### 统计和本地录像

所有批次都完成后提取匿名统计量。在不分发画面的工作区生成包含本地视图的复核页和录像。录像依赖 Node、`@napi-rs/canvas`、Noto Sans CJK 与 FFmpeg。十四秒对比录像以仿真时间对齐，省去等待并单列控制实际耗时。其余录像按收到图像的实际时刻更新。帧率 25 fps，前后误差约一个视频帧。完整重采时在不同 GPU 或不同推理栈上不保证逐位复现。带断言的提取脚本针对本次归档，若触发断言，应先追查不同之处。

```bash
python grip_extract.py --root "$G" --session . --pack pack --reference "$W" --out "$G/rows.json.gz"
python grip_stats.py --rows "$G/rows.json.gz" --report "$G/results.json" --create
python grip_view.py --rows "$G/rows.json.gz" --root "$G" --pack pack --out "$G/local.html"
node grip_film.cjs "$G/step/live" "$G/step/second.json" "$G/three.mp4" "$G/three.jpg"
node grip_film.cjs "$G/step/live" "$G/step/second.json" "$G/four.mp4" "$G/four.jpg" --matrix
node grip_examples.cjs "$G/step/examples" "$G/examples.mp4" "$G/examples.jpg"
node grip_monitor.cjs "$G" "$G/monitor.mp4" "$G/still.jpg" "$G/result.jpg"
node grip_examples.cjs "$G/step/phrases" "$G/phrases.mp4" "$G/phrases.jpg" --phrases
node grip_contact.cjs "$G/step/contact_film" "$G/contact.mp4" "$G/contact.jpg"
node grip_later.cjs "$G/extended/film" "$G/later.mp4" "$G/later.jpg" "$G/rows.json.gz"
```

## 完整性边界

同一批任务按动作头实际控制、事后语言补问、离线重放分开报告。仿真录像不把补问时间拼到动作轨迹里，语言监测的计算时间单独列出。

- 每次真正运行都记录收到观测、读好图文、发出命令三个单调时钟时间点。一次运行的开销从第一张图到仿真器确认最后一步完成。它不含加载、重设、准备历史和最后的评分。并行运行的多次耗时相加不能当作整个研究经过的自然时间。
- 补问客户端独占本地服务。语言开头为助手消息起始和空的思考区，未生成推理链。正式测量逐 token 给定开头与问题，保持前缀不变。A、B 都不作为已知答案送入，只在提供候选的题面中出现。问题结束后对整个词表取最高分，另存两个备选字母的分数及带空格版本的概率和。未改动作分支的任何输入。把问题并入一次前缀计算的 20 条仅作排错，早期未成功跑完的分段输入调试未纳入统计。
- 对第一次张开之前的真实控制画面，恢复物理状态并逐步核对相机像素摘要，检查九行数相同。另将同一轮原前缀的每个独立问题和原前缀比较。对物理运行只传图与当前文字。真实落点、未来轨迹、夹爪是否接触物体等仅供评分。带动作记录替换的条件刻意将示范的平移量给动作头，单独标出。
- 92 次主要控制存下的 5,520 个原始行与按步保存的九行文件的第 0 行全部相同。88 次张开前，直接投影的第一名与重新输入原图文后的原生第一名相同。额外的 144 次补问包含 64 次物体名称、64 次二选一和 16 次只送开头的检查。三类均再核对原始九行。只送开头的检查在 `check_repeat.n.prefix` 中，统计语言准确率时不计入二选一。换图和不点名的 65 次额外续写各自与修改后的输入核对。
- 离线动作试验用相同的本地环境独立重跑一次。46 份输入和 6 个计算文件用 NumPy 逐字段比较完全一致。对主要四种运行和 52 次改写再做终态打分，结果文件逐字节相同。这些是同环境的一致性检查，不等于独立实验室复现。
- 数值文件公开的是限定评分和统计复核所需的信息。若要检验短续写原文、动作相机的像素，或改变哪个物体算作手里物体，需要按流程自行重新采集。统计脚本不会访问网络或启动服务。
