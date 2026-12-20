# 第 1.6 秒再改拿另一件，怎样把 13 次成功变成 154 次

手指已经伸向酒瓶，现在要拿碗。两种动作网络在接到消息时都会扔掉没发出去的旧命令。以前的新示范来自让 π0.5 临时接管，它在这个位置往往自己也抓错。现在从同一张桌子已有的成功记录中找到「抓碗前手在哪里」。从手已到达的位置，先抬高，再接到那一次抓碗的姿态，随实际手位调整后续动作。只把在仿真里真的走成功的后半段给动作网络模仿。**测试时没有示范、接管控制器、目标坐标或复位。**

[36 秒原速录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/tempo-late-2026-12-20) · [测试前的方案](https://github.com/siddhartha-yz/RUA-research/blob/b11bd16a32f7d3bcdd149ace291a412cd4808871/results/qwen4-rolling/tempo/late_plan.md) · [3,840 次新测试](late_runs.json.gz) · [汇总与区间](late_metrics.json) · [训练和重复记录](late_pilot.json.gz) · [重复结果](late_pilot_metrics.json)

## 拿错物品的惯性，清空动作队列后还在吗

这里直接给出新目标，专门看动作能力。**没有运行语言模型，秒数只含 20 Hz 的模拟时间。** 上一轮只在 0.8 秒改物时改善明显。新一轮在 32 个留出的起点，每个起点先向两种物品各伸手 32 步，再分出五种正确要求。每个起点产生 5 种先伸错和 5 种先伸对的情况。每次训练各测 160 次伸错、160 次伸对。下面三列使用不同训练种子，在同一批物理起点测试。

|伸错手后，什么时候知道要求|训练用的示范|第 1 组|第 2 组|第 3 组|曾抬起旧物品，合计|通过后再稳定 2.5 秒，合计|
|---|---|---:|---:|---:|---:|---:|
|第 1.6 秒同时给物品和去向|原纠偏示范|13/160|13/160|12/160|406/480|37/480|
|同上|重做纠偏示范|154/160|155/160|153/160|0/480|408/480|
|第 1.6 秒给物品，第 3.2 秒才给去向|原纠偏示范，部分遮去向|17/160|21/160|20/160|398/480|58/480|
|同上|重做示范，部分遮去向|152/160|158/160|158/160|0/480|411/480|

主比较 38/480 提高到 462/480。新方法多做成 425 次，丢掉 1 次。合并三次训练后，32 个物理起点各自的成功数都增加了。按照起点把同桌的所有任务和三次训练结果一起重抽 10,000 次，成功率提高 **88.33 个百分点**，95% 区间 83.75 至 92.50。它衡量这三组训练下新起点的不确定性，不把 480 个方向当 480 个独立场景。把继续稳定也算进去，提升 77.29 个百分点，区间 72.08 至 82.08。失败计满 12 秒，模拟平均用时从 11.66 秒降至 6.97 秒。

- 同时给新目标时，改之前已有 48/480 次检测到接触，旧方法做成 2 次，新方法 46 次。**没有一次在改令前已把旧物体提起来。** 接触标准来自每个控制步后的手指接触标志。实验没有覆盖抓在手里再改拿别的。
- 如果本来就向正确物品伸手，立即给完整要求，完成从 468/480 变成 464/480。分两次告知时从 468/480 变成 460/480，持续稳定从 401 次降到 385 次，差 −3.33 个百分点，区间 −5.83 到 −0.83。这里存在代价，不能保证改向能力免费获得。
- 分两次告知的版本也改变了训练中的遮挡方式。不能说去向迟到就会提高成功率。我们逐条检查了在去向揭示前，同一物品的不同去向得到的动作和完整物理状态都相同。

## 还有一个明显的不稳定点

主比较里用新示范做成 462 次，继续给零位姿增量、保持最后的夹爪指令，又走 50 步。54 次至少有一步不再满足稳定要求，**53 次集中在把酒瓶放在柜顶**。这一个去向放稳 93/96，连续稳定只有 40/96。去酒架放稳 86/96，连续稳定 85/96。碗去三个地方的 283 次成功全部保持。

这个集中现象是在看过主结果后追加核查的。53 次柜顶失稳里，53 次给的都是张开夹爪的命令，45 次重新检测到接触，52 次每一步都还满足柜顶位置条件，53 次在最后一帧仍满足位置条件。这批试次的最大位移中位数为 2.41 毫米。40 次到结束时仅因最近十帧有接触而不合格。测试在首次稳定后切到固定零增量，未能评估让模型继续主动收手的效果。不能说有 53 个酒瓶掉下来了。

## 新旧示范差在哪里

- [旧训练](redirect.md)里 288 个前半段各分出五条要求，1,071/1,440 条走通。只有 363 条明确朝错误物品伸手，其中 233 条走通。用同样的方法重复三次，原先 24 个起点上 0.8 秒改物分别完成 82、82、83 次，1.6 秒改物只有 9、14、14 次，每次 120 题。只给普通动作加练的对照在 1.6 秒时三组都是 0/120。
- [新示范生成](reclaim.py)从已有五个成功分支的 288 个起点出发，1,399/1,440 条成功。明确伸错的 717 条中成功 692 条，包括已经运动 35 至 38 步的 106/111。可以用来训练的纠偏起始帧从 29,988 增加到 39,172。分叉后前 28 步可作监督起点，每次预测最多 8 步。
- 每次都从同一个已学过 2,632 条示范的 807 万参数网络出发，每批 128 个起始点，纠偏占 32 个。继续更新 5,200 步。两种方案更改了教师、出现错误的时刻、等待、有效示范数和起点筛选，实验支持整套数据生成方法，尚不能区分各因素贡献。动作空间仍局限于当前桌面上的五种任务。[实时语言改令另测](amend_plan.md)。
- 录像选取第一组训练的第一个起点 18200，先朝酒瓶伸手再拿碗上柜顶、先朝碗伸手再送酒瓶去酒架。三栏前 32 步的动作和物理状态逐个核验。两例用于展示行为，汇总包含失败例。

## 复算

在本目录只需 NumPy，第一条读取本目录上一轮的 redirect_runs.json.gz，第二条还读取新训练示范摘要。文件保存每一条分支的结果和对应的训练配置，未包含原始图像与模型权重。

~~~bash
python late_score.py late_pilot.json.gz --pilot | cmp - late_pilot_metrics.json
python late_score.py late_runs.json.gz | cmp - late_metrics.json
~~~

重新采集先完成[前一轮步骤](redirect.md)，以下从同一私有目录执行。src 指向本目录，LP 指向仿真环境。需要分片时，在支持的脚本使用 --workers 和 --rank，每一步全完成再做下一步。训练数据和命令前缀在所有对照间复用。

~~~bash
set -euo pipefail
base=combined/20000.pt
fit=(--rack route --only-pairs --nominal 96 --jitter 180 --add diverse --steps 5200 --seed 23849 --initial "$base" --lr 0.00009 --train-cases 288 --span 28 --corrective 0.25 --require-replay)
"$LP" "$src/repeat_reach.py" . rep "${fit[@]}" --corrections recover_train --runs plain-2,new-2,plain-3,new-3,partial-1,partial-2,partial-3
testset=(--start 14000 --count 24 --salt 542129 --arrive 16,32 --follow heldprior)
for m in rep_plain_2 rep_new_2 rep_plain_3 rep_new_3
do
    "$LP" "$src/options.py" "$m/5200.pt" "held_$m" "${testset[@]}" --modes wait,bowl,wine
done
"$LP" "$src/options.py" recover_all/5200.pt lagnew1 "${testset[@]}" --modes bowl,wine --site-delay 32
"$LP" "$src/options.py" rep_partial_1/5200.pt lagpart1 "${testset[@]}" --modes bowl,wine --site-delay 32
"$LP" "$src/reclaim.py" "$base" rescue --count 288
"$LP" "$src/replay.py" audit held_rep_* lagnew1 lagpart1 rescue
"$LP" "$src/repeat_reach.py" . join "${fit[@]}" --corrections rescue --first-case 16500 --runs new-1,partial-1,new-2,partial-2,new-3,partial-3
for i in 1 2 3
do
    "$LP" "$src/late_matrix.py" "late$i" "$i"
    "$LP" "$src/replay.py" audit "late$i"
    "$LP" "$src/durability.py" durable "late$i/join_new_$i" "late$i/join_partial_$i" --goal-file 4
done
python "$src/late_score.py" my_pilot.json.gz --pilot --root .
python "$src/late_score.py" my_runs.json.gz --root .
# 合并自己的记录时同时提供上一轮的 redirect_runs.json.gz
cp my_pilot.json.gz late_pilot.json.gz
python "$src/late_score.py" my_pilot.json.gz --pilot --folder .
python "$src/late_score.py" my_runs.json.gz --folder .
~~~
