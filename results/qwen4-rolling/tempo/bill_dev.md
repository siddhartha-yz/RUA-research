# 算完才知道拿哪个，抢跑会带来什么代价

以下 80 次是开发题，参与了方法选择。与[另外 80 次的预定测试](bill_lock.md)分开。每次都给 Qwen4-35B-A3B-FP8 同样格式的请求和两张相机图。它一边生成语言，一边把内部状态交给动作网络。语言模型看最初的现场，动作网络随时看新图。这里还没做途中改令。

**算完才知道拿哪个物品时，强制在第 16 个词元出炉就动手，放稳从 35/40 降到 20/40。** 预先说了拿什么时，提前动手就很划算。固定同样的推理过程，强制早动和等到最后都做成 37/40，前者每题少花 1.90 秒。两种情况都在下面的重放表中。

## 举一个真实例子

下单时要选择净积分居中的一项。净积分等于获得减去消耗再加奖励。保持房间和机械臂一模一样，只换两个数字的位置。

|选择|第一题的三个数字|净积分|第二题的三个数字|净积分|
|---|---:|---:|---:|---:|
|把碗放上盘子|43，4，16|55|43，4，16|55|
|把碗放上炉子|24，12，13|25|24，3，13|34|
|把酒瓶放上柜顶|54，3，7|58|54，12，7|49|

第一题的正确动作是抓碗，第二题必须抓酒瓶。这样的题有 20 对。另外 20 对先告诉机器人要拿什么，积分只决定放到哪里。提供给模型的是[英文原题](bills.py)和图像，无题型标签、答案或代码计算出的积分。每种问题各 40 次。

## 同一段语言里到底能不能读出物品

Qwen4 准备给出答案时的向量有 2,048 个数。请求要求先说放置位置，再说物品。我们冻结 Qwen4，训练两组很小的线性映射，一组读位置，另一组读物品。固定同一次生成、同一份读位置的映射，把读物品的输入从最后一个向量改成截至该位置的 16 个向量的均值，并用同一批训练题重拟合物品映射。以下统计只看读出的选择。训练接口只用 400 个查找题、320 个调换分配题，没有积分题。训练时无法取到回答位置的例子会排除，低思考有 715 个可用，高思考有 718 个。

|思考设置|位置读对|物品读对，最后一个|物品读对，最近 16 个|合成选择正确，最后一个|合成选择正确，最近 16 个|
|---|---:|---:|---:|---:|---:|
|高|78|67|79|69|77|
|低|67|71|76|62|67|

分母都是 80。合成时给五种已学过的物品、地点组合各打一个分，取物品分和位置分之和。即使两个分数中单看某一个不是最高，合起来也可能选对。高思考时新接口改对了 8 次，改错 0 次。**在这批题上，只看最后一刻很容易低估语言模型已经算出的信息。** 不能凭这组结果推断换成别的题型、别的回答格式也会如此。[逐题选择](bill_dev_items.json.gz) · [同一生成下的读出比较](compare_items.py)

## 让手真的动起来

每一行独立运行，语言重新计算。[计时协议](protocol.md)从收到图和题目算起，含语言、运动与松手放稳，20 Hz 不暂停，失败计 12 秒。高、低思考下的思考词元中位数约 305 和 129。表中“提前”是早期判断达到阈值，控制端接受它并开始尝试拿东西。“两题都成”要求同一场景两条不同要求都放对。“再放 2.5 秒”指加发 50 步中性命令时每一步都满足稳定判据，比只看第 50 步严格。附加观察不计入任务时间。

|Qwen4 与动作接口|提前，其中选对物品|及时选对完整目标|放稳 / 80|两题都成 / 40|成功中位秒|计失败平均秒|再放 2.5 秒|
|---|---:|---:|---:|---:|---:|---:|---:|
|低，最后一个|35，34|66|64|26|6.30|7.59|56|
|低，原向量直接进动作网络|35，34|61|59|21|6.25|7.88|49|
|低，最近 16 个|36，35|67|63|24|6.40|7.67|55|
|高，最后一个|28，26|66|63|24|7.20|8.46|54|
|高，最近 16 个|30，28|77|71|31|7.45|7.93|63|

- 高思考且看最近 16 个状态时，已知物品的 40 次中提前 27 次，全对。必须先算的 40 次中提前 3 次，错了 2 次。两个组分别完成 36、35 次。整体表现有代价，计入失败仍比低思考的同类接口慢 0.27 秒。生成文字里提到正确地点的有 66 次，受用词匹配影响，不能直接当作内部表征读对的次数。
- 第二行用一个 861.5 万参数的动作网络直接接收 2,048 维向量，保留早期放行判断。完整目标读出只作监测。拿第一行的语言输入和送达时刻给这个动作网络，重放做成 62 次。两种接口都受限于动作训练。原向量已经能用于控制，这里没有证据说明它的泛化更强。
- 删除原来还没发出的动作很快。第五行的 80 次中，全部在最终决定送达的下一个控制周期就执行了据此新算的动作。先拿错并且后来选对目标的试次中，成功挽回 0 次。这正是[学习中途改抓的动机](redirect_plan.md)。

## 如果把同一份思考提前或延后交给手

以下是在模拟器里改动“是否让手先动”，保留最后决定及其时刻，重新根据当前相机算动作。强制早动只用最早的 16 个向量，照样要等到原来的时刻才能得到最终决定。重放按每步 50 毫秒累计模拟时间，不能作为新的实测墙钟成绩。每格为 **放稳次数 / 40** 和计失败的平均模拟秒数。

|高思考，最近 16 个状态|照录制重放|每次都抢先拿|每次都等算完|
|---|---:|---:|---:|
|已知物品|36，7.10|37，6.37|37，8.27|
|必须先算出物品|35，8.77|20，9.07|37，8.67|

两种强制策略各有擅长的题型。学习到的触发办法在应该等时还有误抓，在可以动时也会多等。低思考、最后一个向量的版本在需要先算的组中从 29 次降到 15 次，方向一致。计时结果仍需在新题上验证。

## 语言向量有没有改变真实行为

每次把原题决定送达之前的所有动作固定，换入另一道题在回答前的向量，保持时刻、动作网络和初态不变。接下来从新的物理状态继续闭环。两题均被正确读出的 74 个方向中，高思考版原本完成本题 67 次。替换后 71 次做成另一题，完成原题 0 次。不筛选的 80 次中分别有 75 次和 1 次。删除最后决定，完成原题 0/80。

直接传 2,048 维向量也能产生这种效果。两题均被正确读出的 44 个方向中有 38 次完成另一题，全部可交换的 76 次中有 54 次。未交换重放都已逐步核对动作、物理状态和评测值。这个干预能检验语言决定的因果作用，不能说明机械臂能做五种组合以外的任务。

## 复算

[400 次计时和 1,274 次干预重放](bill_dev_runs.json.gz) · [统计与按起点重抽的区间](bill_dev_metrics.json) · [预先登记的测试方法](bill_lock.md)。在本目录运行，依赖 NumPy。

~~~bash
set -euo pipefail
python carry_stats.py bill_dev_runs.json.gz > current.json
cmp current.json bill_dev_metrics.json
python compare_items.py bill_dev_items.json.gz
~~~

重新采集先按[运行说明](main_reproduce.md)与[混合训练](mixed.md)准备动作网络、语言服务和数据目录。src 指向本源码目录，LP 指向仿真环境的 Python。非计时采集可并发，正式控制时独占服务。不同批次和服务实现可能导致生成不同。以下给出重跑流程，省略环境路径。

~~~bash
set -euo pipefail
export TEMPO_SAVE_INPUTS=1 TEMPO_ORA=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$src/bills.py" dev bills-dev.json
for base in no_menu depth; do
  flags=() max=896
  if [[ "$base" == depth ]]; then flags=(--high); max=1024; fi
  python "$src/ground.py" train "$base" --image-map lookup.json --style verify --limit "$max" --parallel 4 "${flags[@]}"
  python "$src/compatibility.py" cards "$base" --style verify --limit 1024 --parallel 4 "${flags[@]}"
  target=v16
  if [[ "$base" == depth ]]; then target=deep16; fi
  python "$src/readiness.py" "$base/verify" "$base/$target" --early mean16
  python "$src/readiness.py" "$base/verify" "$base/smooth" --early mean16 --history 16
done
"$LP" "$src/student_train.py" . verifiedraw --rack route --only-pairs --nominal 96 --jitter 180 --steps 20000 --seed 63195 --add diverse --language-samples no_menu/verify --include-cards --pickup mean16
run_method() {
  local name=$1 model=$2 size=$3 readout=$4 swap=$5
  "$LP" "$src/hidden_motor.py" "$name" --weights "$model/20000.pt" --readout "$readout.npz" --script bills-dev.json --modes parallel --minimum 0.5 --factor --effort "$size"
  if [[ "$swap" != skip ]]; then
    "$LP" "$src/intervene.py" "$name/parallel" "$swap" "$model/20000.pt" "$readout.npz" --hidden --modes identical,flip,force,defer,mute
  fi
}
run_method v16play combined low no_menu/v16 v16fx
run_method devraw16 verifiedraw low no_menu/v16 rawcheck
run_method deepplay combined high depth/deep16 skip
run_method hsmooth combined high depth/smooth hfxsmooth
run_method lsmooth combined low no_menu/smooth skip
"$LP" "$src/intervene.py" v16play/parallel toRaw verifiedraw/20000.pt no_menu/v16.npz --hidden --modes replace
"$LP" "$src/replay.py" audit v16play devraw16 deepplay hsmooth lsmooth v16fx rawcheck hfxsmooth toRaw
python "$src/carry_stats.py" bill_dev_runs.json.gz --root .
python "$src/compare_items.py" bill_dev_items.json.gz --root . --runs bill_dev_runs.json.gz
~~~
