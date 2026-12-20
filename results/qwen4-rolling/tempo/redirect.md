# 手伸错了，什么训练能让它真的改向

**伸手 0.8 秒时告诉它改拿另一件东西。** 原版做成 1/120，继续用普通示范训练做成 0/120。学习从伸错位置接着抓的示范后做成 **82/120**。同一个动作网络晚 0.8 秒才拿到新要求，只做成 9/120。越晚改，训练时能收集到的成功纠偏也越少。

[37.6 秒三栏录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/tempo-redirect-2026-12-20) · [实验前写下的方案](redirect_plan.md) · [逐次记录](redirect_runs.json.gz) · [汇总与区间](redirect_metrics.json)

这里把语言端的答案直接给动作端。测试隔离出一个问题，即使 Qwen4 已选对而且程序已经清空旧动作，手有没有学会从现在的位置改向。横轴是物理仿真时间，未计入语言模型、图像编码和动作推理耗时。不能用这组数字宣称改令已经实现实时闭环。

## 120 次怎么算

同一桌上有黑碗和酒瓶。碗可以放盘子、炉子或柜顶，瓶子可以放酒架或柜顶。24 个留出起点各有 **5 次明确伸错**。例如最终要放碗的三次都先让手去拿酒瓶。反过来两次先去拿碗。早期只给物品，随后给出完整目标。两侧的动作命令、仿真状态在切换前逐步相同。每个网络每个时刻还测了先伸对手、等待、混合两种条件、取两组命令的均值。每个网络共有 1,200 次，和用于训练的重置分开。

|新目标何时到|此前的行为|原版|等量加练普通示范|掺入纠偏示范|
|---|---|---:|---:|---:|
|0.8 秒|明确伸错|1|0|**82**|
|0.8 秒|明确伸对|115|116|117|
|0.8 秒|等着|115|116|112|
|0.8 秒|两种物品条件各占一半|63|63|96|
|0.8 秒|两种动作取平均|64|66|94|
|1.6 秒|明确伸错|0|0|**9**|
|1.6 秒|明确伸对|117|117|119|
|1.6 秒|等着|116|118|113|
|1.6 秒|两种物品条件各占一半|50|57|64|
|1.6 秒|两种动作取平均|52|51|56|

每格分母均为 120。主比较中，24 个起点都至少救回 1 次，和等量加练相比净增 68.3 个百分点。按起点整组重抽一万次，95% 百分位区间为 60.8 至 75.0 个百分点。晚改的增益仅出现在其中 5 个起点。所有区间只描述起点差异，两个续训版本各用同一个训练种子。等着再动的表现还有下降，需另测训练随机性。

完成要求在 240 步内提起指定物品至少 25 毫米，在末帧达标，最近十帧至少九帧达标，十帧内没有夹爪接触，物品各帧相对末帧的位移均不超过 10 毫米。按原始指令重放核验每步物理状态和事件。达标后另发 50 步保持夹爪命令的零运动指令。82 次中有 72 次全程维持判据，76 次在追加的最后一帧达标。若要求再稳满 2.5 秒，主比较是 **72 对 0**。

## 它具体学到了哪一步

- **早改时，主要救回了选物。** 120 次里，切换时没有一只手已碰到这两件物体。普通加练仍有 116 次提起了旧物品，纠偏版只有 1 次。纠偏版提起正确物品 94 次，最终放稳 82 次。录像第一组改拿黑碗，普通版继续把酒瓶放上柜顶。
- **改拿酒瓶仍很差。** 各 24 次中，改拿碗去盘子、炉子、柜顶分别成功 21、22、23 次。改拿酒瓶去酒架、柜顶仅 2、14 次。第二段录像选了去柜顶的成功例子，额外 50 步中有 10 步未持续达标。两段都特意选择了能看清改向的例子。
- **手还没有碰到物体，也可能很难改向。** 1.6 秒时仅 18/120 已有接触或举起记录。剩下 102 次里，纠偏版仍有 82 次随后提起旧物品。接触之前已经出现了很多错误，值得单独比较更早的改向信号。单凭这组试验还无法分清手位、速度、可用监督和训练分布各占多大影响。

## 原始示范没有纠偏，监督从哪里来

冻结之前的动作网络，先让它真的向一个物品伸手。在同一仿真起点重做已发出的每条命令，把控制权交给 [RLinf 微调的 π0.5](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT)，让它按新的目标接着走。只保留后半段实际成功的示范。288 个起点，每个分成五种要求，1,440 次中有 1,071 条可用。其中明确伸错 363 次，救回 233 次。在伸错后 0.8 秒切换的是 54/63，1.6 秒只有 6/43。它们来自不同的随机起点，仍有成功样本筛选偏差。

从同一[合并训练版本](mixed.md)起步，两个网络都是 8,074,660 个参数，训练 5,200 次，每批 128 个。纠偏版换入 32 个从改向轨迹抽取的样本，其余训练目标相同。新样本起点限于改向后的前 28 步，每处预测接下来最多 8 步。两边动作端都只看双相机、手部读数、上一动作和当前目标，不使用切换时刻、真实物体坐标或成功判据。后者用于产生监督和评分。

接下来需要在语言指令真实到达时计时。尤其要检查新目标还没有算出来时，手是否已经走过最容易改向的位置。直接把 82/120 乘上语言正确率会漏掉这个时间依赖。

## 复算与重跑

公开包只含核验过的数值与截短摘要。解出 JSON 后的 runs 字段保留各版本结果，training 包括失败的教师轨迹。目录里运行以下命令。

~~~bash
python redirect_stats.py redirect_runs.json.gz | cmp - redirect_metrics.json
~~~

重新运行需准备[环境与示范](reproduce.md)、[合并权重与数据](mixed.md)和 RLinf π0.5 的推理环境，以下从私有数据目录执行，src 为本目录的绝对路径。按单进程列出，耗时较长的物理试验可用 --workers 和 --rank 拆开，等待各进程全部结束后再进行下一步。开发记录也填入汇总。

~~~bash
base=combined/20000.pt
"$LP" "$src/options.py" "$base" options
dev=(--start 13000 --count 6 --salt 7031563 --arrive 16,32)
"$LP" "$src/options.py" "$base" optmatch "${dev[@]}"
"$LP" "$src/rebranch.py" "$base" rebranch
"$LP" "$src/rebranch.py" "$base" recover_train --start 13100 --count 288 --random --modes bowl,wine,mean,mix --arrive 8,12,16,20,24,28,32 --spread 0.015
"$LP" "$src/replay.py" audit recover_train rebranch options optmatch
fit=(--rack route --only-pairs --nominal 96 --jitter 180 --add diverse --steps 5200 --seed 23849 --initial "$base" --lr 0.00009)
"$LP" "$src/student_train.py" . recover_control "${fit[@]}"
for n in 32 288; do
  dir=recover32
  if [[ "$n" == 288 ]]; then dir=recover_all; fi
  "$LP" "$src/student_train.py" . "$dir" "${fit[@]}" --corrections recover_train --train-cases "$n" --span 28 --corrective 0.25 --require-replay
done
for dir in recover_control recover32; do
  "$LP" "$src/options.py" "$dir/5200.pt" "r_$dir" "${dev[@]}"
done
testset=(--start 14000 --count 24 --salt 542129 --arrive 16,32)
"$LP" "$src/options.py" "$base" heldprior "${testset[@]}"
"$LP" "$src/options.py" recover_control/5200.pt heldlonger "${testset[@]}" --follow heldprior
"$LP" "$src/options.py" recover_all/5200.pt heldcorrect "${testset[@]}" --follow heldprior
"$LP" "$src/replay.py" audit r_recover_control r_recover32 heldprior heldlonger heldcorrect
python "$src/redirect_stats.py" runs.json.gz --root .
python "$src/redirect_stats.py" runs.json.gz > measured.json
~~~

各版本单独保存，缺轨迹或物理状态不一致会报错。录像用 [replay.py](replay.py) 的 --movie --overview 额外视角和 [redirect_film.py](redirect_film.py) 合成。两段分别取 14013 号先去拿瓶后改拿碗去盘子、14010 号先去拿碗后改拿瓶去柜顶，同一段三栏的前 16 步状态与命令完全一致。
