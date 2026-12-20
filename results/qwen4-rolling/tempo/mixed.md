# 加入不同起手姿势后，什么时候还会失败

**Qwen4 在 80 次换单中放稳 75 次，两道相反要求都做成 36 对。** 从交付请求到稳定放手，成功中位 5.80 秒。直接告诉原版 π0.5 最终目标，它完成 78 次，成功中位 5.23 秒。两边都成功的 73 次里，逐题相除再取中位是 1.086。失败按 12 秒计，Qwen4 平均多花 0.75 秒。

[55 秒录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/tempo-mix-2026-12-20) · [逐次数据](mixed_runs.json.gz) · [统计和失败清单](mixed_metrics.json) · [复算代码](mixed.py) · [原题与记分](main.md)

这里是用同一批题排错后的探索性复测。[第一次测试](main.md)只有 58 次放稳。随后发现训练示范中的机械臂从一个固定姿势出发，测试时会变化。[配平训练量的试验](arm.md)确认增加起手姿势有用。这次把原来的 1,308 段示范和起手姿势有变化的 1,324 段合起来训。仍有五个目标、同一个场景。增加了样本量，也把训练从 12,000 次更新延长到 20,000 次，不能把提升全算在新的姿势上。

## 任务成功和总耗时

每行 80 次，每个起点换两种要求。成功以 12 秒内放稳并松开为准，平均用时包含所有失败。首次放稳后再发 50 步中性命令，表中分别列出末步满足、每步都满足稳定条件的次数。原文将末步通过写成了持续通过，本次按逐次记录中的 after 和 held 更正。后面 2.5 秒不计入原来用时。所有时间都包含思考和运动，模型已经预热。

|输入|放稳|两题都做成 / 40|成功中位秒|平均秒|末步通过 / 每步通过|
|---|---:|---:|---:|---:|---:|
|原版 JAX π0.5，提前告知答案|78|38|5.23|5.81|75 / 72|
|原版 JAX π0.5，完整换单题|28|0|5.83|9.92|27 / 25|
|Amazon Ora-BF16 语言端，新的动作网络|42|9|7.58|9.70|40 / 39|
|Qwen4，上一版只用 461 段的动作网络|68|32|5.85|6.96|60 / 57|
|**Qwen4，新的动作网络**|**75**|**36**|**5.80**|**6.56**|**67 / 67**|

π0.5 的两组记录沿用第一轮。两种语言模型各自重新计算，使用同一个新动作网络，双相机和手部状态实时更新。Qwen4-35B-A3B-FP8 与基于 Qwen3.5-9B 的 Ora 各从原生词表投影里读出五选一的去向。Ora 原生双臂动作接口在这组单臂仿真里没用。Astra 只在[原始直接指令](matched.md)有外部对齐记录。这批 80 个换单任务没有 Astra 成绩。

- 以 40 个起点为单位，在两类题中各抽取整对，重采样 10,000 次。和提前知道答案的 π0.5 相比，成功率差 −3.75 个百分点，95% 区间 −11.25 到 +2.50。共同成功用时比的区间为 1.052 到 1.117。平均多花 0.31 到 1.21 秒。不能据此认定成功率相等。
- 同一 π0.5 改读完整题，Qwen4 多完成 47 次，计入失败平均少花 3.36 秒。这只说明给定桌面和问题下的表现。五个目标从训练开始就固定，机器人的运动不能外推到别的任务。
- Qwen4 的早期物品判断正确 79 次，最终去向及时正确 78 次。80 次都在收到去向前动手，领先中位 2.14 秒。Ora 最终及时选对 43 次。两组 10,491 和 15,520 个 50 毫秒周期均无超时。延长观察时，Qwen4 有 8 次又碰到物体，75 次物体最后都还在目标处。
- 固定第一轮 80 次的语言信号和发出时刻，换动作网络重走，每一步重新观察。只用新增数据训练 12,000 次，完成 66 次。合并训练后，三个种子分别是 75、72、73 次，原来是 58 次。第一次合并训练挽回 17 次，没有丢掉原来成功的任务。语言重算和沿用旧信号碰巧都做成 75 次，不能把两者当独立重复。

## 为什么最终选对还会失败

录像第二题要求把酒瓶放上柜顶。系统在 0.20 秒误以为要拿碗。2.20 秒，完整决定已经改为酒瓶去柜顶。此时待执行队列长度为零，2.25 秒就发出根据新决定算的运动。2.30 秒仍碰到碗，2.90 秒把碗提起，5.00 秒把碗放稳在盘子里。**删掉最初的拿碗信号，保留 2.20 秒的最终决定，仿真第 146 步就做成了原题。** 这里的 7.30 秒由 146 个模拟步换算，属于离线复查。

对于这一次失败，继续优化丢弃旧动作的延迟作用有限。还需要考虑机械臂已经走到了哪里，以及动作网络在这种姿势下是否学过改道。其余四次失败中，两次最后选错，两次选对但没按时做成。后一组里都已经提起了正确物品。它们不能照搬第一例的解释。

## 只交换语言模型给出的决定

把 80 次实际运行从头重放，原样输入时每一步的物理状态、动作和判定全部对齐。保留自己的早期物品、当前手臂姿势、最终决定的到达时间，把最后收到的 2,048 维向量换成同一起点、另一个要求的向量。每步观察交换之后的新画面。

- 80 次都在原来的物理轨迹上走到换入时刻。78 次从下一步开始动作不同。余下 2 次两道题选到了同一个去向。
- 只看交换前两道题的最终去向都读对的 76 次。原要求放稳从 73 次降到 0 次，放稳到对方目标有 75 次。
- 保留自己最终的决定、删掉提前动作有 74/80 次放稳。删掉最终决定则是 0/80。只知道物品时，动作端被教过拿起再保持。只凭删除后的失败并不能确定是语言端在选去向。

这里验证了语言模型确实控制了这一个关键决定。动作仍限在五种经过训练的组合。它没检验在未知物体上能否执行，也没检验推理到一半时能不能主动撤销一个错误的抓取。

## 重新统计或运行

在这个目录中运行以下命令即可从公开的逐次数据复算。另需同目录的 [main_runs.json.gz](main_runs.json.gz) 和 [arm_runs.json.gz](arm_runs.json.gz)。

~~~bash
python mixed.py mixed_runs.json.gz > rebuilt.json
cmp rebuilt.json mixed_metrics.json
~~~

完整重跑先按[环境和原始采集](reproduce.md)、[首次正式测试](main_reproduce.md)及[起手姿势实验](arm.md)准备。下例在数据目录中执行，src 指向本目录。动作更新时使用当前的双相机图、当前和上一步的手部读数及上次动作。两组语言指令各自在相应独占服务就绪后运行。三个动作网络文件的 SHA-256 前 20 位依次为 e113481c6b52d2ef9a98、8c26417337d5ee25769c、5939f819507963a43aae。

~~~bash
set -euo pipefail
export PI_GRAPH=1 TEMPO_SAVE_INPUTS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$LP" "$src/pose.py" collect diverse/jitter --start 200 --count 180 --spread 0.020
(cd diverse && "$LP" "$src/branch.py" routes --start 200 --count 180 --render --upright)
data=(--rack route --only-pairs --nominal 96 --jitter 180)
"$LP" "$src/student_train.py" diverse diverse/routeall "${data[@]}" --steps 12000 --seed 63195
"$LP" "$src/intervene.py" holdq/parallel revarfull diverse/routeall/12000.pt read1.npz --modes replace
for i in 1 2 3; do
  target="more/$i" dest="mixctrl/$i"
  if [[ "$i" == 1 ]]; then target=combined dest=revarmix; fi
  "$LP" "$src/student_train.py" . "$target" "${data[@]}" --add diverse --steps 20000 --seed "$((63194+i))"
  "$LP" "$src/intervene.py" holdq/parallel "$dest" "$target/20000.pt" read1.npz --modes replace
done
args=(--split test --count 20 --weights combined/20000.pt --tokens 1536 --modes parallel --clear)
TEMPO_ORA=0 TEMPO_QUESTION=brief "$LP" "$src/joint.py" mixQ "${args[@]}" --readout read1.npz
TEMPO_ORA=1 TEMPO_QUESTION=base "$LP" "$src/joint.py" mixOra "${args[@]}" --readout orabase1.npz
"$LP" "$src/intervene.py" mixQ/parallel mixflip combined/20000.pt read1.npz
"$LP" "$src/replay.py" audit mixQ mixOra mixflip revarfull revarmix mixctrl
"$LP" "$src/durability.py" durable mixQ mixOra
python "$src/mixed.py" mixed_runs.json.gz --root .
~~~

[视频排版](mix_film.py)取 roster 012 的第二题和 transfer 003 的第一题。前六条是原速计时运行，最后一条为删掉误抓信号的重放。画面用保存的控制量重新渲染，没用来替换计时。
