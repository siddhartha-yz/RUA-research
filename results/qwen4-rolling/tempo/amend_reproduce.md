# 改令任务的记录与复算

[实验结论](amend.md) · [评测方案](amend_plan.md) · [原始训练及服务设置](speed.md) · [纠偏动作权重](late.md)

## 用公开数据复算

进入本目录，使用 Python 3.11 和 NumPy。逐次文件去掉了文本推理内容和模型张量，包含输入、初态和动作摘要、时钟、语言读出的分数、接触和放稳情况。直接运行下面几行会重新按题配对，得到表格数字和 20,000 次按起点重抽的区间。各行是独立生成，不能保证随机性或服务器负载完全相同。完整视频、原始高频观测和模型参数不在这些压缩文件中。

~~~bash
for name in live-dev amend-live
do
    python amend_stats.py "$name.gz" | cmp - "$name.json"
done
for name in effect-dev effect
do
    python amend_effect.py "$name.gz" | cmp - "$name.json"
done
~~~

- [live-dev.gz](live-dev.gz) 为选定方法前的探索。含 13 组各 36 次、2 组各 72 次。早期的 stream 将新内容接在模型自己的推理中，做成 10/36。后续把新信息标成用户发言、试过是否中止、早抓门槛、不同动作权重等，不能把各版本间差异归为一个原因。最后使用新动作权重的 role、fresh 在开发集做成了 55/72 和 59/72。[开发阶段重放](effect-dev.gz)只用该 role 组。
- [amend-live.gz](amend-live.gz) 中 role、fresh、brief、off、ora、raw、direct 依次为保留旧推理、重新读题、首段 16 步后重读并用投机解码、关思考、Ora 语言端、原生 π0.5 读全题、原生 π0.5 读目标短句。每组 144 条。指标定义在[聚合程序](amend_stats.py)。保留原物是 keep，换物是 switch。按原任务和新版任务是否完全一致另有 same_goal。所有的思考长度指词元个数，不能直接换成时间。
- [effect.gz](effect.gz) 中 identical、flip、coast、defer、instant、correct、wait、mean 的具体定义见[动作的更新方式](amend_swap.py)。七组各 144 次，交换组 134 次。动作网络每次都读自身相机。交换的是最后送入线性映射的隐状态，包括最后一项与最近 16 项的均值。只在原样重放确认能复现、双方都有更新决定时解释交换结果。作答前的最后一次读出不会用到后面写出的答案。

## 重采集

准备同一版 LIBERO、模型和仿真环境，用前两份文档得到 join_partial_1/5200.pt、depth/smooth.npz、offq/off.npz、ora_plain/smooth.npz。使用[运行脚本](launch.sh)按不同配置重启对应服务。服务与客户端使用相同的环境变量，LP 指向仿真 Python，QLM_PY 指向语言客户端 Python。src 指向本目录。原始记录都使用相对路径。每次服务执行完一组再运行下一组，显存需容纳服务、动作网络和相机。驱动报告每张 RTX 4090 约 48 GiB。

~~~bash
set -euo pipefail
export TEMPO_SAVE_INPUTS=1
python "$src/amend_tasks.py" update-test.json test --count 12
python "$src/amend_tasks.py" update-dev.json dev
args=(--count 12 --times 20 36 --locked --spread 0.015)
motion=(--weights join_partial_1/5200.pt --minimum 0.50 --early 0.15 --policy hold)
run_update() {
    "$LP" "$src/amend_world.py" "$1" update-test.json --modes "$2" --readout "$3" --effort "$4" "${args[@]}" "${motion[@]}"
}
# 普通 Qwen4 服务，TEMPO_MTP=0 Q4_EVENT=1
run_update change_role role depth/smooth.npz high
run_update change_fresh fresh depth/smooth.npz high
run_update change_serial serial offq/off.npz off
# 投机 Qwen4 服务，TEMPO_MTP=1 TEMPO_NDRAFT=2 Q4_EVENT=0
run_update change_brief brief depth/smooth.npz high
# Ora 语言端，TEMPO_ORA=1 TEMPO_MTP=0
run_update change_ora brief ora_plain/smooth.npz low
# 原生 OpenPI，保留原权重，不加载后续的装篮适配器
unset OPENPI_ADAPTER
"$LP" "$src/amend_world.py" change_pi update-test.json --modes direct,raw "${args[@]}"
series=(change_role change_fresh change_brief change_ora change_serial change_pi)
"$LP" "$src/replay.py" audit "${series[@]}"
"$LP" "$src/durability.py" durable "${series[@]}"
python "$src/amend_records.py" my-live.gz
python "$src/amend_stats.py" my-live.gz >my-live.json
python "$src/temporal_site.py" depth/verify depth/smooth.npz depth/temporal.npz
"$LP" "$src/amend_swap.py" change_role roleX join_partial_1/5200.pt --modes identical,flip,coast,defer,instant,correct,wait,mean
"$LP" "$src/replay.py" audit roleX
python "$src/amend_effect.py" my-effect.gz --root . --records my-live.gz
python "$src/amend_effect.py" my-effect.gz >my-effect.json
~~~

[实测提取](amend_records.py)核对每条动作来自哪次请求、当时已经到达的语言信号、消息后的第一条新命令、墙钟、独立物理重放和成功后的稳定性。[重放提取](amend_effect.py)另核对改变发生前的一切命令和物理状态。录像从保存的初态和命令重新渲染，见[字幕与断言](amend_film.py)。重跑不会逐字复现生成，也不承诺逐毫秒一致。
