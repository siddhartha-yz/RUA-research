# 12 月 27 日的运行方法

这批实验沿用[铁路和库存](permit_plan.md)、[两段消息](reveal_plan.md)以及[单数字干预](finish_plan.md)的任务定义。旧记录保留，文件名带 27 的是本次整理的记录。下文命令都在本目录执行。

## 一、用公开记录复算

需要 Python 和 NumPy，保留断言。每行最后的 `cmp` 比对输出与仓库里保存的完整统计，成功时不会打印内容。不同的 NumPy 版本可能会在最后一位舍入上有差别。

~~~bash
set -eo pipefail
python permit_stats.py pm-main.gz pm-ora.gz pm27-pi.gz pm27-extra.gz --compare locked:old locked:wait locked:direct locked:raw locked:ora locked:contact locked:strict locked:free locked:movie locked:off contact:free strict:contact strict:free movie:off | cmp - pm27-live.json
python deadline_pairs.py locked pm-main.gz pm-ora.gz pm27-pi.gz pm27-extra.gz | cmp - pm27-deadlines.json
python reveal_stats.py rv-A.gz rv-Ora.gz rv-Pi.gz rv27-extra.gz --compare carry direct_read movie | cmp - rv27-live.json
python deadline_pairs.py carry rv-A.gz rv-Ora.gz rv-Pi.gz rv27-extra.gz | cmp - rv27-deadlines.json
python reveal_stats.py am27-live.gz --compare carry | cmp - am27-live.json
python finish_check.py live | cmp - finish-live.json
for name in locked contact strict
do
    python permit_effect.py pm27-$name.gz | cmp - pm27-$name.json
    python finish_check.py $name | cmp - pm27-$name-check.json
done
tmp=$(mktemp -d)
python finish_identity.py am27-words.gz am27-phys-raw.gz "$tmp/score.gz" "$tmp/raw.json" | cmp - am27-identity.json
cmp "$tmp/raw.json" am27-raw-effect.json
python - "$tmp/score.gz" <<'PY'
import gzip, sys
def uncompressed(path):
    with gzip.open(path, "rb") as f:
        return f.read()
assert uncompressed(sys.argv[1]) == uncompressed("am27-phys.gz")
PY
rm "$tmp/raw.json" "$tmp/score.gz"
rmdir "$tmp"
for name in am27-dev am27
do
    python amount_stats.py $name-words.gz | cmp - $name-words.json
    python amount_stats.py $name-words.gz --physics $name-phys.gz | cmp - $name-effect.json
    python finish_check.py $name | cmp - $name-check.json
done
~~~

[整批核对](finish_check.py)检查题面、正确目标、物理初态和首图，π0.5 前 48 题的两组记录须与旧文件逐项相同。实时结果里的成功数按墙钟截止，失败一律计 12 秒。固定决定的重放按 240 个模拟步计。三元数组依次为点估计、按物理摆法配对重抽 10,000 次的 2.5% 与 97.5% 分位数。共同成功题的耗时比按题目逐一相除，和含失败的两个均值之比不同。

补充诊断按原来手臂试探的方向分组，另检查手臂换落点时，隐状态的最高分选项是否也同向变化、答案开头四个词是否提到对应地点。分组和交集均为事后描述。[预先写下的主要比较](finish_plan.md)用全部题目。动作使用的是连续权重，最高分选项只用来统计。

## 二、运行环境与中断处理

实验室 RTX 4090 每张可见约 48 GiB 显存。运行中降低了并行度，后半程只保留三份 Qwen4，另最多用一张卡重放或核验。每个新启动的客户端或核验进程组设置主存软限 4 GiB、硬限 6 GiB、禁用交换，核验最多两个工作进程。这些限额不含常驻的推理服务。并行负载前后有变化，各方法的耗时只代表各自实际运行环境。

在新增铁路和库存题的最后一个分片里，发生过一次流式计数不一致（597 与 595）和一次试次前清空缓存超时。保留已写完的 123 条，第一次续跑后累计 305 条，第二次补齐 320 条。降低并行度时中断过两批未完成的物理重放或核验。续跑只跳过完整存档，不按成绩删题或挑选重试结果。

## 三、重新做实验还需要什么

公开的是脱敏的逐次数据与脚本。完整重跑还需要预先准备好的 LIBERO 仿真、动作模型、读出、Qwen4 服务、原生 OpenPI 以及依赖和旧的原始记录。以下给出本次使用的入口和分片方式。路径均相对实验目录。每条实时轨迹只用一张 GPU。机器上还有其他试次并行工作，整批实测耗时不等于把表中时间相加。

- Qwen4-35B-A3B-FP8 每张卡一个进程，启动参数见 [launch.sh](launch.sh)。配置 `TEMPO_MTP=1`、`Q4_EVENT=0`、`TEMPO_SPEC_EVENT=1`、`TEMPO_NDRAFT=2`、`TEMPO_CONTEXT=8192`、`T_STATIC=0.91`、`TEMPO_SAVE_INPUTS=1`。每个进程使用不同的本地端口和私有目录。工作进程预热、清空推理缓存后开始试次。
- 沿用冻结的动作网络 `896f035a2affad73` 和常规读出 `9d550e9ea045f58b`。关闭思考直接作答的条件另用专门读出。这里没有再训练模型。20 Hz 连续仿真，每批预测八步用四步。原生 π0.5 的 LIBERO 权重使用 JAX 后端，十步积分，每批用五步。
- 下面 `$LP` 指仿真环境的 Python，`$QLM_PY` 指语言环境的 Python。OpenPI 单独加载它的环境，不能把 π0.5 的命令和 Qwen4 服务共用一个推理客户端。

### 铁路与库存

~~~bash
# 之前已跑 0 到 5 号摆法，原题和直接给目标各 48 条。
"$LP" permit_live.py permitPi --modes raw,direct --split test --start 6 --count 26 --locked

# start 分别为 0、8、16、24，每组分到一个独立服务。
"$LP" permit_live.py pmAdded27 --modes contact,strict,free,movie,off --split test \
    --start "$start" --count 8 --locked --weights join_partial_1/5200.pt \
    --gates old=permitOne/single-82723.npz permit=permitA/permit-82723-0.15.npz \
    strict=permitA/strict-82723-0.15.npz locked=permitA/locked-82723-0.15.npz \
    defer_place=permitA/defer_place-82723-0.15.npz

"$LP" permit_replay.py permitMain forkLocked27 --kind locked --gate permitA/locked-82723-0.15.npz \
    --count 32 --methods identical no_place no_final wait
"$LP" permit_replay.py pmAdded27 forkContact27 --kind contact --gate permitA/permit-82723-0.15.npz --count 32
"$LP" permit_replay.py pmAdded27 forkStrict27 --kind strict --gate permitA/strict-82723-0.15.npz --count 32
~~~

[固定决定的回放](permit_replay.py)可用 `--workers N --rank I` 按题分工。在实时试次尚未跑齐时，先用 `--only-finished` 处理已保存的记录。最后去掉这个选项检查全部来源，补完没有结果的题。每个试次先写数组，再原子发布 JSON。重复运行跳过已完整保存的分支。

### 第二秒收到消息和图

四种条件同跑的分片覆盖摆法 0–4、5–9、10–14、15–20、21–23。单独测第一段最多 16 个词元的分片覆盖 0–7、8–11、12–15、16–19、20–23。编号从 0 开始。

~~~bash
# 每个服务设置自己的 start 和 count。两条命令分别覆盖 24 个摆法。
"$LP" reveal_live.py rvExtra27 --modes movie,static,direct_read,erase_read --split test \
    --start "$start" --count "$count" --locked --weights join_partial_1/5200.pt \
    --fixed --effort high --budget 240 --limit 768
"$LP" reveal_live.py rvFast27 --modes movie --split test \
    --start "$start" --count "$count" --locked --weights join_partial_1/5200.pt \
    --fixed --effort high --budget 16 --limit 768
~~~

### 改中间金额

~~~bash
# start 分别为 0 和 16，各用独立服务。先跑实际任务，保留它的图，再生成配对的四种后续请求。
"$LP" reveal_live.py amLive27 --amount --modes carry --split test \
    --start "$start" --count 16 --locked --weights join_partial_1/5200.pt \
    --fixed --effort high --budget 240 --limit 768
"$QLM_PY" amount_probe.py amProbe27 amLive27/carry --split test --locked \
    --start "$start" --count 16 --budget 240 --limit 768
"$LP" reveal_fork.py amLive27/carry amProbe27 amFork27 --amount --at 80 --start 0 --count 32
~~~

每一条完成的实时和重放轨迹都用 [pulse_audit.py](pulse_audit.py) 在重新初始化的环境中逐步核对状态、指令作用后的判分与额外静置 50 步的结果。先核对原始轨迹，再由 [permit_records.py](permit_records.py)、[reveal_records.py](reveal_records.py)、[permit_effect.py](permit_effect.py) 和 [amount_stats.py](amount_stats.py) 导出统计所用的压缩记录。改动作后的手臂继续看新画面，已有请求沿用记录中的等待步数，没有实测值的请求按一拍送达。完整分支没有把新画面重新送回语言模型。

金额测试的原始文件有一题不满足“相同指令下所有动作逐值一致”，详见[差异和复跑](finish_amount.md)。旧版程序在导出物理记录后、打印汇总前触发断言。下面把同一套导出和计分分开写。先在私有实验目录核对并导出，使用的 `am27-live.gz` 和 `am27-words.gz` 与公开数据一致。再按第一节的命令核对原始和复用两套结果。若要重跑该例的对比，使用最后一条命令，输出不要覆盖原始记录。

~~~bash
"$LP" - <<'PY'
from pathlib import Path as P
from amount_tasks import TREATMENTS
from reveal_effect import collect
from extract import save
rows = collect(P("amFork27"), P("amLive27/carry"), P("am27-live.gz"), P("am27-words.gz"), 80, TREATMENTS)
save(P("am27-phys-raw.gz"), rows)
PY
"$LP" finish_repeat.py repeat-check.json
~~~

## 四、核对画面和制作回放

下面的命令需要原始存档，按从头复核的顺序写。已有输出会跳过。对先前只检查过物理状态的试次，另用 `rgbAudit27` 保存图像核对。每个 Qwen4 试次在第 0 步和第 40 步各保存一组双相机图，独立重放时逐像素对比。这个检查针对保存下来的观测。给语言端换回旧图的条件仍然只把第一张图送两遍。

~~~bash
"$LP" pulse_audit.py audit permitPi forkLocked27 forkContact27 forkStrict27 amdFork27 amFork27 --two-views
"$LP" pulse_audit.py audit permitMain/locked pmAdded27 amDev/carry amLive27 rvExtra27 rvFast27 --two-views --rgb
python finish_audit.py >finish-audit.json
~~~

[复核脚本](finish_audit.py)统计完整记录的数量、判分和相机一致性。[汇总](finish-audit.json)中 `new_timed` 只数本轮新增的实时试次，`fixed_language` 包括复现原动作的分支。同一观测在不同分支中被还原时，按动作请求分别计数。仿真器独立渲染与实测图像有差异时，只在原轨迹共享的状态上允许恢复动作相机的存档图。相关处理见 [pulse_swap.py](pulse_swap.py)。

以下路径按 Bash 的花括号展开。录像用重新执行存档动作得到的逐帧画面，按每秒 20 帧拼接。片头和片尾的文字说明会停留几秒。需要仿真环境、NumPy、FFmpeg 和中文字体。若原始目录与公开统计分开放置，给合成脚本加 `--records` 指向压缩数据所在目录。

~~~bash
"$LP" pulse_audit.py cinema --movie --two-views --overview --size 736 \
    {permitMain/locked,permitPi/raw,permitPi/direct}/inventory/{007/6,007/7,021/7} \
    forkContact27/{firm,identical,free}/{013/7,013/6,022/5} \
    amdFork27/discount/003/{1,5}/{same,placebo,flip} \
    amFork27/fee/002/{2,6,3,7}/{same,placebo,flip}
python finish_film.py . cinLive.mp4
python finish_grip.py . cinGrip.mp4
python amount_film.py . cinDev.mp4 --dev --case 3 --pair 1
python amount_film.py . cinTest.mp4 --case 2 --pair 2 --both-colors
~~~
