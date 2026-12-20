# 复核接触后的动作重算

[结果和录像](revision.md) · [设计与追加项](revision_plan.md) · [逐次结果](revision_scores.json.gz) · [第一秒计时](revision_clock_scores.json.gz)

## 只重算统计

在本目录使用 Python 3.11 以上和 NumPy。两条命令默认读取相邻压缩文件，无需模型或仿真器。不要使用禁用断言的优化模式。

~~~bash
python revision_report.py > summary.json
python revision_clock_report.py > clock.json
~~~

[主报告程序](revision_report.py)中，shift 是 104 次扰动，nominal 是单列的 13 次原位测试。n 为有效次数。all 统计所有有效尝试，on_trigger 和 no_trigger 以本起点的原计划是否触发区分。paired_choices 在触发组直接列出两路的成败组合。paired 中 saved 是原来未完成、现在完成的次数，lost 反之。delta 和 ci 按比例表示。用种子 121911，按 13 个起点有放回地抽取 10,000 组，每次保留该起点的全部有效分支。分位数组依次为最小值、中位数、95 分位和最大值。分类和两路择优是描述性统计。

- source 从 0 开始，按留出数据顺序匿名编号。trial 的 0 至 3 对应移动 15 毫米，4 至 7 对应 30 毫米。四个方向的横纵符号按「负负、负正、正负、正正」排列。8 为原位。blocked 保留了排除记录。trigger 是从交接开始到连续接触满 20 毫秒的仿真毫秒数。两指中有任一手指接触即算，不要求始终是同一根手指、同一个物体。close 是原块首个合爪下标，10 表示这一块都没合爪。
- keep 为不干预，fresh 为当场重看，state 为仅更新手部信息和图像年龄，yoked 借用其他起点的时间，late2 先执行两条旧命令再替换。未触发沿用 keep。借用时刻与本次恰好一致时复用 fresh。时间置换在同一种扰动的有效起点之间循环移一位。扰动组有 10 次非空时刻恰好相同。late2 不足三步时沿用 keep。
- t 为发起重算的动作下标，lag 为先执行几条旧命令，changed 是首块实际改掉的命令数，grip 数夹爪开合方向改变的命令。mm 为第一秒末手部参考点距离，xyz 是被替换时段内两路平移命令差的平均范数，按模型控制量计。tail 是第 11 至 60 条中发生变化的命令数。new_picture 表示现场相机图相对首帧有变化，即使 state 分支没有把它送给模型也会记录。new_features 表示喂给动作头的图文向量变了。
- first、second 表示两件物品各自达到末段要求，二者同时为真才算完成。lift 为曾抓起第二件，seen 为每 100 毫秒检查时曾与第二件发生手指接触。target_count、drift、finger 分别记录第二件最后五点中满足位置和支撑要求的次数、到末位置的最大距离（毫米）和末帧是否还碰着手指。last_three 和 snapshot 同时要求两件放对，分别只看最后三点、最后一点。独立计分见[末段判据](grip_grid.py)和[补充检查](revision_end.py)。
- [计时程序](revision_clock_report.py)中的 submit、first 是提交和首次使用新命令的下标，first 为 10 表示本块没有用上。时间均相对首条命令的计划发送时刻。请求、推理开始、读完图文、预测就绪、发令前、仿真返回后全用单调墙钟。event 是仿真物理时刻，所以 sim_event_to_issued_ms 只表示发令相对计划时间轴上接触事件的差，不能当作传感器中断到真机动作的实测延迟。

压缩包只有逐次派生数据。用它可以重算表格、配对差和时钟统计。完整的动作向量、隐状态、相机输入、权重和仿真状态没有上传。要核验原始控制顺序，需按下面步骤重跑。

## 从模型和仿真重跑

使用[既有数据、权重和环境](coverage_reproduce.md)及[图文采集配置](grip_reproduce.md)。C 指向前一轮目录，包含 input/pairs.json、input/pairs 下的 32 组数组、demos 下的示范重放和 fit 里的权重。如未生成示范重放，运行下方的第一条命令。LP 指向带 LIBERO、MuJoCo、Pillow 的仿真用 Python。模型端需要 PyTorch、Transformers、SGLang。Q4 是本地可信模型目录，WORK 使用一个新的私有绝对路径。

~~~bash
"$LP" coverage_score.py --inp "$C/input" --runs "$C/demos" --out "$C/ref" --demo
~~~

本次使用一张系统报告 49,140 MiB 的 RTX 4090 同时运行一个 TP=1 Qwen4 服务与一个动作头。标准 24 GiB 卡的显存条件不同。SGLang 1.0.0，PyTorch 2.14.1+cu130，仿真端 Python 3.11.16、robosuite 1.4.1、MuJoCo 3.8.1。沿用[原纹理设置](coverage_colors.py)。服务只在本机用一个串行客户端，关闭前缀和多模态缓存。端口、模型、采集目录和随机密钥在两端相同。按本机分配配置 CUDA_VISIBLE_DEVICES 和 EGL 设备。

~~~bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export Q4 LP GRIP_PORT=19385 Q4_JOINT_CAPTURE="$WORK/capture"
mkdir -p "$Q4_JOINT_CAPTURE"
export SGLANG_API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
# 在继承上述环境的服务进程中运行 bash grip_serve.sh，等服务就绪。
python revision_run.py dev "$C" "$WORK/dev"
~~~

用已有 453 对训练的两个检查点，宽度 160 和 512，种子 20261219，均为 8,000 步。仅在 19 个训练来源上选一次。小头抓起 13 次、稳定放好 2 次，宽头抓起 11 次、稳定放好 5 次。按事先的完成数优先规则固定宽头 w8。后续未训练。图文部分取[对话末位和八个图像区域](headless.py)，每行 2048 维。[动作头](policy.py)同时使用手部状态 9 维、上次命令 7 维、位置差 3 维及图像年龄。一次从噪声出发进行十次流匹配积分，同时预测未来十条七维命令。积分次数与执行步数是两个独立的量。

~~~bash
for phase in base extra late; do
  python revision_run.py "$phase" "$C" "$WORK/check" --tag w8
done
python revision_clock.py "$C" "$WORK/check" "$WORK/wall" --tag w8
python revision_continuation.py "$C" "$WORK/check" "$WORK/wall" "$WORK/continuation" --tag w8
~~~

[控制循环](revision_run.py)和[仿真进程](revision_world.py)分开。交接时读取示范起点、上一拍手部状态和最近十条已发命令以恢复控制器。实际给策略的历史仅有上一拍命令和位移差。重算用现场相机、同一对文本、当前手部反馈和按绝对时刻对齐的噪声。替换从 t + lag 开始，直接取新预测下标 lag 起的动作，用到原块末尾。两路整秒时各自重新预测。

[第一秒墙钟复跑](revision_clock.py)在完成首块预计算后开始。每次仿真调用推进 100 毫秒物理时间，可能提前返回。输入要等到下个发令边界才供模型使用。52 次均核对重算图像摘要、图文向量和预测。7 次与 keep、44 次与 late2 的首秒控制、物理状态、手部反馈、图像摘要和触碰记录完全相同。剩下的 03 / 2 直到第三拍才赶上，用[实际延迟单独续跑](revision_continuation.py)，核对新预测和旧命令前缀，未抓起。with_simulated_followup 按这些对应关系计算，后五秒的常规推理允许仿真等待。

~~~bash
"$LP" revision_audit.py "$C" "$WORK/check" "$WORK/check-audit"
"$LP" revision_audit.py "$C" "$WORK/continuation" "$WORK/cont-audit"
"$LP" revision_end.py "$C" "$WORK/check" "$WORK/endpoints"
python revision_report.py --raw "$WORK" --export "$WORK/rows.json.gz" \
  --examples "$WORK/picked.json" > "$WORK/summary.json"
python revision_clock_report.py --raw "$WORK/wall" --study "$WORK/rows.json.gz" \
  --export "$WORK/timing.json.gz" > "$WORK/clock.json"
~~~

[独立物理重放](revision_audit.py)无需图像。主比较有 322 条不同分支，包括原位检查。核对每条命令后的仿真和手部状态、每 2 毫秒接触信号和终态分数。接触对象仅事后读取。两个开发模型共 38 条也分别重放核对。物理版本、推理实现、硬件或精度改变可能影响逐值一致性，墙钟延迟也会波动。测试时要用空工作目录，避免续跑逻辑读取旧结果。

## 重做录像

运行[渲染](revision_render.py)时要用同一份仿真环境。先按每种成败翻转选一条第一秒末手部位移差居中的分支，偶数取靠前项。选出 00 / 4 和 06 / 2。计时视频用前一条，脚本要求实测时刻与 late2 一致。[合成](revision_movie.py)需要 FFmpeg、libass、libx264 和 Noto Sans CJK SC。左右两边是按模型命令重放、逐状态核对的相机画面。小窗来自触发重算时真正送入图文处理的腕部图。

~~~bash
python - "$WORK" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
picked = json.loads((root / "picked.json").read_text())
assert [(r["source"], r["trial"]) for r in picked] == [(0, 4), (6, 2)]
(root / "one.json").write_text(json.dumps(picked[:1]))
PY
"$LP" revision_render.py "$C" "$WORK" "$WORK/picked.json" "$WORK/frames"
"$LP" revision_render.py "$C" "$WORK" "$WORK/one.json" "$WORK/timed-frames" --timed
python revision_movie.py "$WORK/frames" "$WORK/replan-matched.mp4"
python revision_movie.py "$WORK/timed-frames" "$WORK/replan-clock.mp4"
~~~
