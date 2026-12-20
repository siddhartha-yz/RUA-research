# 复核纠偏示范和动作头微调

[结果与两段视频](recover.md) · [事先约定和后续追加](recover_plan.md) · [匿名压缩记录](recover_scores.json.gz)

## 只需要 Python 和 NumPy

在本目录运行以下命令，可复算每项汇总。需要 Python 3.11 或以上，保留断言。

~~~bash
python recover_report.py > summary.json
~~~

- generation 记录三批各 171 次造数据尝试。i 是训练起点编号，k 的 0 到 3 为 15 毫米，4 到 7 为 30 毫米，8 为不动。pilot 和 midway 方向顺序沿用[上一次](revision_reproduce.md)，axes 依次为负 x、正 x、负 y、正 y。attempts 按实际试过的顺序列成功与否，第一个成功就停。unchanged 是照发原示范的结果。used 标出通过物理复核且去重后用于训练的记录。nominal 另列普通训练轨迹。
- fit 列训练参数和最后结果。before 和 after 各自按普通、重对准顺序列出训练数据首观察的动作均方误差，仅用于排查实现。动作头在实际现场的表现见 primary 和 paired。
- primary 中 i 为留出起点编号，与训练的编号独立。keep 代表保持首块，before 代表原动作头看新图再算。clean 和 mixed 分别为两种训练方法，各有三个随机种子。每次四个布尔值从左至右为第一件稳定放对、第二件稳定放对、碰到目标、夹持离地抬高至少 20 毫米。完成看前两项同时成立。训练材料筛选还要求第四项。ms 为持续接触确认的仿真毫秒数。
- paired 是追加的 26 对相反方向移动。status 两边均可用才测试，axis 为仿真水平坐标轴序号 0 或 1。每个方法先负再正。summed 是第 3 至 9 号平移命令在对应分量上的和，序号从零开始，单位为归一化命令。正向减负向后大于零记为方向对。flip 只交换第 300 毫秒时的图文向量。
- 置信区间采用随机种子 20261220，按参与各比较的留出起点整组有放回抽样 50,000 次，取 2.5% 和 97.5% 分位。每个起点的所有方向和所有种子始终一起抽。mean 和 interval 是比例差。gain 与 loss 是配对的新增完成与新增失败数。

## 从原始文件重做

依赖[前一轮的原始数据和服务](revision_reproduce.md)。公开文件足以复核汇总，不含私有路径、原始相机帧、仿真状态、Qwen4 输出张量或模型权重。完整训练需要自行准备这些输入。沿用上次的 Python 环境，在本目录设 SRC 为此代码目录，LP 为仿真解释器，CHECK 为上次 check，RUN 为本轮空目录。RUN 下 input、demos、fit 和 dev 依次对应原数据、原示范重放、初始动作模型和上轮开发结果。可以使用只读链接。先确认四个目录、原始数据划分和仿真器版本，不能拿同名的不同数据替换。

~~~bash
set -euo pipefail
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
cd "$RUN"
"$LP" "$SRC/recover_teacher.py" . pilot --compare
"$LP" "$SRC/recover_teacher.py" . midway --compare --inject 2
"$LP" "$SRC/recover_teacher.py" . axes --shape axes --when 4 --inject 2
"$LP" "$SRC/recover_samples.py" . . verified --all
"$LP" "$SRC/recover_samples.py" . . packets --render
~~~

[生成器](recover_teacher.py)只允许固定的 19 个训练起点。[重放](recover_samples.py)逐个校验 281 条通过筛选的轨迹，再合并同一起点和同一方向距离、接手时刻相同的重复路线。每条保留轨迹在接手及第 10、20、30、40、50 拍取观察，普通示范最后不足十拍的取最后完整窗口。无需对原示范末尾的填充学习。图像为前视与腕视拼接的 200×400 RGB，手部输入 19 维，动作标签 10×7。

按[服务设置](revision_reproduce.md)启动本机 Qwen4，禁止前缀和图像缓存。共享采集目录的推理调用串行访问。服务与动作训练使用主模型环境，仿真使用 LP。按单进程列出命令，多进程可用支持的 workers 与 rank 参数拆分场景，但不能把场景并行当作单机时延。

~~~bash
python "$SRC/recover_encode.py" . packets coded --count 239
for j in 1 2 3; do
  python "$SRC/recover_train.py" . packets coded verified "update$j" --seed "$((20261219+j))"
  python "$SRC/recover_eval.py" . "$CHECK" "update$j" "test$j"
  for mode in clean mixed; do
    "$LP" "$SRC/revision_audit.py" . "test$j/$mode" "val$j/$mode"
  done
done
"$LP" "$SRC/recover_pair_world.py" scan . "$CHECK" --dest matched.json
python "$SRC/recover_pair_eval.py" . "$CHECK" update1 matched.json pair
"$LP" "$SRC/recover_pair_world.py" audit . "$CHECK" --runs pair --dest pair-audit
python "$SRC/recover_report.py" --extract . "$CHECK" input/pairs.json --data reproduced.json.gz
~~~

[编码](recover_encode.py)对重复输入按图像和所在指令行复用，本次共 1,416 份。[训练](recover_train.py)使用 AdamW，学习率 0.00008，权重衰减 0.03，裁剪梯度范数为 1，观察时刻权重分别为 4、2、1、1、1、1。两组均从 w8 重载，全动作头更新，Qwen4 冻结。[主比较](recover_eval.py)每个种子 116 条轨迹，包含六个原位触发在两组的重放。[追加比较](recover_pair_eval.py)只用第一轮权重，共 190 条。独立仿真进程复算物理状态和评分。[导出](recover_report.py)检查实际命令与模型计划、触发时刻、前缀和新图向量是否逐项一致。追加比较还检查换图后的第一次完整预测和发出的命令与相反方向的原预测一致。

~~~bash
"$LP" "$SRC/recover_render.py" teacher . . teacher-film --source 1 --trial 5
"$LP" "$SRC/recover_render.py" student . . student-film --source 11 --trial 7 --check "$CHECK" --model test1/mixed
python "$SRC/recover_movie.py" teacher-film recovery-data.mp4
python "$SRC/recover_movie.py" student-film recovery-held.mp4
~~~

[录像](recover_render.py)用实际命令重新走仿真，按子步采集物理过程。[排版](recover_movie.py)需要 FFmpeg、libass 和支持中文的字体。画面包含慢放和定格，不能据视频长度估计推理时延。
