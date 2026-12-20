# 复算手指接触、任务结果和单拍干预

[实验结论](touch.md) · [第一轮约定](touch_plan.md) · [斜向扰动约定](touch_branch_plan.md) · [低层响应约定](touch_servo_plan.md) · [第一次触碰时的强度对照](touch_first_plan.md)

## 公开结果

在当前目录用 Python 与 NumPy 运行以下命令，保留断言。四份脚本都可以离线读取脱敏数据。

~~~bash
python touch_report.py
python touch_branch_report.py
python touch_servo_report.py
python touch_first_report.py
~~~

- [第一轮](touch_scores.json.gz)按 13 个原场景各保留一条未移动和八条移动记录。source 是匿名序号，trial 从 0 开始。mm 为偏移距离。first_out 和 second_in 为第一件落在篮外地面、第二件稳定进篮。any、rare 分别为任意持续接触和少见开关状态的最早确认时刻。present 和 absent 在少见状态中分别要求有接触、无接触，paired 使用各自未移动的接触记录，后缀 100 表示只在每次发令的边界取一次样。单位为毫秒，零是第二件物品的闭爪命令。负值表示提前。没有触发记为 null。
- [斜向移动与单拍干预](touch_branch_scores.json.gz)共有 104 行，每个起点 8 条。alarm 是从闭爪前 500 毫秒到闭爪后 500 毫秒的持续接触首次确认时间。连续 10 个 2 毫秒物理步均有接触，在第十个物理步结束时记为确认。可在观察窗开启前就已发生接触。keep、drop、normal 分别为不改、下一条平移置零和仅去掉朝接触面内的正分量。delta 记录这一条平移命令改变了多少，单位为归一化命令向量的欧氏长度。integral 是该条命令生效的 100 毫秒内手指对外接触的法向冲量标量和，单位 N·s。未触发时只存一份结果。
- [等待期间的响应](touch_servo_scores.json.gz)保留 58 次早接触。wait 和 now 两路在下一拍都使用 normal。wait 字段内的同名数值是确认到下一控制边界还要等的毫秒数。offset_mm 是可从旧位置目标中削去的正分量长度。i20、i100、i500 以确认后为起点，分别累计 20、100、500 毫秒的法向冲量。until 只累计到下一条命令生效为止。该组 i100 与前一组 integral 的起点通常不同。

- [初次接触的干预](touch_first_scores.json.gz)保留 104 次结果。first 是在观察窗内首次记录到接触的时刻，相对闭爪命令以毫秒计，只统计不晚于该命令的接触。single 在接触一步后触发，sustained 在连续十步后触发。half 和 full 表示削去当前目标向内分量的 50% 或 100%。i100 从第一次读到接触以后起算，排除该步。peak 和 peak_at 是从该步起算的 50 步内，总法向力的最高值（牛顿）及首次达到该值的时刻（相对首次接触步的毫秒数）。未触发的分支沿用原成绩。

## 重新跑仿真

沿用[原环境与数据制备](coverage_reproduce.md)，C 需包含 input/pairs.json、input/pairs/*.npz 和 demos 下按原命令重放的 demogo/sim.npz。仿真使用 Python 3.11.16、[LIBERO 指定提交](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)、robosuite 1.4.1、MuJoCo 3.8.1、NumPy 1.26.4。单个仿真进程的数学库使用一个线程。无需加载语言模型。另用工作目录保存原始记录。全程未把仿真耗时当任务墙钟。

~~~bash
mkdir -p "$WORK"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$LP" touch_replay.py "$C/input" "$WORK/all"
"$LP" touch_branch.py "$C/input" "$WORK/diag"
"$LP" touch_servo.py "$C/input" "$WORK/diag" "$WORK/servo"
"$LP" touch_first.py "$C/input" "$WORK/diag" "$WORK/one"
python touch_report.py --raw "$WORK/all" --coverage "$C" --export "$WORK/first.json.gz"
python touch_branch_report.py --raw "$WORK/diag" --export "$WORK/second.json.gz"
python touch_servo_report.py --raw "$WORK/servo" --export "$WORK/third.json.gz"
python touch_first_report.py --raw "$WORK/one" --export "$WORK/fourth.json.gz"
~~~

前四个仿真命令都支持用 --workers 6 和 --rank 0 至 5 分摊场景。这次分别用了六个进程。每轮等待所有进程结束后再进行下一轮。各轮内部输出按起点分开，每个起点完整后原子写入，重新做试验要用空目录。第三、第四个报告会核对本次重放结果与已发布的第二轮记录。物理版本差异会影响重放，第一轮要求重放状态与输入目录对应的旧重放逐值一致。

[接触提取](touch_replay.py)只保留两根手指碰到任意外物的开关，排除机器人自身的几何体，只计入求解器已分配约束的接触。每个 100 毫秒控制间隔包含 50 个 2 毫秒物理步。接触出现在当前物理步的动力学计算中，确认时间戳为本步末。原始目标的身份、移动方向、未来接触与任务结果没有提供给检测规则。

[单拍干预](touch_branch.py)读取 MuJoCo 中从第一几何体指向第二几何体的接触法线，统一为从手指指向外界。每步对接触点等权平均，再对十个子步的结果等权平均。多方向相消时效果有限。平移在世界坐标系三轴同倍率缩放。冲量为各物理步内所有手指对外接触的法向力分别取非负部分，相加后乘 0.002 秒再求和。双侧挤压不会互相抵消。参照 [mjContact 的定义](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjcontact)及[接触力接口](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#contacts)。没有用碰撞物的身份决定方向。

[低层响应](touch_servo.py)只在仿真中把控制器的当前目标改一次。[首次接触响应](touch_first.py)使用同一处修改，允许只削去一半。其余控制器增益、轨迹长度、选择任务和夹爪策略均不变。控制器、物体接触几何、仿真步长和动作尺度都会影响测量。四组实验都没有真机测试。

## 录像

[下载两部录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/action-contact-2026-12-20)。画面均为同一套仿真的重渲染。动作重放全程没有调用语言模型。两部都先做慢放特写，再回到第二次闭爪命令前一秒按仿真原速回放，最后定格。

- contact-directions.mp4 展示第二轮。包括两种改法相对原命令改变成败的全部案例。另一段在原方案与去掉顶压分量都未完成的 37 次早接触中，选两者冲量之差居中的一次。三个起点都移动 30 毫米，特写四分之一速。
- contact-immediate.mp4 展示第三轮。选择两种响应时机改变奶油奶酪成败的全部两次。起点不同，偏移方向不同，距离均为 30 毫米。特写每帧对应 2 毫秒仿真时间，以 25 帧每秒播放。画面中的冲量从确认后开始累计 100 毫秒，到期保持总数。第二个场景从 13.88 秒开始。

在同一仿真环境用 EGL 重新渲染。拼接使用带 libass、libx264 的 FFmpeg 及 Noto Sans CJK SC。输出文件要用新名字。

~~~bash
"$LP" touch_render.py "$C/input" "$WORK/diag" "$WORK/images"
python touch_movie.py "$WORK/images" "$WORK/contact-directions.mp4"
"$LP" touch_immediate_render.py "$C/input" "$WORK/diag" "$WORK/servo" "$WORK/instant"
python touch_immediate_movie.py "$WORK/instant" "$WORK/contact-immediate.mp4"
~~~

重渲染脚本核对动作变更前的状态、首个接触信号、单拍命令差、冲量、最终结果，并核对渲染用状态每 100 毫秒与同一遍仿真评分用状态一致。渲染只显示外观网格，不叠加碰撞计算网格。
