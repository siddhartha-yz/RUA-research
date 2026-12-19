# 如何复查同一份图文计算的两路输出

[结果和判读](same_h.md) · [检查的先后顺序](same_h_plan.md) · [公开的逐项数值](same_h_rows.json) · [统计结果](same_h_results.json)

## 只复算数字

在本目录用 Python 3.12 和 NumPy 运行下列命令。两份 JSON 和一个脚本就够。脚本按原始示范来源成组重采样 5,000 次。遇到同一场景两种词序时一同抽取。种子为 4049，逐项给出百分位区间，没有做多重校正。探索性小组可能包含重复的文字和视角。

```bash
OPENBLAS_NUM_THREADS=1 python same_h_verify.py
```

- `episodes` 收录有明确不同名词的七个起点。`answer` 的两个位置依次是沿用原令和起点就给改令。值 0、1、−1 分别表示答原物体、新物体、开头没有明确答这两件中的一个。`old`、`new` 表示改令那一路是否完成相应任务。`touch` 是夹爪首次接触新物体的毫秒数，空值表示全程未碰。
- `pairs` 是同一张图配上两条不同改令，共 106 对。`answer` 仍用两列，改为要求甲和要求乙。0 和 1 也相应改指甲物体和乙物体。`exact_word` 更严格，要求输出开头直接出现规范名字。`return_then_move` 单独标记明确点名放回某物、再拿另一物的句子。0 表示回答了要放回的物体，1 表示回答了要拿的新物体，−1 表示都未命中，空值为不在这一类。
- `top` 是给回答加任何字之前，原生词表最高分的 token 编号。198 和 271 是换行。248044、248045、248046 是文本结束、消息开始和消息结束。248068 是思考开始标记。它们均不指向具体物体。
- `space` 存两条请求各自的「乙物体首个 token 分数减甲物体首个 token 分数」。名称以空格开头。`bare` 不加空格。`fp` 对相同的 BF16 参数与输入用 FP32 乘加并保留输出。`intact` 表示两个名字的首个英文单词在有前导空格时都没有再被切开。`motion` 依次对应[同一条动作在发出前用新要求计算 1、10、19 次](switch_goals.md)。+1 表示原配对误差更低，−1 表示交换后更低。`verbs` 存另造的动词互换句，两种名词顺序各一对。
- `milk` 记录第 16 号的 130 个时刻，每一行间隔 0.1 秒仿真时间。`rank` 和 `p` 对应带空格的 milk 和 cream 两个 token 的词表排名与概率。排名等于严格高于该词的词数加一。`answer` 是事后抽查。`live_answer` 是重新在仿真中运行时的回答。0 指牛奶，1 指奶油奶酪，−1 指其他。汇总中的 `milk_cream_tie_outranks` 依次是 milk 排得更高、cream 排得更高、两词同分的步数。`command_ms`、`response_ms` 从客户端取得当前图像起，分别到发出机械臂命令和收到整段监测回复。二者有时间重叠，不能相加。
- 统计结果中长为 6 的区间记录依次是对数、来源数、得分和、比例、95% 下界与上界，最后三项单位为百分数或百分点。首词分差改变方向的统计按同分各半计，严格两次命中则不计同分。每条请求的平均首词命中率先在每对内平均，所以该项的得分和按对计。

公开数值能核对计数、交叉统计及重采样。检查张量、生成文字与物理轨迹需另行运行模型。未发布原始截图、指令全集、语言输出、动作向量、模型权重或运行环境文件。

## 重新采集

使用[已记录的模型、模拟器与数据准备](REPRODUCE.md)和[串行重编码](switch_reproduction.md)。需先有原来的 `prepared`、`changed`、`train_tail`、`plan.json`、`reaction`、`observe_frames` 及 `switch-run/clean`。以下假定这些目录在当前脚本目录旁。使用独立、无其他客户端的本机工作进程。所有 Python 断言均需启用。模型推理使用一张驱动报告 49,140 MiB 的 RTX 4090，SGLang 1.0.0，PyTorch 2.14.1+cu130，FP8 主干和原生 BF16 词表矩阵。复核 106 对时，已有的六个动作头在另一台 RTX 5070 Ti Laptop GPU 上重放，PyTorch 2.14.0+cu132。没有更新参数。

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1
export W="$PWD/readout"
mkdir "$W" "$W/capture"
export Q4_JOINT_CAPTURE="$W/capture"
export C="$PWD/switch-run/clean"
export A="$PWD/train_tail/full/repair-20261219/last.pt"
python same_h_inputs.py --session . --clean "$C" --reaction . --dest "$W/batch"
python same_h_pair_action.py --session . --clean "$C" --train train_tail \
  --batch "$W/batch" --out "$W/signs.json"
python same_h_lm.py --model "$Q4" --batch "$W/batch" --out "$W/direct.json"
"$LP" same_h_milk.py --data prepared --plan plan.json --folder reaction --out "$W/pictures"
```

`LP` 指向独立的 LIBERO 环境，需设置与上一轮相同的 EGL、渲染设备和资源目录。`Q4` 指向受信任的本地 Qwen4-35B-A3B-FP8 模型目录。`SGLANG_API_KEY` 为本次使用的随机本机凭据。按原复算说明分配 GPU 并设置环境变量。在另一个同环境终端运行 `bash same_h_serve.sh`。只监听本机 19385 端口。不要同时启动原来的观察服务。服务和客户端需共享同一私有采集目录。服务就绪后依次运行以下命令。

```bash
python same_h_client.py --model "$Q4" --capture "$W/capture" --batch "$W/batch" --out "$W/runs.jsonl"
python same_h_check_actions.py --model "$Q4" --plan plan.json --folder reaction --data prepared \
  --capture "$W/capture" --checkpoint "$A" --out "$W/action_check.json" --monitor "$W/raw.jsonl"
python same_h_extra.py --model "$Q4" --capture "$W/capture" --batch "$W/batch" \
  --images "$W/pictures" --out "$W/tests.jsonl"
python same_h_control.py --model "$Q4" --capture "$W/capture" --batch "$W/batch" \
  --simulator "$LP" --data prepared --physics prepared --plan plan.json --checkpoint "$A" \
  --past reaction/016_past.npz --out "$W/live"
# 停止独立的语言服务后，也可以只用词表矩阵做下一步。
python same_h_extra.py --project --model "$Q4" --capture "$W/capture" \
  --batch "$W/batch" --out "$W/verbs.json"
python same_h_report.py "$W" "$W/observations.json"
python same_h_control_check.py --out "$W/live" --capture "$W/capture" \
  --baseline reaction --tables "$W/observations.json" --save "$W/rows.json"
python same_h_verify.py "$W/rows.json" --save "$W/results.json"
```

[服务中的观测代码](same_h_joint.py)只适配当前单请求、无分块、无跨请求缓存、TP=1 的设置。在原生词表分数已经算好后，先从同一批向量中调用[原动作特征提取器](headless.py)，再独立复乘原生矩阵核对 248,320 项分数，写出向量后才干预语言端下一个 token。固定助手开头与 tokenizer 的关闭显式思考模板核对。用户指令不变。输入末尾扩展为 72 个视觉位置，逐次核对图像前后的实际 token。首段影像取自两台相机左右拼接的 400 × 200 像素，传入主干前缩至 384 × 192。

[控制线程](same_h_control.py)向仿真器发出当前命令后才取回复。一个请求完成后才会提交下一步图像。整个运行保留了检查全词表、写小文件、每次都解码等开销。不同设备与载荷下计时会变化，请勿把本次计时和原来移除词表投影时的[实时计时](refresh.md)混用。[核对程序](same_h_control_check.py)在仿真结束后才读取以前的动作序列、物体运动和输入记录，对比两次轨迹。

本地对照影片按相同物理状态重放。使用先前 [object_film.py](object_film.py) 的相机帧和每 40 毫秒的接触表。输入小图来自上面逐像素核对的两台相机。安装 Node、`@napi-rs/canvas`、Noto Sans CJK SC 与 FFmpeg 后，可以在本地生成。设 `FRAMES` 指向含 now、replay 两个子目录的相机帧目录。

```bash
node same_h_film.cjs "$FRAMES" "$W/pictures" "$W/rows.json" object_events.json "$W/control.mp4" "$W/control.jpg"
```

用 `--sampled` 作为末尾附加参数可以只呈现事后抽样。片中的语言结果按对应输入图像时刻对齐，没有假设答案在那一刻已经返回。该脚本只适用于文中指定的轨迹，在终态、触碰时刻或回答记录与标注不符时会退出。

用 `python same_h_view.py "$W/rows.json" "$W/pictures" "$W/readout.html"` 生成单文件本地交互版。它内嵌原始相机输入，和视频一样保留在本地。
