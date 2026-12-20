# 复算重复读图、主动打断与订单分叉

[回到结果](stream.md) · [原有换单题](orders.py) · [按进度插入的安排](stream_plan.md) · [按墙钟通知的安排](event_plan.md) · [追加的配对检查](prefix_plan.md)

## 只核对公开分数

在本目录用 Python 3.12 和 NumPy，保留断言。原始输出只保留了匿名编号、标量时间、词元计数、缓存计数、是否有合规单字母答案以及对错。没有推理文字、输出 ID、服务器路径、凭据或图片。以下命令不需要网络和 Qwen 权重。

~~~bash
python stream_report.py stream
python stream_report.py event
python prefix_report.py
~~~

[第一轮逐条记录](results/stream.jsonl.gz) · [第二轮逐条记录](results/event.jsonl.gz) · [分叉记录](results/prefix.jsonl.gz)

第一轮的 continue 是不停，empty 是中途按相同节奏切开但不补内容，image 是切开后追加同一张图。第二轮中 poll16、poll48 以生成的 token 个数分段，notify 根据有无实际通知结束这一段。change 为真表示收到反转要求。correct 是符合格式且答对当下要求，old 是最终答出原来物品。没有两条请求同时供模型比较。首个新 token 的时间不能用于推断其语义正确性。

第一、二轮各按旧要求分块，块内顺序随机。核对每个会话从零开始且续算复用了此前所有已写入位置。检查客户端实际收到的回报在各段首尾单调递增。第一轮把第 n 个到第 n+48 个词元之间的 400 ms 计数保存在 after_400 中。第二轮 prior 是通知抵达之前客户端已收到的生成 token 数。release_ms 是通知到上一段 HTTP 返回完毕，submit_ms 是通知到开始提交新输入，next_ms 是通知到新输入后第一枚 token，answer_ms 是通知到读完模型返回。三段累计时长共用同一起点，不能相加。total_ms 从首次图文请求前到读完最终结果。时间为单调墙钟，包含请求和本机传输，首轮会话创建和最后关闭、准备好文本 token 的成本不在内。

配对差的统计先在每个旧要求内平均重申和反转，再做两种方式的差，时间报中位数，正确率报平均差。区间是在 23 个成对的订单上用完全相同的抽样索引成组重采样 10,000 次，取 2.5%、97.5% 分位数。三张现场图、相同的文字生成方式和系统负载都限制外推范围。时间分布汇总中的 median 和 p95 为原始记录的样本分位数。单列中位数的差不一定等于配对差的中位数。

## 重新运行时的环境

两轮各使用单张 NVIDIA GeForce RTX 4090，驱动报告每张 49,140 MiB，TP=1。两轮在同一台机器的不同卡上有时间重叠，单服务内请求按顺序完成。SGLang 1.0.0，PyTorch 2.14.1+cu130，Transformers 5.26.0，NumPy 2.3.5，Python 3.12。原生 Qwen4-35B-A3B-FP8，未加 LoRA 或控制头。预填充 CUDA 图关闭，生成 CUDA 图开启。图片缓存和多模态预处理缓存关闭，启用统一的前缀缓存并对每个会话单独随机隔离。本次服务的稀疏注意力后端沿用实验室已安装版本，在可变长度 FlashAttention 导入失败时使用已有的通用索引路径。没有替换全局安装。主干和后端版本会影响计时和生成结果。

本机安装的 Python 源码 SHA256 前 16 位可供比对。相同的软件版本号未必代表同一份源码。

| SGLang 的 srt 子路径 | SHA256 前缀 |
|---|---|
| managers/schedule_batch.py | 4890b15b44b23eb1 |
| managers/scheduler.py | 2f925c4e8785a316 |
| layers/attention/qwen_sparse_attn_backend.py | 67cbaf475946ccbe |
| session/streaming_session.py | fde8a6234dd61474 |
| session/session_controller.py | 5828ffc8086539b9 |
| models/qwen4_exp.py | 0095eb95813ec907 |

### 为什么要对齐到四个位置

[权重配置](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/main/config.json#L233)的稀疏索引压缩比为 4。本版[稀疏注意力后端](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py)续算时要求已缓存长度为 4 的倍数。调试时第二段追加 74 个图像相关位置后，下一次续算从 542 个已缓存位置开始，发生设备断言，服务退出。前后各加入一个换行，使同一处变成 544。保留完整历史并调整下一次停下的位置，避免手工截短缓存。[社区报告 #56049](https://github.com/sgl-project/sglang/issues/56049)复现了同类问题，[修复提案 #56050](https://github.com/sgl-project/sglang/pull/56050)讨论了横跨两次请求的压缩组。这里没应用那个补丁，也不假定所有版本都需要同样处理。

一个单独的图像占位符展开为 72 个位置。一般首段实际输入为 L 个位置、生成 g 个 token，最后一个 token 尚未写入缓存，下一次追加应复用 L+g−1。客户端逐次验证服务报告符合这个数，且扩展后的所有非图像位置保持原样。缓存计数验证不能担保所有层的浮点状态和不分段执行完全相同，也不能证明模型分析了第二张图的内容。

### 启动和运行

按[原有流程](reproduce.md)准备订单案例、起始图片、模型和本机推理环境。将本目录的上一级加入 PYTHONPATH，以使用原有 encode.py。每张卡使用单独的新私有目录和未占用本机端口。在专用的单请求实验服务运行，不要在共享流量服务上加载这个实验钩子。服务脚本会在私有目录中生成仅供本机使用的认证配置。不同终端使用同一组对应环境变量。

~~~bash
export PYTHONPATH="$PWD/..:${PYTHONPATH:-}"
export Q4_DECISION_WORK="$(mktemp -d)"
export Q4_DECISION_PORT=29231
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# 事先设置 Q4 为权重目录，CUDA_VISIBLE_DEVICES 为一张可用卡
Q4_EVENT=0 bash serve_stream.sh
~~~

第一轮在服务就绪后运行。BASE 指向含 input/pairs.json 的上次实验目录，IMAGES 内有三张起始图。分叉实验是一项追加验证，使用非流式的父会话与指定的分支位置，不和主试验交错。

~~~bash
python stream_run.py "$BASE" "$IMAGES" stream.jsonl
python prefix_run.py "$BASE" "$IMAGES" prefix0.jsonl --worker 0
~~~

第二轮开另一实例，使用新目录、独立端口，将服务启动命令换成下面第一行。另一个终端依次运行余下两行。

~~~bash
Q4_EVENT=1 bash serve_stream.sh
python event_run.py "$BASE" "$IMAGES" event.jsonl
python prefix_run.py "$BASE" "$IMAGES" prefix1.jsonl --worker 1
~~~

[本地插件](stream_event.py)通过 SGLang 插件接口，在常规重叠调度器决定是否还要再发一个解码步骤时，检查只属于当前会话的共享内存通知。收到信号后，只在下一次提交满足压缩组边界时缩短本轮最大长度。没有中止或重排算子，没有改模型激活，没有向服务透露未来指令。客户端等旧段正常返回，才追加新令。已在设备上工作的计算和传输仍有剩余开销。共享内存约定面向本地 Linux、同一用户、TP=1、一个串行客户端、非投机推理，不是通用多租户实现。普通会话和流式会话由服务独立管理。

~~~bash
python stream_report.py stream --raw stream.jsonl
python stream_report.py event --raw event.jsonl
python prefix_report.py --raw prefix0.jsonl prefix1.jsonl
~~~

[三个客户端](stream_run.py)沿用同一份订单生成与评分逻辑。第二轮的[通知客户端](event_run.py)只在首个输出到达后启动墙钟。第三轮的[分叉客户端](prefix_run.py)保证四个分支引用同一份父序列，按照生成进度选择截断点。关闭自己启动的服务后清理私有凭据及实验用通知文件。
