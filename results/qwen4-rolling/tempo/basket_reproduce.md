# 装篮训练与逐次复算

只要有 NumPy 就能在代码目录用 [bag_stats.py](bag_stats.py) 复算公开汇总。重采集使用新目录，`src` 指向这套源码。仿真解释器 `LP`、OpenPI 与 RLinf 的不同环境、SGLang 服务和端口设置见[基础配置](main_reproduce.md)、[原版 π0.5](matched.md)、[投机解码](speed.md)。每张卡各自加载一个模型，现场计时逐题串行，语言、动作和仿真同时运行。设置 `PYTHONPATH` 使当前源码、决策实验和 LIBERO 可见。不要公开模型缓存、私有接口凭据、向量和原始推理文本。

## 两件物品的动作是怎么学到的

先用 [RLinf 的 π0.5](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT) 在同一组 144 个初态上单独拿每种商品。每次预测后执行 5 步，再看相机。[第二步](bag_room.py)调整第一次放置，给第二件留空间。从第一件放入之后的真实手位重新接到另一个抓法，完整走过物理仿真，不重置第一件。只保留审核通过的成功示范。[读数据](bag_data.py)时核对同一个起点和第一段、第二段的关系，排除留出的 12 种正确搭配。每段有许多相邻且高度相关的监督帧。

~~~bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# 收集示范时使用 RLinf 的 PI_PY、PI_PATH 与权重
unset OPENPI_LIBERO
"$LP" "$src/bag_collect.py" bag-singles --start 21500 --count 144 --items 012456 --sigma 0.020
"$LP" "$src/bag_audit.py" baudit bag-singles --begin 21500 --end 21644
"$LP" "$src/bag_room.py" bag-singles room-flat --count 144 --render
"$LP" "$src/bag_audit.py" baudit room-flat --begin 21500 --end 21644
"$LP" "$src/bag_fit.py" room-flat bagfit3 --earlier bag-singles --count 144 --max-frames 410000 --steps 18000
~~~

示范采集和物理核验可以按 `--workers`、`--rank` 分开跑。原始可用 3,407 段、429,306 个起始帧。按固定种子打乱，在 410,000 帧显存预算内保留整段，实际 3,254 段、409,979 帧。每批 128 个样本，一半来自第一段，一半来自第二段。训练第一段时，40% 的概率不显示第二件，其他时候从允许的三种后续物品均匀抽一个。测试时模型从图片和手部运动自己判断是否该转向下一件。

这版网络用视觉和手臂特征预测六件商品各自已经装好的分数，训练时才有篮中状态、位置、接触等辅助标签。令两次语言输入分别为六维向量 a 和 b，已装好分数为 s。预测当前该用哪个输入的权重是 α = sigmoid(aᵀs)。动作网络收到 (1−α)a + αb、这个向量乘以 (2α−1) 和 α。这样不必给 30 种搭配各写一种处理方式。每次输出 8 步连续命令，通常发出其中 4 步。[网络](bag_model.py) · [损失](bag_fit.py)

## 两个语言向量

~~~bash
python "$src/bag_tasks.py" train groceries-train.json
python "$src/bag_tasks.py" dev groceries-dev.json
python "$src/bag_tasks.py" test groceries-test.json --count 8
python "$src/bag_prefix.py" groceries-initial.json
"$LP" "$src/bag_images.py" bag-views groceries-train.json groceries-dev.json
# 在普通 Qwen4 服务上执行，随后切换 Amazon Ora 服务复用函数
fit_choices() {
    local data=$1 lead=$2 out=$3
    python "$src/bag_language.py" "$data" groceries-train.json --jobs 3
    python "$src/bag_language.py" "$data" groceries-dev.json --jobs 1
    python "$src/bag_language.py" "$lead" groceries-initial.json --jobs 3 --efforts high --limit 48
    python "$src/bag_signal.py" "$data" "$out" --initial "$lead" --primary m16 --first-reg 1
}
fit_choices qbag leadq qlead16
# 切换到 Ora，配置 TEMPO_ORA=1
fit_choices obag leado olead16
~~~

两次调用分开运行。并发采集可能出现不同批次和生成长度，原实验中个别未保存的请求单独补齐。每个模型用各自的训练隐藏状态做岭回归。第二件用即将写出答案词时的状态，关闭思考时首件也改用第一个状态。单独追加的 360 条只训练高思考版首件的映射。第一阶段的倾向、单纯的任务顺序都可能是捷径，需用成对反向题和替换向量检查。[预定方案](grocery_plan.md)

## 官方任务的 80 次本地运行

下载 [11 个公开元数据文件](https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/tree/0286d531c69037c3a23f25784cc010a58eb20375/libero/meta) 后可将 `--collect "$libero_meta"` 交给 [bag_astra.py](bag_astra.py) 重新提取。下列脚本直接使用仓库自带的摘要。

~~~bash
python "$src/bag_astra.py" "$src/astra_basket.json" --tasks .
run_original() {
    local name=$1 mode=$2
    shift 2
    for w in soup butter
    do
        "$LP" "$src/bag_live.py" "$name" "official-$w.json" --world "$w" --locked --modes "$mode" "$@"
    done
}
motor=bagfit3/read/18000.pt
# Qwen4，普通服务，关闭思考的专用接口
run_original nativeqoff run --weights "$motor" --slots qlead16/off.npz
# Qwen4，投机服务 TEMPO_MTP=1 TEMPO_NDRAFT=2
run_original nativem run --weights "$motor" --slots qlead16/high.npz
# Ora 专用服务
run_original nativeo run --weights "$motor" --slots olead16/high.npz
# 原版 OpenPI，配置 OPENPI_LIBERO、PI_PY、PI_PATH
run_original nativepi raw
"$LP" "$src/bag_audit.py" baudit nativepi nativeqoff nativem nativeo
"$LP" "$src/bag_astra.py" "$src/astra_basket.json" --verify .
python "$src/bag_records.py" local-basket.json.gz --root . --section official
python "$src/bag_stats.py" local-basket.json.gz --folder "$src"
~~~

重采集时各模型前分别切换相应的服务环境，`QLM_PY` 为语言服务客户端使用的 Python。检查点训练、GPU 并行和语言生成可能带来差异。数字逐字复算使用归档，重复硬件实验不会产生相同的时间戳。
