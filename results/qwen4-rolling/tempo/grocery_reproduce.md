# 两件商品先后入篮的复算

公开数据足以逐条统计。需 Python、NumPy 和同目录内的依赖。前三组不需要模型权重。最后一组是兼容性检查。

~~~bash
python bag_stats.py grocery.gz | cmp - grocery.json
python bag_effect.py bag-eval.gz | cmp - bag-eval.json
python progress_stats.py progress-check.gz | cmp - progress-check.json
python bag_stats.py official_basket.json.gz | cmp - official_basket_metrics.json
~~~

## 重新采集

[先准备仿真、训练、读出、出题和模型服务](basket_reproduce.md)。使用独立的本地结果目录，令 src 指向这里的代码。按下列注释分别设置语言服务和 OpenPI 环境。每一版使用专属服务和单张 GPU。TEMPO_SAVE_INPUTS 让重放能够与原命令使用的相机相比较。静态题目的决策切换只取决于模型响应，场景仍以 20 Hz 走。

~~~bash
export TEMPO_SAVE_INPUTS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_order() {
    local name=$1 mode=$2
    shift 2
    "$LP" "$src/bag_live.py" "$name" groceries-test.json --modes "$mode" --count 48 --locked "$@"
}
arm=bagfit3/read/18000.pt
# Qwen4 高思考投机解码，TEMPO_MTP=1 TEMPO_NDRAFT=2
run_order bagm run,wait --weights "$arm" --slots qlead16/high.npz
# Qwen4 普通解码，关闭思考的读出
run_order bagoff run --weights "$arm" --slots qlead16/off.npz
# 切换到 Ora 服务和环境
run_order bago run --weights "$arm" --slots olead16/high.npz
# OpenPI 原版 pi05_libero
run_order bagpi direct,raw
# 直接给两件商品，手臂决定执行进度
run_order bagideal target --weights "$arm"
run_order bagjoint target --weights bagfit3/joint/18000.pt

# 按原时刻向同一动作网络提供另一条题的第二个向量
"$LP" "$src/bag_swap.py" bagm/run bagmx "$arm" qlead16/high.npz
# 以下两项仅分析直接给定目标的动作端
"$LP" "$src/bag_clearance.py" bagideal/target clear
"$LP" "$src/bag_progress.py" bagideal/target pCarry "$arm"

"$LP" "$src/bag_audit.py" baudit bagm bagoff bago bagpi bagideal bagjoint bagmx clear pCarry --begin 24000 --end 24048
python "$src/bag_records.py" grocery.gz --root . --section main
python "$src/bag_effect.py" bag-eval.gz --live grocery.gz --root .
python "$src/progress_records.py" progress-check.gz --root .
~~~

重放和独立物理检查可以用 workers 与 rank 参数分片。运行期间的硬件负载、批次、浮点误差会改变响应和轨迹。上面的采集命令用来重新做实验。逐字一致的统计以本仓库发布的归档为准。

## 数据怎么读

- grocery.gz 的 rows 按版本分组。同一 layout 下的 pair 0 和 1 共用物理初态，code 是[编号表](grocery_plan.md)里的有序商品。ok 表示在截止前两件放稳，order 检查顺序，两者都真才计主指标。moving 是首次运动指令，decision 是第二条决定到达，ms 是结束时刻，单位均为从首帧算起的毫秒。
- bag-eval.gz 的 identical 检查原样命令，flip 交换向量，mute 置空后一份条件。own 和 other 要求不同，均按商品入篮顺序和最终稳定判定。同一条可在干预前后分别完成不同的目标。
- progress-check.gz 包含同时间表下的动作阶段记忆和松手前落点平移。平移方案使用特权信息。任何从多条反事实中挑出的成功数都与部署成绩分列。时间为仿真步数换算，不沿用实测延迟。
