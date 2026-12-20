# 复算 960 次现场试验及 316 次信号干预

[结果](main.md) · [原方案](protocol.md) · [预先选型](selection.md) · [复现实验环境](reproduce.md)

## 用发布的试次重新统计

在本目录运行，使用 Python、NumPy 和默认断言。统计不依赖显卡。未发布模型参数、账户、密钥、私有路径、聊天内容或推理文字。每次结果里的 model_ms 是按请求的前向时长，动作调用之间的调度和等待已在 elapsed_ms 中另计。不要把两者相加。

~~~bash
set -euo pipefail
work=$(mktemp -d)
python report.py main_runs.json.gz --baseline holdp/direct-skip \
  --versus holdq/parallel,holdp/direct-skip \
  --versus holdq/parallel,holdq/wait \
  --versus holdq/parallel,holdq/off \
  --versus holdq/parallel,holdp/raw-skip \
  --versus holdq/parallel,holdo/parallel \
  --versus holdq/parallel,holdob/parallel \
  --versus holdq/parallel,holdq/short \
  --versus holdq/parallel,holdp/options-skip \
  --versus holdq/parallel,holdr/direct-skip \
  --versus holdq/parallel,holdr/raw-skip > "$work/score.json"
cmp main_metrics.json "$work/score.json"
python counter.py main_intervention.json
python diagnose.py main_runs.json.gz --swap main_intervention.json > "$work/steps.json"
cmp main_diagnostics.json "$work/steps.json"
~~~

计时和评分的主要字段见[字段说明](reproduce.md)。choice_live 要求控制循环在截止时刻前实际收到并采用语言状态。关思考和直接短句不会额外发送提前抓取信号，不能把 correct_pick 为 0 理解成早期物品全猜错。postcheck 含通过以后的 50 步任务谓词、再次接触和漂移复核。干预只在同一起点的两条指令都存在及时去向时换入另一份向量。干预表保留被换出和换入的选择，没用真值替换。

## 从模型重跑

先按[开发环境与权重](reproduce.md)配置可执行文件、私有服务目录、显卡、模型和模块路径，重建示范、dry 和 routeall。下列命令从实验数据目录运行，src 指向当前源码目录。向量读出和现场试验要各自指向正确的服务。所有联机计时命令都在独占的单卡上运行。换语言模型时修改 Q4、Q4_DECISION_WORK、Q4_DECISION_PORT，另建空私有目录并重启对应实例。访问密钥由 launch.sh 生成，不能提交到仓库。真实计时存在硬件负载和调度波动。

~~~bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TEMPO_SAVE_INPUTS=1
args=(--split test --count 20 --weights routeall/12000.pt --tokens 1536 --clear)
fit_readout() {
  "$QLM_PY" "$src/collect.py" dev "$1"
  "$QLM_PY" "$src/collect.py" train "$1" --image-map "$src/lookup.json" --limit "$2"
  "$QLM_PY" "$src/early.py" "$1" "$3" --cut 1 --reg 1 --fixed
}
# Qwen4 实例
export TEMPO_ORA=0 TEMPO_QUESTION=brief
fit_readout compact 64 read1.npz
"$LP" "$src/joint.py" holdq "${args[@]}" --readout read1.npz --modes parallel,wait,off,short
# 切到 Ora-BF16，服务和客户端均使用 TEMPO_ORA=1
export TEMPO_ORA=1 TEMPO_QUESTION=base
fit_readout oradata 64 orabase1.npz
"$LP" "$src/joint.py" holdo "${args[@]}" --readout orabase1.npz --modes parallel,off
export TEMPO_QUESTION=brief
fit_readout orabrief 1 oread1.npz
"$LP" "$src/joint.py" holdob "${args[@]}" --readout oread1.npz --modes parallel
~~~

原始 π0.5 的 PI_PY、PI_PATH 需要能导入 JAX、openpi 和 openpi_client。实测 JAX 0.5.3，OPENPI_LIBERO 指向从 gs://openpi-assets/checkpoints/pi05_libero/ 下载的官方 JAX 目录，16 个文件在传输后重新核对摘要。数据归一化文件 SHA-256 前 16 位为 b3a44bb2810436fb。模型配置 pi05=True、action_horizon=10、discrete_state_input=False、max_token_len=200。推理预热 4 次，按每个起点重置采样噪声，两个方向相同。代码用[OpenPI 的标准策略接口](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy_config.py)。

本地已安装 OpenPI 缺少版本标记。和上面提交逐项核对，模型 pi0.py、gemma.py、siglip.py、tokenizer.py、策略 policy.py、policy_config.py 及 transforms.py 的 Git 文件摘要相同。pi0_config.py 缺 PyTorch 编译选项，training/config.py 的差别在其他任务、注释和数据配置，pi05_libero 配置相同。libero_policy.py 旧版对二维输出取前七列，新版用省略号支持更高维输入。此处确认实际形状为 10×7。这不能覆盖未核查依赖。

~~~bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
# 先导出 OPENPI_LIBERO、PI_PY 和 PI_PATH
test -d "$OPENPI_LIBERO/params"
"$LP" "$src/clockwork.py" holdp --split test --count 20 --steps 10 --methods skip --prompts direct,raw,options
# 切到 RLinf 环境，设置 PI05_MODEL，PI_PY 和 PI_PATH
unset OPENPI_LIBERO
PI_GRAPH=1 "$LP" "$src/clockwork.py" holdr --split test --count 20 --steps 5 --methods skip --prompts direct,raw
"$LP" "$src/intervene.py" holdq/parallel holdfx routeall/12000.pt read1.npz
"$LP" "$src/replay.py" audit holdq holdp holdr holdo holdob holdfx
"$LP" "$src/durability.py" durable holdq holdp holdr holdo holdob
python "$src/series.py" . main main_runs.json.gz
python "$src/counter.py" main_intervention.json --from-dir holdfx
~~~

[复算程序](extract.py)核查每条执行命令来自一次已返回的模型预测，空拍时仅保持夹爪，控制拍、命令时间、实际模型状态与读出一致。另用[物理重放](replay.py)逐项比较仿真状态和判定，干预中原样重算逐项比较命令。对原始作用生效之前的重算可读保留的真实模型图像，一旦执行不同命令，只用当前仿真画面。重放以 1 拍为缺省动作返回时延，已观测到的同拍请求按实测延迟返回。对原题之外的重放，任一去向稳定即停。该组不主张重放速度等于真实速度。
