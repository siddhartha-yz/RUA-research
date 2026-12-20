# 共同抓法的结果是否依赖一次训练

在[前后段互换](crossed.md)的首轮结果之后，又从头训练两次。每个随机种子各用两种数据训一套，样本都是 1,176 段。旧版用独立抓法，新版保留去柜顶的示范，重做 182 段去酒架的示范，让每一对用完全相同的开头。选在第 65 拍，即模拟时间 3.25 秒，才给去向。以下三元组按训练种子 63195、63196、63197 排列。一个单位是同一起点，两种去向都要放稳。这里直接给动作网络答案，无语言模型和实时时钟。

|训练在哪段使用共同抓法|24 个普通布局|16 个物品位置扰动布局|
|---|---|---|
|两段都不用|0、0、0|2、0、0|
|仅给出目的地后|15、20、17|8、10、11|
|仅给出目的地前|0、0、0|1、0、0|
|两段都用|23、23、22|10、12、12|

**只替换起步时的策略没有解决问题。** 同一种起步、同一份已经到手的物理状态，在目的地到来后换成学过共同抓法的版本，才能在更多布局中把两种结果都做出来。不能把这解释成必须训练更漂亮的起步轨迹。

另一个细节能排除相当一部分“手已经无法挽回”的解释。只走新版头四拍，0.20 秒后明确告诉旧版要去酒架。普通布局三次训练里分别有 24、23、22 次放到柜顶，去酒架均为 0。在相同开头继续用新版，两个方向都完成 24、24、23 对。第 4 拍就能产生影响，可能是后半策略依赖早期状态或上一条控制命令。还需单独干预才能确认是哪项。

代价也重复出现。一开始就给答案时，普通布局旧版做成 24、23、23 对，新版 23、24、22 对。物品位置单独添加水平扰动后旧版 14、10、14 对，新版 10、12、11 对。共同抓法不保证提高即时决策的水平。

[首轮数据](additional_runs.json.gz) · [补测 1,728 条](replicates.json.gz) · [三次重算](replicate_metrics.json)

所有新增轨迹都重放核验。第一次训练的 3.25 秒与立即给答案结果直接沿用旧记录，补测 128 条扰动布局 0.20 秒记录。第二、三次各新测 800 条。起点在三次中重复使用，合计仍为 40 个布局。覆盖训练随机性的证据只有三次。

~~~bash
python replicates.py replicates.json.gz > check.json
cmp check.json replicate_metrics.json
~~~

先按[复现实录](reproduce.md)和[前后段互换](crossed.md)生成首轮数据。以下在同一个数据目录运行，src 指向代码位置。

~~~bash
"$LP" "$src/twins.py" twins --version 1 --extra
for version in 2 3; do
  for kind in matched route; do
    if [ "$kind" = matched ]; then stem=match; else stem=pair; fi
    "$LP" "$src/student_train.py" . "${stem}${version}" --rack "$kind" --intersection --only-pairs \
       --nominal 96 --jitter 180 --steps 12000 --seed "$((63194+version))"
  done
  "$LP" "$src/twins.py" twins --version "$version"
done
"$LP" "$src/replay.py" audit twins
python "$src/replicates.py" replicates.json.gz --root .
~~~
