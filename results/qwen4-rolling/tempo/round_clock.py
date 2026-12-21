"""Rebuild the deadline curves from the published completed physical trials.
One duration per matched question, in milliseconds; null if no valid success.
Neither a replay nor an incomplete cell is used as a live result.
"""

import argparse
import gzip
import json
import statistics
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@cache
def read(name):
    with gzip.open(ROOT / (name + ".gz"), "rt") as f:
        a = json.load(f)
    if isinstance(a, dict):
        return a.get("runs") or a.get("rows") or a
    return a


def rows(name, slot=None, **where):
    data = read(name)
    if slot is not None:
        data = data[slot]
    assert isinstance(data, list)
    return [x for x in data if all(x[k] == v for k, v in where.items())]


def mk(title, source, cap, n, experiments, *, ordered=False):
    assert (ROOT / source).is_file(), source
    out = {"title": title, "reference": source, "seconds": cap, "n": n, "series": []}
    base = None
    for label, role, data in experiments:
        pairs = {}
        for x in data:
            key = (
                x.get("family"),
                x.get("layout"),
                x.get("case"),
                x["pair"],
                x.get("state", x.get("init")),
                x["reset"],
                x.get("code", x.get("goal")),
            )
            ok = bool(x["ok"] and (not ordered or x["order"]))
            ms = x.get("elapsed_ms", x.get("elapsed", x.get("ms")))
            assert key not in pairs and ms > 0 and all(v is not None for v in key[-3:])
            if ok:
                assert ms <= cap * 1000
            pairs[key] = ms if ok else None
        assert len(pairs) == n, (title, label, len(pairs), n)
        if base is None:
            base = list(pairs)
            out["trial_order"] = [list(k[:4]) for k in base]
            assert len({k[:4] for k in base}) == n
        assert set(pairs) == set(base), (title, label, "different trials")
        times = [pairs[k] for k in base]
        good = sorted(m for m in times if m is not None)
        paid = [t * 0.001 if t is not None else cap for t in times]
        o = {
            "name": label,
            "role": role,
            "ok": len(good),
            "mean": round(statistics.mean(paid), 5),
            "median": round(0.001 * statistics.median(good), 5) if good else None,
            "before": {
                str(t): sum(m <= 1000 * t for m in good)
                for t in ([6, 8, 10, 12] if cap == 12 else [12, 16, 20, 26])
            },
            "ms": times,
        }
        if out["series"]:
            ref = out["series"][0]["ms"]
            ratios = [a / b for a, b in zip(ref, times, strict=True) if a and b]
            o["both"] = len(ratios)
            o["first_over_this"] = (
                round(statistics.median(ratios), 5) if ratios else None
            )
            o["only_first"] = sum(
                bool(a) and not b for a, b in zip(ref, times, strict=True)
            )
            o["only_this"] = sum(
                not a and bool(b) for a, b in zip(ref, times, strict=True)
            )
        out["series"].append(o)
    return out


def build():
    def pulses(f, l):
        return [r for r in rows(f, l) if r["pair"] % 5 < 4]

    def pro(f, m, g="task"):
        return rows("pro-" + f, group=g, mode=m)

    def alias(k):
        return rows("alias-full", k)

    def ordered(k):
        return rows("grocery", k)

    def speed(k, mode):
        return [
            r for r in read("speed_runs.json")["test"]["runs"][k] if r["kind"] == mode
        ]

    def bill(k, mode):
        return rows("bill_runs.json", k, kind=mode)

    def permits(shared):
        methods = [
            ("Qwen4 · 抓和放可分别提前", "main", "pm-main", "locked"),
            ("Qwen4 · 仅抓取可提前", "earlier", "pm-main", "old"),
            ("Qwen4 · 等到开始作答", "alt", "pm-main", "wait"),
            ("Ora 语言端 · 两图齐后想", "ora", "pm-ora", "ora"),
        ]
        if shared:
            methods += [
                ("π0.5 · 原题", "pi", "pm-pi", "raw"),
                ("π0.5 · 已知答案", "direct", "pm-pi", "direct"),
            ]
        return [
            (name, role, [r for r in rows(file, mode) if not shared or r["case"] < 6])
            for name, role, file, mode in methods
        ]

    result = [
        mk("铁路与库存，分开决定抓和放", "permit_final.md", 12, 256, permits(False)),
        mk("铁路与库存，前 48 题对比 π0.5", "permit_final.md", 12, 48, permits(True)),
        mk(
            "第 2 秒看颜色，决定物品或地点",
            "contest_final.md",
            12,
            192,
            [
                ("Qwen4 · 提前动，接着想", "main", rows("cv-A", "early")),
                ("Qwen4 · 等到开始作答", "earlier", rows("cv-A", "wait")),
                ("Qwen4 · 仅在第 16 个词元判断", "alt", rows("cv-A", "locked")),
                ("Qwen4 · 提前动，重读两图", "alt", rows("cv-B", "cold")),
                ("Qwen4 · 语言端重复旧图", "alt", rows("cv-B", "stale")),
                ("Qwen4 · 等图齐后开始想", "alt", rows("cv-B", "movie")),
                ("Qwen4 · 两图齐后关闭思考", "alt", rows("cv-B", "off")),
                ("Ora 语言端 · 两图齐后想", "ora", rows("cv-Ora", "ora")),
                ("π0.5 · 原题", "pi", rows("cv-Pi", "raw")),
                ("π0.5 · 已知答案", "direct", rows("cv-Pi", "direct")),
            ],
        ),
        mk(
            "连续换单，判断该放哪",
            "mixed.md",
            12,
            80,
            [
                ("Qwen4 · 合并示范复测", "main", rows("mixed_runs.json", "mixQ")),
                (
                    "Qwen4 · 第一轮",
                    "earlier",
                    rows("main_runs.json", "holdq", kind="parallel"),
                ),
                ("Ora 语言端 · 同一只手", "ora", rows("mixed_runs.json", "mixOra")),
                ("π0.5 · 原题", "pi", rows("main_runs.json", "holdp", kind="raw-skip")),
                (
                    "π0.5 · 已知答案",
                    "direct",
                    rows("main_runs.json", "holdp", kind="direct-skip"),
                ),
            ],
        ),
        mk(
            "计算三笔订单，按排名取放",
            "price.md",
            12,
            80,
            [
                ("Qwen4 · 可提前抓，预定主方法", "main", bill("billhigh", "parallel")),
                ("Qwen4 · 想完再抓", "earlier", bill("billhigh", "wait")),
                ("Qwen4 · 加速后可提前抓", "alt", speed("billmtp", "parallel")),
                ("Qwen4 · 加速后想完再抓", "alt", speed("billmtp", "wait")),
                ("Qwen4 · 关闭思考，重训读出", "alt", speed("offq2", "off")),
                ("Ora 语言端 · 允许提前抓", "ora", bill("billora", "parallel")),
                ("π0.5 · 原题", "pi", bill("billpi", "raw-skip")),
                ("π0.5 · 已知答案", "direct", bill("billpi", "direct-skip")),
            ],
        ),
        mk(
            "看五帧，算账并判断两次闪光",
            "pulse_speed.md",
            12,
            192,
            [
                ("Qwen4 · 加速连续推理", "main", pulses("pulse-X", "mtp")),
                ("Qwen4 · 常规连续推理", "earlier", pulses("pulse-A", "stream")),
                ("Qwen4 · 每帧另起一轮", "alt", pulses("pulse-B", "role")),
                ("Qwen4 · 五帧齐后不思考", "alt", pulses("pulse-B", "off")),
                ("Ora 语言端 · 五帧重读", "ora", pulses("pulse-Ora", "ora")),
                ("π0.5 · 原题", "pi", pulses("pulse-Pi", "raw")),
                ("π0.5 · 已知答案", "direct", pulses("pulse-Pi", "direct")),
            ],
        ),
        mk(
            "伸手后改令，指令换说法",
            "alias.md",
            12,
            144,
            [
                ("Qwen4 · 读最近 16 个状态", "main", alias("temporal")),
                ("Qwen4 · 读最后一个状态", "earlier", alias("current")),
                ("Qwen4 · 改令后重读", "alt", alias("brief")),
                ("Ora 语言端 · 改令后重读", "ora", alias("ora")),
                ("π0.5 · 原题", "pi", alias("raw")),
                ("π0.5 · 直接给目标", "direct", alias("direct")),
            ],
        ),
        mk(
            "没示范过的组合，酒瓶放盘子",
            "pro_result.md",
            12,
            50,
            [
                ("Qwen4 · 预定主方法", "main", pro("q", "aligned")),
                ("Qwen4 · 只给物品和地点编号", "earlier", pro("q", "factored")),
                ("Qwen4 · 只平移", "alt", pro("q", "translated")),
                ("Ora 语言端 · 同一只手", "ora", pro("ora", "aligned")),
                ("π0.5 · 原题", "pi", pro("pi", "pi")),
            ],
        ),
        mk(
            "换说法，五条直接指令",
            "pro_result.md",
            12,
            50,
            [
                ("Qwen4", "main", pro("q", "aligned", "lan")),
                ("Ora 语言端 · 同一只手", "ora", pro("ora", "aligned", "lan")),
                ("π0.5 · 原题", "pi", pro("pi", "pi", "lan")),
            ],
        ),
        mk(
            "家具和物体换位置",
            "site_result.md",
            12,
            100,
            [
                ("Qwen4 · 更新家具位置", "main", rows("site-q", mode="tracked")),
                ("Qwen4 · 保持原位置", "earlier", rows("site-q", mode="original")),
                ("Ora 语言端 · 更新位置", "ora", rows("site-ora")),
                ("π0.5 · 原题", "pi", rows("site-pi")),
            ],
        ),
        mk(
            "第 2 秒才提问，早期思考是否保留",
            "reveal_final.md",
            12,
            192,
            [
                ("Qwen4 · 保留，最多 768 词元", "main", rows("rv-A", "carry")),
                ("Qwen4 · 擦除，最多 768 词元", "earlier", rows("rv-A", "erase")),
                ("Qwen4 · 保留，最多 1536 词元", "main", rows("rv-long", "carry")),
                ("Qwen4 · 擦除，最多 1536 词元", "earlier", rows("rv-long", "erase")),
                ("Ora 语言端 · 重读两图，768 词元", "ora", rows("rv-Ora", "ora")),
                ("π0.5 · 分两次读原题", "pi", rows("rv-Pi", "raw")),
                ("π0.5 · 已知答案", "direct", rows("rv-Pi", "direct")),
            ],
        ),
        mk(
            "两件商品按序入篮，新组合",
            "grocery.md",
            26,
            96,
            [
                ("Qwen4 · 边想边动", "main", ordered("qwen")),
                ("Qwen4 · 想完再动", "earlier", ordered("wait")),
                ("Qwen4 · 关闭思考", "alt", ordered("off")),
                ("Ora 语言端 · 同一只手", "ora", ordered("ora")),
                ("π0.5 · 原题", "pi", ordered("pi_problem")),
                ("π0.5 · 同示范微调，原题", "pi", rows("pi-adapt", "adapt_problem")),
                ("π0.5 · 直接给目标", "direct", ordered("pi_targets")),
                (
                    "π0.5 · 同示范微调，给目标",
                    "direct",
                    rows("pi-adapt", "adapt_targets"),
                ),
            ],
            ordered=True,
        ),
        mk(
            "按付款名次装篮，记住完成进度",
            "rank.md",
            26,
            96,
            [
                ("Qwen4 · 记住进度", "main", rows("rank-live", "memory_qwen")),
                ("Qwen4 · 每次重判", "earlier", rows("rank-live", "qwen")),
                ("Qwen4 · 记住进度，关闭思考", "alt", rows("rank-live", "off")),
                ("Ora 语言端 · 记住进度", "ora", rows("rank-live", "ora")),
                ("π0.5 · 原题", "pi", rows("rank-live", "pi_problem")),
                ("π0.5 · 直接给目标", "direct", rows("rank-live", "pi_targets")),
            ],
            ordered=True,
        ),
        mk(
            "官方装篮任务，不限顺序",
            "official_basket.md",
            26,
            20,
            [
                ("Qwen4 · 边想边动", "main", rows("official_basket.json", "qwen")),
                ("Qwen4 · 关闭思考", "alt", rows("official_basket.json", "off")),
                ("Ora 语言端 · 同一只手", "ora", rows("official_basket.json", "ora")),
                ("π0.5 · 原题", "pi", rows("official_basket.json", "pi")),
            ],
        ),
        mk(
            "五条直接指令，官方初态",
            "matched.md",
            12,
            50,
            [
                (
                    "Qwen4 · 加练起手姿势",
                    "main",
                    rows("matched_runs.json", "matv/parallel"),
                ),
                (
                    "Qwen4 · 原动作网络",
                    "earlier",
                    rows("matched_runs.json", "matq/parallel"),
                ),
                (
                    "Qwen4 · 加练后关闭思考",
                    "alt",
                    rows("matched_runs.json", "matv/short"),
                ),
                (
                    "Ora 语言端 · 原动作网络",
                    "ora",
                    rows("matched_runs.json", "mato/parallel"),
                ),
                ("π0.5 · 原题", "pi", rows("matched_runs.json", "matp/direct")),
            ],
        ),
    ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    d = build()
    if a.table:
        for r in d:
            print(r["title"], r["n"])
            for run in r["series"]:
                print(
                    run["name"],
                    run["before"],
                    run["mean"],
                    run["median"],
                    run.get("first_over_this"),
                )
    else:
        print(json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
