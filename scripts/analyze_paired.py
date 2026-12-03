import json, math, pathlib, statistics
from collections import Counter

def load_run(base_dir):
    base = pathlib.Path(base_dir)
    records = {}
    for res_path in sorted(base.glob("shard-*/episode-*/result.json")):
        ep_dir = res_path.parent
        shard = ep_dir.parent.name
        res = json.loads(res_path.read_text())
        task_meta = json.loads((ep_dir / "task.json").read_text())
        robot = task_meta["task"]
        task_name = robot["init_kwargs"]["task"]
        init_state = robot["reset_kwargs"]["init_state"]
        key = (task_name, init_state)

        out_path = ep_dir / "outcome.json"
        out = json.loads(out_path.read_text()) if out_path.exists() else None

        jsonl_path = ep_dir / "codex.jsonl"
        mcp_calls = 0
        action_calls = 0
        mcp_errors = 0
        mcp_error_msgs = []
        saw_ts_in_resp = 0
        saw_ts_true = 0
        post_success_err = 0
        schema_err = 0
        agent_msgs = []
        usage_in = 0
        usage_out = 0
        turns = 0
        turn_failed_msg = None

        if jsonl_path.exists():
            for ln in jsonl_path.read_text().splitlines():
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                et = ev.get("type")
                if et == "item.completed":
                    it = ev.get("item", {})
                    if it.get("type") == "mcp_tool_call":
                        mcp_calls += 1
                        tool = it.get("tool")
                        if tool in ("move_by", "move_to", "set_gripper"):
                            action_calls += 1
                        err = it.get("error")
                        res_obj = it.get("result") or {}
                        is_err = bool(err) or bool(res_obj.get("isError"))
                        txt = json.dumps(res_obj)
                        has_ts = "task_success" in txt
                        has_ts_true = ('"task_success": true' in txt) or ('\\"task_success\\": true' in txt)
                        if has_ts:
                            saw_ts_in_resp += 1
                            if has_ts_true:
                                saw_ts_true += 1
                        if is_err:
                            mcp_errors += 1
                            msg = str(err or res_obj.get("content", ""))[:200]
                            mcp_error_msgs.append((tool, msg))
                            if "already complete" in msg.lower():
                                post_success_err += 1
                            if "validationerror" in msg.lower() or "schema" in msg.lower():
                                schema_err += 1
                    elif it.get("type") == "agent_message":
                        t = it.get("text", "").replace("<|im_end|>", "").strip()
                        agent_msgs.append(t)
                elif et == "turn.completed":
                    turns += 1
                    u = ev.get("usage") or {}
                    usage_in += u.get("input_tokens", 0)
                    usage_out += u.get("output_tokens", 0)
                elif et == "turn.failed":
                    turn_failed_msg = str(ev.get("error", {}).get("message", ""))[:200]

        first_success_move = None
        num_moves_after_first_success = 0
        move_success_flags = []
        if out and out.get("process_rewards"):
            prs = out["process_rewards"]
            for idx, pr in enumerate(prs, 1):
                s = bool(pr.get("task_success"))
                move_success_flags.append(s)
                if s and first_success_move is None:
                    first_success_move = idx
            if first_success_move is not None:
                num_moves_after_first_success = len(prs) - first_success_move

        records[key] = {
            "task": task_name,
            "init_state": init_state,
            "shard": shard,
            "episode_dir": str(ep_dir),
            "status": res.get("status"),
            "error": res.get("error"),
            "turn_failed_msg": turn_failed_msg,
            "final_success": bool(res.get("task_success")),
            "ever_success": bool(out.get("ever_task_success")) if out else None,
            "num_moves": out.get("num_moves") if out else action_calls,
            "num_steps": out.get("num_steps") if out else None,
            "peak_progress": out.get("peak_progress") if out else None,
            "mcp_calls": mcp_calls,
            "action_calls": action_calls,
            "mcp_errors": mcp_errors,
            "mcp_error_msgs": mcp_error_msgs,
            "post_success_err": post_success_err,
            "schema_err": schema_err,
            "saw_ts_in_resp": saw_ts_in_resp,
            "saw_ts_true": saw_ts_true,
            "usage_in": usage_in,
            "usage_out": usage_out,
            "usage_total": usage_in + usage_out,
            "turns": turns,
            "first_success_move": first_success_move,
            "moves_after_first_success": num_moves_after_first_success,
            "move_success_flags": move_success_flags,
            "last_msg": agent_msgs[-1][:300] if agent_msgs else "",
        }
    return records

runA = load_run(f"{pathlib.Path.home()}/data/neso-verify/runs/runA-vanilla-100")
runB = load_run(f"{pathlib.Path.home()}/data/neso-verify/runs/runB-masked-100")

assert len(runA) == 100 and len(runB) == 100, f"Counts: A={len(runA)} B={len(runB)}"
assert set(runA.keys()) == set(runB.keys()), "Mismatched keys!"
print("PAIRING_VERIFIED: 100/100 exact (task, init_state) match!")

def summarize(name, recs):
    vals = list(recs.values())
    n = len(vals)
    succ = sum(v["final_success"] for v in vals)
    comp = [v for v in vals if v["status"] == "completed"]
    errs = [v for v in vals if v["status"] != "completed"]
    ever_known = [v for v in vals if v["ever_success"] is not None]
    ever_succ = sum(v["ever_success"] for v in ever_known)
    overrun = [v for v in comp if v["ever_success"] and not v["final_success"]]
    premature = [v for v in comp if (not v["ever_success"]) and (not v["final_success"])]
    succ_eps = [v for v in vals if v["final_success"]]
    extra_moves_on_succ = [v["moves_after_first_success"] for v in succ_eps if v["first_success_move"] is not None]

    err_types = Counter()
    for v in errs:
        e = str(v["error"] or "")
        tfm = v["turn_failed_msg"] or ""
        if "TimeoutError" in e:
            err_types["TimeoutError (600s)"] += 1
        elif "Codex exited" in e:
            if "max_output_tokens" in tfm:
                err_types["max_output_tokens (16384)"] += 1
            else:
                err_types["Codex exit-1: " + (tfm or e)] += 1
        else:
            err_types[e[:100]] += 1

    mcp_err_cats = Counter()
    for v in vals:
        for tool, msg in v["mcp_error_msgs"]:
            mcp_err_cats[(tool, msg[:120])] += 1

    comp_succ = sum(v["final_success"] for v in comp)
    tot_mcp = sum(v["mcp_calls"] for v in vals)
    tot_act = sum(v["action_calls"] for v in vals)
    tot_mcperr = sum(v["mcp_errors"] for v in vals)
    tot_schema = sum(v["schema_err"] for v in vals)
    tot_post = sum(v["post_success_err"] for v in vals)
    tot_sawts = sum(v["saw_ts_in_resp"] for v in vals)

    print(f"\n================ {name} ================")
    print(f"Total episodes: {n} | Completed: {len(comp)} | Errors: {len(errs)}")
    print(f"Final SR: {succ}/{n} ({100*succ/n:.1f}%)")
    print(f"Ever-reached-success (among {len(ever_known)} w/ outcome.json): {ever_succ}/{len(ever_known)} ({100*ever_succ/len(ever_known):.1f}%)")
    print(f"Completed breakdown: TrueSuccess={comp_succ}, OverRun(ever=T,final=F)={len(overrun)}, PrematureStop(ever=F,final=F)={len(premature)}")
    print(f"Error breakdown: {dict(err_types)}")
    print(f"MCP audit: total_mcp_calls={tot_mcp}, total_action_calls={tot_act}, mcp_errors={tot_mcperr}, schema_errs={tot_schema}, post_success_errs={tot_post}, saw_ts_in_resp={tot_sawts}")
    if mcp_err_cats:
        print("  MCP error samples:", mcp_err_cats.most_common(5))
    a_all = statistics.mean(v["action_calls"] for v in vals)
    a_comp = statistics.mean(v["action_calls"] for v in comp)
    a_succ = statistics.mean(v["action_calls"] for v in succ_eps)
    m_comp = statistics.mean(v["num_moves"] for v in comp)
    m_succ = statistics.mean(v["num_moves"] for v in succ_eps)
    uo_comp = statistics.mean(v["usage_out"] for v in comp)
    uo_succ = statistics.mean(v["usage_out"] for v in succ_eps)
    ui_comp = statistics.mean(v["usage_in"] for v in comp)
    ui_succ = statistics.mean(v["usage_in"] for v in succ_eps)
    ut_comp = statistics.mean(v["usage_total"] for v in comp)
    ut_succ = statistics.mean(v["usage_total"] for v in succ_eps)
    print(f"Avg action_calls: all100={a_all:.2f} | completed={a_comp:.2f} | succeeded={a_succ:.2f}")
    print(f"Avg num_moves: completed={m_comp:.2f} | succeeded={m_succ:.2f}")
    print(f"Avg output_tokens: completed={uo_comp:.1f} | succeeded={uo_succ:.1f}")
    print(f"Avg input_tokens: completed={ui_comp:.1f} | succeeded={ui_succ:.1f}")
    print(f"Avg total_tokens: completed={ut_comp:.1f} | succeeded={ut_succ:.1f}")
    if extra_moves_on_succ:
        gt0 = sum(x > 0 for x in extra_moves_on_succ)
        print(f"On succeeded eps: avg moves AFTER first task_success=True: {statistics.mean(extra_moves_on_succ):.2f} ({gt0}/{len(extra_moves_on_succ)} took >=1 extra move after already succeeding; max={max(extra_moves_on_succ)})")

summarize("RUN A (VANILLA Neso-4B)", runA)
summarize("RUN B (ORACLE-MASKED Neso-4B)", runB)

both_pass = sum(runA[k]["final_success"] and runB[k]["final_success"] for k in runA)
a_only = sum(runA[k]["final_success"] and not runB[k]["final_success"] for k in runA)
b_only = sum(not runA[k]["final_success"] and runB[k]["final_success"] for k in runA)
both_fail = sum(not runA[k]["final_success"] and not runB[k]["final_success"] for k in runA)
n_disc = a_only + b_only
k_min = min(a_only, b_only)
p_mcnemar = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k_min + 1)) * (0.5 ** n_disc)) if n_disc > 0 else 1.0
print(f"\n=== PAIRED 2x2 CONTINGENCY (N=100) ===")
print(f"Both Pass: {both_pass} | A-only Pass (Vanilla+, Masked-): {a_only} | B-only Pass (Vanilla-, Masked+): {b_only} | Both Fail: {both_fail}")
print(f"Delta SR (B - A): {(both_pass+b_only) - (both_pass+a_only):+d} pp | Exact two-sided McNemar p = {p_mcnemar:.6g}")

tasks = sorted({k[0] for k in runA})
print("\n=== PER-TASK BREAKDOWN (10 tasks x 10 init_states = 100 paired) ===")
print(f"{'Task':<54} | {'A SR':>5} | {'B SR':>5} | {'Diff':>4} | {'BEvr':>4} | {'BPrm':>4} | {'BOvr':>4} | {'AErr':>4} | {'BErr':>4} | {'AMov':>5} | {'BMov':>5}")
per_task_rows = []
for t in tasks:
    ks = [(t, i) for i in range(10)]
    sa = sum(runA[k]["final_success"] for k in ks)
    sb = sum(runB[k]["final_success"] for k in ks)
    eb = sum(bool(runB[k]["ever_success"]) for k in ks if runB[k]["ever_success"] is not None)
    pb = sum(runB[k]["status"] == "completed" and (not runB[k]["ever_success"]) and (not runB[k]["final_success"]) for k in ks)
    ob = sum(runB[k]["status"] == "completed" and bool(runB[k]["ever_success"]) and (not runB[k]["final_success"]) for k in ks)
    ea = sum(runA[k]["status"] != "completed" for k in ks)
    eb_err = sum(runB[k]["status"] != "completed" for k in ks)
    amov = statistics.mean(runA[k]["action_calls"] for k in ks)
    bmov = statistics.mean(runB[k]["action_calls"] for k in ks)
    short = t.replace("pick_up_the_black_bowl_", "").replace("_and_place_it_on_the_plate", "")
    print(f"{short:<54} | {sa:>2}/10 | {sb:>2}/10 | {sb-sa:>+4d} | {eb:>2}/10 | {pb:>4d} | {ob:>4d} | {ea:>4d} | {eb_err:>4d} | {amov:>5.1f} | {bmov:>5.1f}")
    per_task_rows.append({"task": t, "short": short, "sr_a": sa, "sr_b": sb, "diff": sb-sa, "b_ever": eb, "b_premature": pb, "b_overrun": ob, "a_err": ea, "b_err": eb_err, "a_avg_act": round(amov, 2), "b_avg_act": round(bmov, 2)})

for label, csv_path in [("Run A", f"{pathlib.Path.home()}/data/neso-verify/logs/runA-vram.csv"),
                        ("Run B", f"{pathlib.Path.home()}/data/neso-verify/logs/runB-vram.csv")]:
    p = pathlib.Path(csv_path)
    if p.exists():
        mems, utils, temps, pwrs = [], [], [], []
        for ln in p.read_text().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 6:
                try:
                    mems.append(float(parts[2].split()[0]))
                    utils.append(float(parts[3].split()[0]))
                    temps.append(float(parts[4].split()[0]))
                    pwrs.append(float(parts[5].split()[0]))
                except Exception:
                    pass
        if mems:
            print(f"\n{label} GPU telemetry (6x RTX 4090): peak_vram={max(mems):.0f} MiB, mean_util={statistics.mean(utils):.1f}%, max_temp={max(temps):.0f}C, max_pwr={max(pwrs):.1f}W")

print("\n=== CANDIDATE PAIRED EXAMPLES ===")
overrun_cases = [k for k in runB if runB[k]["status"] == "completed" and runB[k]["ever_success"] and not runB[k]["final_success"]]
print(f"Over-run cases in B (ever=T, final=F): {len(overrun_cases)}")
for k in overrun_cases[:5]:
    print("  OVERRUN:", k, "A_succ=", runA[k]["final_success"], "A_act=", runA[k]["action_calls"], "B_act=", runB[k]["action_calls"], "B_first_succ=", runB[k]["first_success_move"], "B_flags=", runB[k]["move_success_flags"], "B_last_msg=", runB[k]["last_msg"][:140])

extra_move_cases = [k for k in runB if runB[k]["final_success"] and runB[k]["moves_after_first_success"] >= 2]
print(f"Succeeded-with-extra-moves in B (>=2 moves after first success): {len(extra_move_cases)}")
for k in extra_move_cases[:5]:
    print("  EXTRA_MOVES:", k, "A_act=", runA[k]["action_calls"], "B_act=", runB[k]["action_calls"], "B_first_succ=", runB[k]["first_success_move"], "B_extra=", runB[k]["moves_after_first_success"], "B_last_msg=", runB[k]["last_msg"][:140])

premature_a_pass = [k for k in runB if runA[k]["final_success"] and runB[k]["status"] == "completed" and (not runB[k]["ever_success"]) and (not runB[k]["final_success"])]
print(f"A-Pass vs B-Premature-Stop cases: {len(premature_a_pass)}")
for k in premature_a_pass[:8]:
    print("  PREMATURE:", k, "A_act=", runA[k]["action_calls"], "B_act=", runB[k]["action_calls"], "B_peak_prog=", round(runB[k]["peak_progress"] or 0, 3), "B_last_msg=", runB[k]["last_msg"][:140])

report = {
    "paired_2x2": {"both_pass": both_pass, "a_only": a_only, "b_only": b_only, "both_fail": both_fail, "mcnemar_p": p_mcnemar},
    "per_task": per_task_rows,
    "runA": {f"{k[0]}::{k[1]}": v for k, v in runA.items()},
    "runB": {f"{k[0]}::{k[1]}": v for k, v in runB.items()},
}
pathlib.Path(f"{pathlib.Path.home()}/data/neso-verify/analysis/paired-100-report.json").write_text(json.dumps(report, indent=2))
print(f"\nSAVED {pathlib.Path.home()}/data/neso-verify/analysis/paired-100-report.json")
