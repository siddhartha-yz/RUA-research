import json, pathlib

rep = json.loads(pathlib.Path(f"{pathlib.Path.home()}/data/neso-verify/analysis/paired-100-report.json").read_text())

print("=== RUN B NON-COMPLETED WITH EVER_SUCCESS=TRUE ===")
for k, v in rep["runB"].items():
    if v["status"] != "completed" and v["ever_success"]:
        print(" ", k, v["status"], v["error"], "first_succ=", v["first_success_move"], "act=", v["action_calls"], "flags_tail=", v["move_success_flags"][-10:])

print("\n=== RUN B TOP EXTRA-MOVES ON SUCCEEDED ===")
succ_b = [v for v in rep["runB"].values() if v["final_success"]]
for v in sorted(succ_b, key=lambda x: -x["moves_after_first_success"])[:5]:
    print(" ", v["task"], "init=", v["init_state"], "first_succ=", v["first_success_move"], "total_moves=", v["num_moves"], "extra=", v["moves_after_first_success"])

# Also check how many Run A episodes explicitly mention "task_success" in reasoning/agent_message!
for label, run_dict in [("Run A", rep["runA"]), ("Run B", rep["runB"])]:
    mentions = 0
    for k, v in run_dict.items():
        p = pathlib.Path(v["episode_dir"]) / "codex.jsonl"
        if p.exists():
            hit = False
            for ln in p.read_text().splitlines():
                ev = json.loads(ln)
                if ev.get("type") == "item.completed":
                    it = ev.get("item", {})
                    if it.get("type") in ("agent_message", "reasoning"):
                        if "task_success" in str(it.get("text", "")):
                            hit = True
            if hit:
                mentions += 1
    print(f"{label}: episodes where model text/reasoning mentions 'task_success': {mentions}/100")

def dump_pair(task_name, init_state, out_lines):
    k = f"{task_name}::{init_state}"
    for label, run in [("RUN A (Vanilla)", rep["runA"][k]), ("RUN B (Masked)", rep["runB"][k])]:
        ep_dir = pathlib.Path(run["episode_dir"])
        out_data = json.loads((ep_dir / "outcome.json").read_text()) if (ep_dir / "outcome.json").exists() else {}
        prs = out_data.get("process_rewards") or []
        out_lines.append(f"\n--- {label} | {task_name} init={init_state} | dir={ep_dir} ---")
        out_lines.append(
            f"    status={run['status']} final_success={run['final_success']} ever_success={run['ever_success']} "
            f"num_moves={run['num_moves']} peak_progress={run['peak_progress']} "
            f"first_succ={run['first_success_move']} extra_after_succ={run['moves_after_first_success']}"
        )
        move_idx = 0
        for ln in (ep_dir / "codex.jsonl").read_text().splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("type") == "item.completed":
                it = ev.get("item", {})
                if it.get("type") == "agent_message":
                    txt = it.get("text", "").replace("<|im_end|>", "").strip().replace("\n", " ")
                    out_lines.append(f"    [MSG] {txt[:260]}")
                elif it.get("type") == "reasoning":
                    txt = it.get("text", "").strip().replace("\n", " ")
                    if "task_success" in txt or "complete" in txt.lower() or "done" in txt.lower():
                        out_lines.append(f"    [REASON] {txt[:260]}")
                elif it.get("type") == "mcp_tool_call":
                    tool = it.get("tool")
                    args = it.get("arguments")
                    res_obj = it.get("result") or {}
                    res_txt = json.dumps(res_obj)
                    ts_seen = "NONE(masked)"
                    if '"task_success": true' in res_txt or '\\"task_success\\": true' in res_txt:
                        ts_seen = "TRUE"
                    elif '"task_success": false' in res_txt or '\\"task_success\\": false' in res_txt:
                        ts_seen = "FALSE"
                    true_ts = None
                    is_act = tool in ("move_by", "move_to", "set_gripper")
                    if is_act:
                        move_idx += 1
                        if move_idx <= len(prs):
                            true_ts = bool(prs[move_idx - 1].get("task_success"))
                    tag = str(move_idx) if is_act else "-"
                    out_lines.append(f"    [TOOL #{tag}] {tool}({json.dumps(args)}) -> llm_saw_ts={ts_seen} | true_env_ts={true_ts}")

lines = []
dump_pair("pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate", 4, lines)
dump_pair("pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate", 1, lines)
dump_pair("pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate", 7, lines)

text = "\n".join(lines)
pathlib.Path(f"{pathlib.Path.home()}/data/neso-verify/analysis/paired-excerpts.txt").write_text(text)
print(f"\nWrote {len(lines)} lines to paired-excerpts.txt")
print(text)
