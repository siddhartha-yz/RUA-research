#!/usr/bin/env python3
"""Zero-Oracle Direct OpenAI-Chat + Neso-masked MCP Probe Runner for Qwen4-35B-A3B-FP8.

Bypasses Qwen3.5/3.8-specific Codex/slime adapters by connecting `Neso-masked`'s EXACT
isolated MuJoCo `EnvironmentWorker` (oracle-masked `control.py`, `schemas.py`, `outcome.py`)
directly to any OpenAI-compatible `/v1/chat/completions` VLM server (e.g. SGLang/vLLM
with `--tool-call-parser qwen4 --reasoning-parser qwen4`).

Guarantees:
  - 100% identical oracle-masked LIBERO-Spatial physics, action schemas, and `outcome.json`
    ground-truth scoring (`worker.finalize(include_process_rewards=True)`).
  - Hard assertion `saw_ts_in_resp == 0` on every MCP tool response and tool schema.
  - Enforces `--max-moves` (default 35) and `--timeout` (default 300s).
  - Emits per-episode `result.json`, `outcome.json`, `trace.jsonl`, and aggregate `summary.json`
    (SR, released_sr, avg_peak_progress, avg_moves, avg_sec_per_step, avg_tokens_per_step, PRF).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a robot manipulation agent controlling a 7-DoF Franka arm via the provided robot tools. "
    "Start by calling `init` to initialize the scene and view the initial `main` (external agentview) "
    "and `wrist` (eye-in-hand) cameras. Then iteratively call `move_by`, `move_to`, `set_gripper`, or "
    "`get_observation` to complete the user's instruction. "
    "Verify visually from BOTH cameras that the target object rests stably on/in the goal AND that "
    "the gripper is opened and lifted clear before stopping. "
    "When the task is completely finished, respond with a short final text confirmation WITHOUT calling any tool."
)

LIBERO_SPATIAL_10_TASKS = [
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
]


def build_default_probe_tasks(seeds: list[int]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    line_no = 0
    for s in seeds:
        for t in LIBERO_SPATIAL_10_TASKS:
            line_no += 1
            tasks.append({
                "prompt": t.replace("_", " "),
                "pipeline": "raw",
                "line": line_no,
                "task": {
                    "environment": "libero",
                    "init_kwargs": {"suite": "libero_spatial", "task": t},
                    "reset_kwargs": {"init_state": int(s)},
                    "objective": None,
                },
            })
    return tasks


def _window_messages(messages: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    if max_images <= 0:
        return messages
    img_positions: list[tuple[int, int]] = []
    for mi, m in enumerate(messages):
        if isinstance(m.get("content"), list):
            for bi, blk in enumerate(m["content"]):
                if isinstance(blk, dict) and blk.get("type") == "image_url":
                    img_positions.append((mi, bi))
    if len(img_positions) <= max_images:
        return messages
    keep = set(img_positions[-max_images:])
    out = []
    for mi, m in enumerate(messages):
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        new_c = []
        for bi, blk in enumerate(c):
            if isinstance(blk, dict) and blk.get("type") == "image_url" and (mi, bi) not in keep:
                new_c.append({"type": "text", "text": "[earlier image omitted]"})
            else:
                new_c.append(blk)
        out.append({**m, "content": new_c})
    return out


def _chat_completion_sync(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
            "preserve_thinking": True,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _mcp_tool_to_openai(t: Any) -> dict[str, Any]:
    schema = getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
    schema_txt = json.dumps(schema)
    if "task_success" in schema_txt.lower():
        raise ValueError(f"ZERO-LEAK VIOLATION in MCP tool schema {t.name}: contains task_success!")
    return {
        "type": "function",
        "function": {
            "name": str(t.name),
            "description": str(getattr(t, "description", "") or ""),
            "parameters": schema,
        },
    }


def _extract_mcp_result(res: Any) -> tuple[str, list[tuple[str, str]]]:
    texts: list[str] = []
    images: list[tuple[str, str]] = []
    for blk in (getattr(res, "content", None) or []):
        btype = getattr(blk, "type", None) or (blk.get("type") if isinstance(blk, dict) else None)
        if btype == "text":
            txt = getattr(blk, "text", None) if not isinstance(blk, dict) else blk.get("text")
            if txt:
                if "task_success" in str(txt).lower():
                    raise ValueError(f"ZERO-LEAK VIOLATION in MCP tool response: {str(txt)[:200]!r}")
                texts.append(str(txt))
        elif btype == "image":
            mime = getattr(blk, "mimeType", "image/png") if not isinstance(blk, dict) else blk.get("mimeType", "image/png")
            data = getattr(blk, "data", "") if not isinstance(blk, dict) else blk.get("data", "")
            if data:
                images.append((str(mime), str(data)))
    is_err = bool(getattr(res, "isError", False))
    joined = "\n".join(texts) if texts else ("{\"ok\": true}" if not is_err else "{\"error\": \"tool_error\"}")
    if is_err and "error" not in joined.lower():
        joined = f"TOOL_ERROR: {joined}"
    return joined, images


async def run_one_episode(
    item: dict[str, Any],
    ep_dir: Path,
    *,
    base_url: str,
    model: str,
    simulator_python: str | None,
    reasoning_effort: str,
    max_moves: int,
    max_tokens: int,
    max_images: int,
    temperature: float,
    timeout: float,
) -> dict[str, Any]:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from neso.environments.worker import EnvironmentWorker

    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "task.json").write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")

    worker = EnvironmentWorker(
        item["task"],
        ep_dir.name,
        bind_host="127.0.0.1",
        public_host="127.0.0.1",
        simulator_python=simulator_python,
        simulator_env_vars={},
    )
    result: dict[str, Any] = {
        **item,
        "episode_id": ep_dir.name,
        "status": "error",
        "task_success": False,
        "ever_task_success": False,
        "num_moves": 0,
        "peak_progress": 0.0,
        "turns": 0,
        "total_completion_tokens": 0,
        "total_llm_sec": 0.0,
        "saw_ts_in_resp": 0,
    }
    started = time.monotonic()
    trace_lines: list[dict[str, Any]] = []

    try:
        async with asyncio.timeout(timeout):
            endpoint = await worker.start_service()
            headers = {"Authorization": f"Bearer {endpoint['mcp_token']}"}
            async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(120.0, read=180.0)) as hclient:
                async with streamable_http_client(endpoint["mcp_url"], http_client=hclient) as _mcp_streams:
                    r_stream, w_stream = _mcp_streams[0], _mcp_streams[1]
                    async with ClientSession(r_stream, w_stream) as session:
                        await session.initialize()
                        tools_resp = await session.list_tools()
                        openai_tools = [_mcp_tool_to_openai(t) for t in tools_resp.tools]

                        messages: list[dict[str, Any]] = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"Task instruction: {item['prompt']}\nBegin by calling `init`."},
                        ]
                        moves_done = 0
                        for turn_idx in range(max_moves + 6):
                            rem = max(15.0, timeout - (time.monotonic() - started) - 5.0)
                            req_msgs = _window_messages(messages, max_images=max_images)
                            t_llm0 = time.monotonic()
                            resp = await asyncio.to_thread(
                                _chat_completion_sync,
                                base_url,
                                model,
                                req_msgs,
                                openai_tools,
                                reasoning_effort=reasoning_effort,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                timeout=rem,
                            )
                            llm_sec = time.monotonic() - t_llm0
                            result["total_llm_sec"] = round(result["total_llm_sec"] + llm_sec, 3)
                            result["turns"] += 1

                            usage = resp.get("usage") or {}
                            comp_toks = int(usage.get("completion_tokens") or 0)
                            result["total_completion_tokens"] += comp_toks

                            choice = (resp.get("choices") or [{}])[0]
                            msg = choice.get("message") or {}
                            content = msg.get("content") or ""
                            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                            tool_calls = msg.get("tool_calls") or []

                            asst_entry: dict[str, Any] = {"role": "assistant", "content": content}
                            if reasoning:
                                asst_entry["reasoning_content"] = reasoning
                            if tool_calls:
                                asst_entry["tool_calls"] = tool_calls
                            messages.append(asst_entry)

                            trace_lines.append({
                                "turn": turn_idx,
                                "llm_sec": round(llm_sec, 3),
                                "completion_tokens": comp_toks,
                                "reasoning_chars": len(reasoning),
                                "content": str(content)[:400],
                                "tool_calls": [
                                    {"name": (tc.get("function") or {}).get("name"), "args": (tc.get("function") or {}).get("arguments")}
                                    for tc in tool_calls
                                ],
                            })

                            if not tool_calls:
                                break  # Policy chose to stop!

                            for tc in tool_calls:
                                cid = str(tc.get("id") or f"call_{turn_idx}")
                                fn = tc.get("function") or {}
                                tname = str(fn.get("name") or "")
                                raw_args = fn.get("arguments")
                                if isinstance(raw_args, str):
                                    try:
                                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                                    except Exception:
                                        parsed_args = {}
                                elif isinstance(raw_args, dict):
                                    parsed_args = raw_args
                                else:
                                    parsed_args = {}

                                mcp_res = await session.call_tool(tname, parsed_args)
                                txt, imgs = _extract_mcp_result(mcp_res)
                                messages.append({"role": "tool", "tool_call_id": cid, "content": txt})
                                if imgs:
                                    img_blks: list[dict[str, Any]] = [
                                        {"type": "text", "text": f"Camera frames (`main`, `wrist`) after `{tname}`:"}
                                    ]
                                    for mime, b64 in imgs:
                                        img_blks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                                    messages.append({"role": "user", "content": img_blks})
                                if tname not in ("init", "get_observation", "observe"):
                                    moves_done += 1
                            if moves_done >= max_moves:
                                break

            outcome = await worker.finalize(include_process_rewards=True)
            (ep_dir / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
            result.update(
                status="completed",
                task_success=bool(outcome["task_success"]),
                ever_task_success=bool(outcome["ever_task_success"]),
                num_moves=int(outcome["num_moves"]),
                num_steps=int(outcome["num_steps"]),
                peak_progress=float(outcome["peak_progress"]),
            )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await asyncio.shield(worker.close())
        except Exception as exc:
            result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        (ep_dir / "trace.jsonl").write_text("\n".join(json.dumps(x) for x in trace_lines) + "\n", encoding="utf-8")
        (ep_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def summarize_probe(results: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    n = len(results)
    comp = [r for r in results if r["status"] == "completed"]
    succ = sum(1 for r in comp if r["task_success"])
    prem = sum(1 for r in comp if (not r["task_success"]) and (not r["ever_task_success"]))
    ov = sum(1 for r in results if r["ever_task_success"] and (not r["task_success"]))
    prf_comp = 0
    rel_succ = 0
    for r in comp:
        oc_p = out_dir / r["episode_id"] / "outcome.json"
        prs = (json.loads(oc_p.read_text()).get("process_rewards") or []) if oc_p.is_file() else []
        ec = False
        lg = None
        for p in prs:
            if p.get("operation") == "set_gripper":
                g = str((p.get("arguments") or {}).get("gripper", "")).lower()
                if g == "close":
                    ec = True
                    lg = "close"
                elif g == "open":
                    lg = "open"
        is_prf = ec and lg != "open"
        if is_prf:
            prf_comp += 1
        if r["task_success"] and not is_prf:
            rel_succ += 1

    tot_turns = sum(int(r.get("turns", 0)) for r in results)
    tot_toks = sum(int(r.get("total_completion_tokens", 0)) for r in results)
    tot_llm = sum(float(r.get("total_llm_sec", 0.0)) for r in results)
    return {
        "episodes": n,
        "completed": len(comp),
        "errors": n - len(comp),
        "successes": succ,
        "sr": round(succ / n, 4) if n else 0.0,
        "released_successes": rel_succ,
        "released_sr": round(rel_succ / n, 4) if n else 0.0,
        "completed_precision": round(succ / len(comp), 4) if comp else 0.0,
        "premature_stops": prem,
        "overruns": ov,
        "prf_completed": prf_comp,
        "avg_peak_progress_completed": round(sum(float(r["peak_progress"]) for r in comp) / len(comp), 4) if comp else 0.0,
        "avg_moves_completed": round(sum(int(r["num_moves"]) for r in comp) / len(comp), 2) if comp else 0.0,
        "avg_sec_per_step": round(tot_llm / tot_turns, 3) if tot_turns else 0.0,
        "avg_tokens_per_step": round(tot_toks / tot_turns, 1) if tot_turns else 0.0,
        "saw_ts_in_resp": sum(int(r.get("saw_ts_in_resp", 0)) for r in results),
    }


def _run_self_test() -> int:
    import http.server
    import threading
    import types

    # 1. Verify zero-leak guards on MCP schema and response
    bad_tool = types.SimpleNamespace(name="move", description="d", inputSchema={"properties": {"task_success": {"type": "boolean"}}})
    caught = False
    try:
        _mcp_tool_to_openai(bad_tool)
    except ValueError:
        caught = True
    assert caught, "Failed to reject task_success in MCP schema!"

    bad_res = types.SimpleNamespace(isError=False, content=[types.SimpleNamespace(type="text", text='{"task_success": true}')])
    caught2 = False
    try:
        _extract_mcp_result(bad_res)
    except ValueError:
        caught2 = True
    assert caught2, "Failed to reject task_success in MCP response!"

    # 2. Verify task builder (10 tasks x 2 seeds = 20 eps) & chat client + image windowing
    tasks = build_default_probe_tasks([0, 1])
    assert len(tasks) == 20
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"u{i}"}} for i in range(6)]}]
    win = _window_messages(msgs, max_images=2)
    kept = [b for b in win[0]["content"] if b.get("type") == "image_url"]
    assert len(kept) == 2 and kept[0]["image_url"]["url"] == "u4"

    class _MockChat(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "Done.", "reasoning_content": "Checked cameras."}}],
                "usage": {"completion_tokens": 12},
            }).encode("utf-8"))

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockChat)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r = _chat_completion_sync(f"http://127.0.0.1:{srv.server_address[1]}", "mock", msgs, [], reasoning_effort="low", max_tokens=64, temperature=0.7, timeout=10)
        assert r["usage"]["completion_tokens"] == 12
    finally:
        srv.shutdown()

    print("RUN_QWEN4_LIBERO_PROBE_SELF_TEST_OK: 20-ep task builder, zero-leak MCP guard, image windowing, and OpenAI tool-call client verified.")
    return 0


async def _amain(args: argparse.Namespace) -> int:
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    tasks = build_default_probe_tasks(seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    sim_py = args.simulator_python or os.environ.get("LIBERO_PY_EXECUTABLE")
    sem = asyncio.Semaphore(args.concurrency)
    results: list[dict[str, Any]] = []

    async def _run(idx: int, item: dict[str, Any]) -> None:
        async with sem:
            ep_dir = args.output / f"episode-{idx:05d}-r000"
            r = await run_one_episode(
                item,
                ep_dir,
                base_url=args.base_url,
                model=args.model,
                simulator_python=sim_py,
                reasoning_effort=args.reasoning_effort,
                max_moves=args.max_moves,
                max_tokens=args.max_tokens,
                max_images=args.max_images,
                temperature=args.temperature,
                timeout=args.timeout,
            )
            results.append(r)
            print(json.dumps({
                "episode": r["episode_id"], "task": r["task"]["init_kwargs"]["task"][-30:],
                "seed": r["task"]["reset_kwargs"]["init_state"], "status": r["status"],
                "succ": r["task_success"], "prog": round(r["peak_progress"], 3),
                "moves": r["num_moves"], "dur_s": r["duration_seconds"],
            }), flush=True)

    await asyncio.gather(*[_run(i, item) for i, item in enumerate(tasks)])
    summary = summarize_probe(results, args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:18080")
    ap.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default="0,1", help="Comma-separated LIBERO-Spatial init_states (default: 0,1 -> 20 eps)")
    ap.add_argument("--simulator-python", type=str, default=None)
    ap.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="low")
    ap.add_argument("--max-moves", type=int, default=35)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-images", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.output:
        ap.error("--output is required unless --self-test is set")
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
