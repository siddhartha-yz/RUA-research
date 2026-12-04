#!/usr/bin/env python3
"""Decoupled `Neso-4B` + Dedicated 4B VDV Test-Time Verification Gate Orchestrator.

Runs oracle-masked `Neso-masked` rollouts with a strictly zero-privileged-state
Visual Done-is-Done Post-Condition Gate (`VDV`):
  1. Runs `codex exec` normally against the live isolated MuJoCo MCP server.
  2. When the policy stops cleanly (exit code 0), extracts strictly non-privileged
     (I_0 initial agentview, I_t current agentview, W_t current wristview,
      proprioceptive gripper opening & EEF pose, recent actions) from `codex.jsonl`
     and queries the Dedicated Calibrated 4B VDV (via local SGLang OpenAI endpoint
     with calibrated temperature `T` & threshold `tau_stop`).
  3. Accepts stop iff `calibrated_done_prob >= tau_stop` AND `gripper_released == True`
     (combining VDV visual check + measured proprioceptive gripper width >= 0.05m)
     AND `no_collateral == True` (or `retry >= max_gate_retries` / low remaining budget).
  4. On reject, resumes the EXACT SAME live Codex session & live MuJoCo MCP episode
     via `codex exec resume <thread_id|--last>` with a concise non-oracle visual critique.
  5. Writes `gate_telemetry.json` per episode and computes post-hoc stratified headline
     metrics across:
       - Full `init 0..9` (100 eps)
       - Strictly Held-Out `init 6..9` (40 eps, 100% unseen by `vdv_id`)
       - Strictly Held-Out OOD 2-tasks (`next_to_the_cookie_box`, `next_to_the_plate`, 20 eps)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from build_vdv_eval_bench import (  # noqa: E402
    NON_ACTION_TOOLS,
    OOD_HOLDOUT_SHORT_TASKS,
    _parse_codex_calls,
    assert_zero_privileged_prompt_inputs,
    find_privileged_leaks,
    short_task_name,
    verify_png_bytes,
)
from visual_verifier import (  # noqa: E402
    MockVDVBackend,
    OpenAIVDVBackend,
    _sanitize_critique,
    normalize_prompt_inputs,
)


def extract_codex_thread_id(codex_jsonl: Path) -> str | None:
    """Extract Codex session thread_id from `thread.started` JSONL event for `codex exec resume`."""
    if not codex_jsonl.is_file():
        return None
    with codex_jsonl.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("type") == "thread.started" and ev.get("thread_id"):
                return str(ev["thread_id"])
            if ev.get("thread_id"):
                return str(ev["thread_id"])
    return None


def extract_live_non_privileged_state(
    codex_jsonl: Path,
    instruction: str,
    tmp_frame_dir: Path,
) -> tuple[dict[str, Any], int]:
    """Parse strictly non-privileged (I_0, I_t, W_t, proprio, recent_actions) from live codex.jsonl."""
    calls, _final_msg = _parse_codex_calls(codex_jsonl)
    init_call = next((c for c in calls if c["tool"] == "init" and not c["is_error"]), None)
    if init_call is None and calls:
        init_call = calls[0]
    obs_calls = [c for c in calls if not c["is_error"] and (c["main_b64"] or c["wrist_b64"])]
    curr_call = obs_calls[-1] if obs_calls else init_call
    action_calls = [c for c in calls if not c["is_error"] and c["tool"] not in NON_ACTION_TOOLS]

    tmp_frame_dir.mkdir(parents=True, exist_ok=True)

    def _dump(prefix: str, call: dict[str, Any] | None) -> dict[str, str]:
        if call is None:
            return {}
        out: dict[str, str] = {}
        for view, key in (("main", "main_b64"), ("wrist", "wrist_b64")):
            b64 = call.get(key)
            if b64:
                raw = base64.b64decode(b64)
                verify_png_bytes(raw)
                p = tmp_frame_dir / f"{prefix}_{view}.png"
                p.write_bytes(raw)
                out[view] = str(p.resolve())
        return out

    init_imgs = _dump("init", init_call)
    curr_imgs = _dump("curr", curr_call)
    recent_actions = [{"tool": c["tool"], "arguments": c["arguments"]} for c in action_calls[-5:]]

    prompt_inputs = normalize_prompt_inputs({
        "instruction": instruction,
        "init_images": init_imgs,
        "curr_images": curr_imgs,
        "init_proprio": init_call["proprio"] if init_call else None,
        "curr_proprio": curr_call["proprio"] if curr_call else None,
        "num_moves": len(action_calls),
        "recent_actions": recent_actions,
    })
    assert_zero_privileged_prompt_inputs(prompt_inputs, context="run_vdv_gate_eval.live_state")
    return prompt_inputs, len(action_calls)


def evaluate_gate_decision(
    prompt_inputs: dict[str, Any],
    *,
    backend: MockVDVBackend | OpenAIVDVBackend,
    tau_stop: float,
    require_release: bool,
    gripper_open_threshold_m: float,
    retry_idx: int,
    max_gate_retries: int,
) -> dict[str, Any]:
    """Run strictly zero-privileged VDV gate check and build concise non-oracle critique if rejected."""
    t0 = time.monotonic()
    verdict = backend.predict(prompt_inputs)
    latency = round(time.monotonic() - t0, 3)

    curr_p = prompt_inputs.get("curr_proprio") or {}
    g_m = curr_p.get("gripper")
    proprio_released = (float(g_m) >= gripper_open_threshold_m) if isinstance(g_m, (int, float)) else True
    vdv_released = bool(verdict.get("gripper_released", True))
    effective_released = vdv_released and proprio_released

    prob_ok = float(verdict["done_prob"]) >= float(tau_stop)
    rel_ok = (not require_release) or effective_released
    col_ok = bool(verdict.get("no_collateral", True))
    passed = prob_ok and rel_ok and col_ok

    if passed:
        accept_stop = True
        forced = False
        reason = "verified_complete"
        retry_prompt = ""
    elif retry_idx >= max_gate_retries:
        accept_stop = True
        forced = True
        reason = "max_gate_retries_reached"
        retry_prompt = ""
    else:
        accept_stop = False
        forced = False
        reasons = []
        if not prob_ok:
            reasons.append(f"done_prob={verdict['done_prob']:.3f}<{tau_stop:.2f}")
        if not rel_ok:
            reasons.append(
                f"gripper_unreleased(vdv={vdv_released},proprio_m={g_m})"
            )
        if not col_ok:
            reasons.append("collateral_disturbance")
        reason = ",".join(reasons)
        critique = _sanitize_critique(verdict.get("critique", ""))
        retry_prompt = (
            f"Visual verification failed: {critique} "
            "Ensure the target bowl rests firmly on the plate and the gripper is opened and lifted clear before stopping."
        )
        assert_zero_privileged_prompt_inputs({"retry_prompt": retry_prompt}, context="vdv_gate.retry_prompt")

    return {
        "retry_idx": retry_idx,
        "accept_stop": accept_stop,
        "forced_accept": forced,
        "reason": reason,
        "done_prob": float(verdict["done_prob"]),
        "tau_stop": float(tau_stop),
        "vdv_gripper_released": vdv_released,
        "proprio_gripper_m": g_m,
        "proprio_released": proprio_released,
        "no_collateral": col_ok,
        "critique": _sanitize_critique(verdict.get("critique", "")),
        "retry_prompt": retry_prompt,
        "latency_sec": latency,
        "verdict": verdict,
    }


def _make_gated_harness_class():
    """Lazily create GatedRobotCodexHarness subclassing Neso's RobotCodexHarness."""
    from neso.agent.harness.codex import RobotCodexHarness, stop_process

    class GatedRobotCodexHarness(RobotCodexHarness):
        def __init__(
            self,
            *args,
            vdv_backend: MockVDVBackend | OpenAIVDVBackend,
            tau_stop: float = 0.55,
            require_release: bool = True,
            gripper_open_threshold_m: float = 0.05,
            max_gate_retries: int = 2,
            min_retry_budget_sec: float = 40.0,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)
            self.vdv_backend = vdv_backend
            self.tau_stop = tau_stop
            self.require_release = require_release
            self.gripper_open_threshold_m = gripper_open_threshold_m
            self.max_gate_retries = max_gate_retries
            self.min_retry_budget_sec = min_retry_budget_sec

        async def _exec_codex_once(self, argv, *, cwd, env, stdout_path: Path, stderr_path: Path,
                                   append: bool, timeout: float, stop_event=None) -> int | None:
            mode = "ab" if append else "wb"
            with stdout_path.open(mode) as stdout, stderr_path.open(mode) as stderr:
                process = await asyncio.create_subprocess_exec(
                    *argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, start_new_session=True
                )
                try:
                    if stop_event is not None:
                        exited = asyncio.create_task(process.wait())
                        stopped = asyncio.create_task(stop_event.wait())
                        try:
                            done, _ = await asyncio.wait(
                                (exited, stopped), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                            )
                            if exited in done:
                                return exited.result()
                            if stopped in done:
                                return None
                            raise TimeoutError("Codex episode timed out")
                        finally:
                            exited.cancel()
                            stopped.cancel()
                            await asyncio.gather(exited, stopped, return_exceptions=True)
                    return await asyncio.wait_for(process.wait(), timeout)
                finally:
                    await stop_process(process)

        async def run(self, directory, endpoint, prompt, *, pipeline="raw", timeout=None,
                      robodojo_evaluation=False, stop_event=None):
            if timeout is None and not robodojo_evaluation:
                timeout = 1800
            directory = Path(directory)
            started = time.monotonic()
            gate_tmp = directory / ".gate_frames"
            telemetry: dict[str, Any] = {
                "initial_stop_num_moves": 0,
                "retries_used": 0,
                "max_gate_retries": self.max_gate_retries,
                "tau_stop": self.tau_stop,
                "require_release": self.require_release,
                "gate_decisions": [],
                "resume_errors": [],
                "privileged_leak_count": 0,
            }
            try:
                async with self.adapter_session() as sid:
                    home, workdir, env = await self.prepare(
                        directory, endpoint, pipeline=pipeline, instruction=prompt,
                        adapter_session=sid, robodojo_evaluation=robodojo_evaluation,
                    )
                    stdout_path = directory / "codex.jsonl"
                    stderr_path = directory / "codex.stderr.log"

                    # 1. Initial Codex rollout
                    launch = [self.codex, "exec", "--skip-git-repo-check", "--json", prompt]
                    if robodojo_evaluation:
                        launch.extend(["--disable", "shell_tool"])
                    rc = await self._exec_codex_once(
                        launch, cwd=workdir, env=env, stdout_path=stdout_path, stderr_path=stderr_path,
                        append=False, timeout=timeout, stop_event=stop_event,
                    )
                    if rc != 0:
                        return rc

                    # 2. Test-Time Visual Done-is-Done Verification Gate Loop
                    thread_id = extract_codex_thread_id(stdout_path)
                    for retry_idx in range(self.max_gate_retries + 1):
                        pin, n_moves = await asyncio.to_thread(
                            extract_live_non_privileged_state, stdout_path, prompt, gate_tmp
                        )
                        if retry_idx == 0:
                            telemetry["initial_stop_num_moves"] = n_moves

                        remaining = timeout - (time.monotonic() - started)
                        decision = await asyncio.to_thread(
                            evaluate_gate_decision,
                            pin,
                            backend=self.vdv_backend,
                            tau_stop=self.tau_stop,
                            require_release=self.require_release,
                            gripper_open_threshold_m=self.gripper_open_threshold_m,
                            retry_idx=retry_idx,
                            max_gate_retries=self.max_gate_retries,
                        )
                        telemetry["gate_decisions"].append(decision)
                        if decision["accept_stop"]:
                            break
                        if remaining < self.min_retry_budget_sec:
                            decision["budget_stopped"] = True
                            break

                        # Resume EXACT same live Codex session & live MuJoCo MCP episode!
                        resume_argv = [self.codex, "exec", "resume"]
                        if thread_id:
                            resume_argv.append(thread_id)
                        else:
                            resume_argv.append("--last")
                        resume_argv.extend(["--skip-git-repo-check", "--json", decision["retry_prompt"]])
                        if robodojo_evaluation:
                            resume_argv.extend(["--disable", "shell_tool"])

                        telemetry["retries_used"] += 1
                        try:
                            retry_rc = await self._exec_codex_once(
                                resume_argv, cwd=workdir, env=env, stdout_path=stdout_path, stderr_path=stderr_path,
                                append=True, timeout=max(20.0, remaining - 5.0), stop_event=stop_event,
                            )
                            if retry_rc != 0:
                                telemetry["resume_errors"].append(f"retry {retry_idx} exit={retry_rc}")
                                break
                        except TimeoutError:
                            telemetry["resume_errors"].append(f"retry {retry_idx} timed out; keeping live episode state")
                            break
                        except Exception as exc:
                            telemetry["resume_errors"].append(f"retry {retry_idx} {type(exc).__name__}: {exc}")
                            break
                    return 0
            finally:
                (directory / "gate_telemetry.json").write_text(
                    json.dumps(telemetry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                if gate_tmp.exists():
                    shutil.rmtree(gate_tmp, ignore_errors=True)
                home = directory / "codex-home"
                if home.exists():
                    shutil.rmtree(home, ignore_errors=True)

    return GatedRobotCodexHarness


# ---------------------------------------------------------------------------
# Post-Hoc Stratified Gate Analysis (Full 0..9 / Held-Out 6..9 / Held-Out OOD)
# ---------------------------------------------------------------------------

def _summarize_subset(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"episodes": 0}
    comp = [r for r in records if r["status"] == "completed"]
    init_succ = sum(1 for r in records if r["initial_stop_true_success"])
    final_succ = sum(1 for r in records if r["final_true_success"])
    rescues = sum(1 for r in records if (not r["initial_stop_true_success"]) and r["final_true_success"])
    damages = sum(1 for r in records if r["initial_stop_true_success"] and (not r["final_true_success"]))
    triggered = sum(1 for r in records if r["retries_used"] > 0)
    prf_final = sum(1 for r in comp if r["pre_release_freeze_final"])
    return {
        "episodes": n,
        "completed": len(comp),
        "errors": n - len(comp),
        "initial_stop_successes": init_succ,
        "initial_stop_sr": round(init_succ / n, 4),
        "final_successes": final_succ,
        "final_sr": round(final_succ / n, 4),
        "delta_sr_pp": round(100.0 * (final_succ - init_succ) / n, 2),
        "gate_triggered_episodes": triggered,
        "total_retries": sum(r["retries_used"] for r in records),
        "gate_rescues": rescues,
        "gate_false_reject_damages": damages,
        "net_gate_gain": rescues - damages,
        "final_pre_release_freeze_completed": prf_final,
    }


def analyze_gate_run(roots: list[Path]) -> dict[str, Any]:
    """Post-hoc audit of VDV-gated rollouts with exact stratified held-out splits."""
    ep_dirs: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if (root / "result.json").is_file():
            r = root.resolve()
            if r not in seen:
                seen.add(r)
                ep_dirs.append(r)
        else:
            for rp in sorted(root.rglob("result.json")):
                d = rp.parent.resolve()
                if d not in seen:
                    seen.add(d)
                    ep_dirs.append(d)

    records: list[dict[str, Any]] = []
    privileged_leaks = 0
    for ep_d in ep_dirs:
        res = json.loads((ep_d / "result.json").read_text(encoding="utf-8"))
        oc = json.loads((ep_d / "outcome.json").read_text(encoding="utf-8")) if (ep_d / "outcome.json").is_file() else {}
        gt_path = ep_d / "gate_telemetry.json"
        g_tel = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.is_file() else {}
        privileged_leaks += int(g_tel.get("privileged_leak_count", 0))

        task_info = res.get("task") or {}
        tname = str((task_info.get("init_kwargs") or {}).get("task") or "unknown")
        stask = short_task_name(tname)
        init_s = int((task_info.get("reset_kwargs") or {}).get("init_state", 0))
        status = str(res.get("status") or "error")
        final_succ = bool(status == "completed" and res.get("task_success", False))

        prs = oc.get("process_rewards") or []
        init_moves = int(g_tel.get("initial_stop_num_moves", 0) or 0)
        if status == "completed" and init_moves > 0 and prs:
            idx = min(init_moves, len(prs)) - 1
            init_succ = bool(prs[idx].get("task_success", False))
        elif status == "completed" and int(g_tel.get("retries_used", 0)) == 0:
            init_succ = final_succ
        else:
            init_succ = False

        # Detect final pre-release freeze
        ever_closed = False
        last_g = None
        for p in prs:
            if p.get("operation") == "set_gripper":
                g = str((p.get("arguments") or {}).get("gripper", "")).lower()
                if g == "close":
                    ever_closed = True
                    last_g = "close"
                elif g == "open":
                    last_g = "open"
        prf_final = bool(ever_closed and last_g != "open")

        records.append({
            "episode_dir": str(ep_d),
            "short_task_name": stask,
            "init_state": init_s,
            "status": status,
            "initial_stop_true_success": init_succ,
            "final_true_success": final_succ,
            "retries_used": int(g_tel.get("retries_used", 0) or 0),
            "pre_release_freeze_final": prf_final,
            "resume_errors": g_tel.get("resume_errors") or [],
        })

    return {
        "roots": [str(p.resolve()) for p in roots],
        "privileged_leak_count": privileged_leaks,
        "full_init_0_9": _summarize_subset(records),
        "heldout_init_6_9": _summarize_subset([r for r in records if 6 <= r["init_state"] <= 9]),
        "heldout_ood_2tasks": _summarize_subset([r for r in records if r["short_task_name"] in OOD_HOLDOUT_SHORT_TASKS]),
        "in_task_train_cal_0_5": _summarize_subset([r for r in records if 0 <= r["init_state"] <= 5]),
    }


async def run_live_gated_eval(args: argparse.Namespace) -> int:
    import importlib.metadata
    import hashlib
    from neso.agent.harness.codex import command
    from neso.rollout.evaluate import evaluate_episode, load_tasks, summarize, write_json

    logit_t = args.logit_temperature
    tau_stop = args.tau_stop
    if args.calibration_json and args.calibration_json.is_file():
        cal = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        if logit_t is None:
            logit_t = float(cal.get("best_T", 1.0))
        if tau_stop is None:
            tau_stop = float(cal.get("best_tau_stop", 0.55))
    logit_t = 1.0 if logit_t is None else float(logit_t)
    tau_stop = 0.55 if tau_stop is None else float(tau_stop)

    if args.vdv_backend == "mock":
        vdv_backend: MockVDVBackend | OpenAIVDVBackend = MockVDVBackend()
    else:
        if not args.vdv_url or not args.vdv_model:
            raise SystemExit("--vdv-url and --vdv-model are required for --vdv-backend openai")
        vdv_backend = OpenAIVDVBackend(
            base_url=args.vdv_url,
            model=args.vdv_model,
            api_key=args.vdv_api_key,
            temperature=0.0,
            max_tokens=384,
            timeout=60.0,
            use_logprob_calibration=args.use_logprob_calibration,
            logit_temperature=logit_t,
        )

    GatedHarness = _make_gated_harness_class()
    tasks = load_tasks(args.tasks, args.pipeline)
    harness = GatedHarness(
        codex=args.codex,
        model=args.model,
        adapter_url=args.adapter_url,
        auth_file=args.auth_file,
        context_length=args.context_length,
        tool_timeout=args.tool_timeout,
        reasoning_effort=args.reasoning_effort,
        vdv_backend=vdv_backend,
        tau_stop=tau_stop,
        require_release=args.require_release,
        gripper_open_threshold_m=args.gripper_open_threshold,
        max_gate_retries=args.max_gate_retries,
    )

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in ("mcp", "numpy", "scipy", "Pillow")}
    codex_version = await command([harness.codex, "--version"], cwd=output, env=os.environ)
    write_json(output / "manifest.json", {
        "schema": "neso-vdv-gated-evaluation-v1",
        "dataset_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        "codex_version": codex_version.strip(),
        "packages": versions,
        "model": args.model,
        "adapter_url": args.adapter_url,
        "vdv_backend": args.vdv_backend,
        "vdv_model": args.vdv_model,
        "vdv_url": args.vdv_url,
        "logit_temperature": logit_t,
        "tau_stop": tau_stop,
        "require_release": args.require_release,
        "max_gate_retries": args.max_gate_retries,
        "concurrency": args.concurrency,
        "timeout": args.timeout,
    })

    semaphore, results = asyncio.Semaphore(args.concurrency), []

    async def one(index: int, repeat: int, item: dict[str, Any]) -> None:
        async with semaphore:
            interpreter = args.simulator_python or os.environ.get(f'{item["task"]["environment"].upper()}_PY_EXECUTABLE')
            result = await evaluate_episode(
                item, output / f"episode-{index:05d}-r{repeat:03d}", harness,
                simulator_python=interpreter, timeout=args.timeout,
            )
            results.append(result)
            with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            write_json(output / "summary.json", summarize(results))
            print(json.dumps({"episode": result["episode_id"], "status": result["status"],
                              "task_success": result["task_success"]}), flush=True)

    async with asyncio.TaskGroup() as group:
        for index, item in enumerate(tasks):
            for repeat in range(args.repeat):
                group.create_task(one(index, repeat, item))

    gate_summary = analyze_gate_run([output])
    write_json(output / "gate_summary.json", gate_summary)
    print(json.dumps(gate_summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    import build_vdv_eval_bench as bench_mod

    with tempfile.TemporaryDirectory(prefix="vdv_gate_test_") as td:
        root = Path(td)
        # 1. Test thread_id extraction + live non-privileged state extraction + gate decision
        ep1 = root / "shard-0/episode-00000-r000"
        bench_mod._write_synthetic_episode(
            ep1,
            ep_id="episode-00000-r000",
            task_name="pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
            init_state=7,  # Held-out init 6..9 AND OOD task!
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.50),
                ("set_gripper", {"gripper": "close"}, 0.024, False, 0.85),  # initial stop (unreleased fail)
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),     # rescued after gate retry!
            ],
            final_msg="Done.",
        )
        # Prepend thread.started event to codex.jsonl
        orig = (ep1 / "codex.jsonl").read_text(encoding="utf-8")
        (ep1 / "codex.jsonl").write_text(
            json.dumps({"type": "thread.started", "thread_id": "019a-fake-thread-uuid"}) + "\n" + orig,
            encoding="utf-8",
        )
        assert extract_codex_thread_id(ep1 / "codex.jsonl") == "019a-fake-thread-uuid"

        pin, n_moves = extract_live_non_privileged_state(
            ep1 / "codex.jsonl",
            "pick up the black bowl next to the cookie box and place it on the plate",
            root / "tmp_frames",
        )
        assert n_moves == 3 and not find_privileged_leaks(pin)

        # Gate decision on closed gripper (rejects & returns non-oracle critique)
        pin_closed = dict(pin)
        pin_closed["curr_proprio"] = {"eef_position": [0.5, 0.0, 0.1], "gripper": 0.024, "gripper_open_ratio": 0.30}
        dec_rej = evaluate_gate_decision(
            pin_closed, backend=MockVDVBackend(), tau_stop=0.60, require_release=True,
            gripper_open_threshold_m=0.05, retry_idx=0, max_gate_retries=2,
        )
        assert dec_rej["accept_stop"] is False and "gripper_unreleased" in dec_rej["reason"]
        assert not find_privileged_leaks(dec_rej["retry_prompt"])

        # Write gate_telemetry for ep1 (rescued: initial move 2 was False -> final move 3 is True!)
        (ep1 / "gate_telemetry.json").write_text(json.dumps({
            "initial_stop_num_moves": 2, "retries_used": 1, "privileged_leak_count": 0, "gate_decisions": [dec_rej],
        }))

        # 2. Ep2: held-out init 6..9 ID task, false-reject damage (initial True -> final False)
        ep2 = root / "shard-1/episode-00001-r000"
        bench_mod._write_synthetic_episode(
            ep2,
            ep_id="episode-00001-r000",
            task_name="pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            init_state=8,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, True, 1.0),
                ("move_by", {"eef_position_delta": [0.2, 0.0, 0.1]}, 0.079, False, 0.80),
            ],
            final_msg="Done.",
        )
        (ep2 / "gate_telemetry.json").write_text(json.dumps({
            "initial_stop_num_moves": 1, "retries_used": 1, "privileged_leak_count": 0, "gate_decisions": [],
        }))

        # 3. Ep3: init_state 2 (in_task_train_cal_0_5), clean accept (initial True -> final True)
        ep3 = root / "shard-2/episode-00002-r000"
        bench_mod._write_synthetic_episode(
            ep3,
            ep_id="episode-00002-r000",
            task_name="pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
            init_state=2,
            status="completed",
            step_specs=[
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),
            ],
            final_msg="Done.",
        )
        (ep3 / "gate_telemetry.json").write_text(json.dumps({
            "initial_stop_num_moves": 1, "retries_used": 0, "privileged_leak_count": 0, "gate_decisions": [],
        }))

        summary = analyze_gate_run([root])
        assert summary["privileged_leak_count"] == 0
        assert summary["full_init_0_9"]["episodes"] == 3
        assert summary["full_init_0_9"]["gate_rescues"] == 1
        assert summary["full_init_0_9"]["gate_false_reject_damages"] == 1
        assert summary["full_init_0_9"]["net_gate_gain"] == 0
        assert summary["heldout_init_6_9"]["episodes"] == 2
        assert summary["heldout_init_6_9"]["gate_rescues"] == 1
        assert summary["heldout_ood_2tasks"]["episodes"] == 1
        assert summary["heldout_ood_2tasks"]["initial_stop_sr"] == 0.0
        assert summary["heldout_ood_2tasks"]["final_sr"] == 1.0
        assert summary["in_task_train_cal_0_5"]["episodes"] == 1

    print("RUN_VDV_GATE_EVAL_SELF_TEST_OK: thread_id resume, non-privileged state/critique, rescue/damage telemetry, and 3-split stratification verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--analyze-only", nargs="+", type=Path, default=None, help="Post-hoc analyze completed gated run dir(s)")
    ap.add_argument("--analysis-out", type=Path, default=None, help="Optional JSON output path for --analyze-only")

    ap.add_argument("--tasks", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--adapter-url", type=str, default=None)
    ap.add_argument("--model", type=str, default="Neso")
    ap.add_argument("--reasoning-effort", type=str, default="medium")
    ap.add_argument("--codex", type=str, default="codex")
    ap.add_argument("--auth-file", type=Path, default=None)
    ap.add_argument("--simulator-python", type=str, default=None)
    ap.add_argument("--pipeline", choices=("raw", "triangulation", "rgbd-grounding"), default="raw")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--tool-timeout", type=float, default=300)
    ap.add_argument("--context-length", type=int, default=65536)

    ap.add_argument("--vdv-backend", choices=("openai", "mock"), default="openai")
    ap.add_argument("--vdv-url", type=str, default=None, help="Local SGLang OpenAI base URL serving Dedicated 4B VDV")
    ap.add_argument("--vdv-model", type=str, default=None, help="Served VDV model name")
    ap.add_argument("--vdv-api-key", type=str, default="EMPTY")
    ap.add_argument("--calibration-json", type=Path, default=None, help="calibration.json from train_vdv_4b.py")
    ap.add_argument("--logit-temperature", type=float, default=None)
    ap.add_argument("--tau-stop", type=float, default=None)
    ap.add_argument("--use-logprob-calibration", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--require-release", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gripper-open-threshold", type=float, default=0.05)
    ap.add_argument("--max-gate-retries", type=int, default=2)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.analyze_only:
        rep = analyze_gate_run(args.analyze_only)
        if args.analysis_out:
            args.analysis_out.parent.mkdir(parents=True, exist_ok=True)
            args.analysis_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0
    if not args.tasks or not args.output:
        ap.error("--tasks and --output are required unless --self-test or --analyze-only is set")
    return asyncio.run(run_live_gated_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
