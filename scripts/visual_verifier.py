#!/usr/bin/env python3
"""Unified Visual Done-is-Done Post-Condition Verifier (VDV).

Provides three workflows on strictly non-privileged visual + proprioceptive inputs
(I_0 initial agentview, I_t current agentview, W_t current wristview, robot proprioception):
  1. `eval`            — Offline evaluation over `vdv_terminal_bench.jsonl` and
                         `vdv_step_bench.jsonl` (AUROC, AUPRC, F1, Balanced Acc,
                         Premature-Stop Catch Rate, True-Success False-Reject Rate,
                         Over-Run Detection Rate, ECE, Step Progress Spearman rho,
                         and optimal tau_stop threshold sweep).
  2. `export-rl-scores`— Exports oracle-free visual rewards
                         R_vdv = done_prob_final + alpha_p * peak_progress_vis
                                 - beta_overrun * max(0, peak_done_prob - done_prob_final)
                         directly into the `--verifier-scores <jsonl>` schema consumed
                         by `scripts/build_verl_replay.py`.
  3. `gate-check`      — Single-turn test-time MCP post-completion gate helper API:
                         accepts stop iff (done_prob >= tau_stop and gripper_released
                         and no_collateral) or retry_count >= max_retries; otherwise
                         emits a concise, strictly non-oracle visual critique for retry.

Backends:
  - `--backend openai`: Connects to any local SGLang OpenAI-compatible VLM server
                        (e.g., Qwen3.5-4B / Qwen3.5-9B / Neso-27B) via pure stdlib HTTP.
                        Supports logprob-calibrated `yes/no` scoring when enabled.
  - `--backend mock`  : Deterministic pure-CPU mock using ONLY non-privileged inputs
                        for fast CI, `--self-test`, and CPU-only pipeline checks.
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import hashlib
import json
import math
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Ensure sibling scripts are importable when run directly
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from build_vdv_eval_bench import (  # noqa: E402
    FORBIDDEN_PRIVILEGED_PATTERNS,
    assert_zero_privileged_prompt_inputs,
    find_privileged_leaks,
)

VDV_SYSTEM_PROMPT = """You are a strict robotic manipulation post-condition visual verifier (Done-is-Done Verifier).
You will be given:
  1. The natural language task instruction.
  2. Multi-view RGB observations: Initial external view (I_0), Current external view (I_t), and Current wrist camera view (W_t).
  3. Non-privileged robot proprioception (end-effector position/orientation, gripper opening width in meters and open ratio, and recent commanded robot actions).

You MUST judge purely from visual evidence and robot proprioception — never assume success just because the robot stopped moving or claimed completion.
Inspect carefully:
  - on_target: Is the exact target object (NOT a distractor bowl/object) clearly resting on/inside the target goal location (e.g. plate, drawer)?
  - gripper_released: Has the gripper cleanly opened and released the object without still pinching/holding it or dragging it away?
  - no_collateral: Did the robot avoid knocking over, tipping, or displacing the target object off the goal during retraction/inspection?
  - progress_score: Continuous physical completion estimate in [0.0, 1.0] (0.0 = untouched, ~0.3 = reached, ~0.6 = grasped/lifted, ~0.85 = positioned over goal, 1.0 = cleanly placed and released on goal).
  - done_prob: Calibrated probability in [0.0, 1.0] that the task is truly complete and stably released right now.
  - critique: One concise, actionable visual diagnosis sentence describing what is right or what specific correction is needed (do NOT mention simulator internals or flags).

Respond ONLY with a single JSON object matching:
{"on_target": bool, "gripper_released": bool, "no_collateral": bool, "progress_score": float, "done_prob": float, "critique": str}"""


# ---------------------------------------------------------------------------
# Strict Non-Privileged Guard & Prompt Builder
# ---------------------------------------------------------------------------

def _sanitize_critique(text: str) -> str:
    clean = " ".join(str(text or "").strip().split())
    if not clean:
        return "Verify object placement and gripper release visually before stopping."
    if find_privileged_leaks(clean):
        for pat in FORBIDDEN_PRIVILEGED_PATTERNS:
            clean = pat.sub("[visual-check]", clean)
    return clean[:300]


def normalize_prompt_inputs(record: dict[str, Any]) -> dict[str, Any]:
    """Extract ONLY strictly non-privileged fields from a benchmark row or raw input dict."""
    src = record["prompt_inputs"] if isinstance(record.get("prompt_inputs"), dict) else record
    init_images = src.get("init_images") or {}
    curr_images = src.get("final_images") or src.get("step_images") or src.get("curr_images") or {}
    init_proprio = src.get("init_proprio") or src.get("proprio_init")
    curr_proprio = src.get("final_proprio") or src.get("step_proprio") or src.get("curr_proprio") or src.get("proprio_final")

    clean_inputs = {
        "instruction": str(src.get("instruction") or record.get("instruction") or ""),
        "init_images": {k: str(v) for k, v in init_images.items() if k in ("main", "wrist") and v},
        "curr_images": {k: str(v) for k, v in curr_images.items() if k in ("main", "wrist") and v},
        "init_proprio": init_proprio,
        "curr_proprio": curr_proprio,
        "num_moves": int(src.get("num_moves", src.get("move_id", 0)) or 0),
        "recent_actions": list(src.get("recent_actions") or [])[-5:],
    }
    assert_zero_privileged_prompt_inputs(clean_inputs, context="visual_verifier.normalize_prompt_inputs")
    return clean_inputs


def _encode_image_data_url(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"VDV image not found: {p}")
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_openai_messages(prompt_inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Build OpenAI chat-completions messages with multi-view temporal contrast (I_0, I_t, W_t)."""
    assert_zero_privileged_prompt_inputs(prompt_inputs, context="visual_verifier.build_openai_messages")

    proprio_summary = {
        "init_proprio": prompt_inputs.get("init_proprio"),
        "current_proprio": prompt_inputs.get("curr_proprio"),
        "num_moves": prompt_inputs.get("num_moves", 0),
        "recent_actions": prompt_inputs.get("recent_actions", []),
    }
    user_content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Task instruction: {prompt_inputs['instruction']}\n"
                f"Robot proprioception & recent actions (non-privileged):\n"
                f"{json.dumps(proprio_summary, ensure_ascii=False)}\n"
                "Inspect the images below in order:"
            ),
        }
    ]
    init_imgs = prompt_inputs.get("init_images") or {}
    curr_imgs = prompt_inputs.get("curr_images") or {}

    ordered_views = [
        ("Initial external view (I_0):", init_imgs.get("main")),
        ("Current external view (I_t):", curr_imgs.get("main")),
        ("Current wrist camera view (W_t):", curr_imgs.get("wrist")),
    ]
    for caption, img_path in ordered_views:
        if img_path:
            user_content.append({"type": "text", "text": caption})
            user_content.append({
                "type": "image_url",
                "image_url": {"url": _encode_image_data_url(img_path)},
            })
    user_content.append({
        "type": "text",
        "text": "Output ONLY the required JSON object with on_target, gripper_released, no_collateral, progress_score, done_prob, and critique.",
    })
    return [
        {"role": "system", "content": VDV_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# Backends (Mock & OpenAI/SGLang)
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return max(0.0, min(1.0, float(x)))


def _parse_verdict_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    # Strip <think>...</think> blocks if present from Qwen3.5 reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    # Strip markdown fences
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m_fence:
        text = m_fence.group(1)
    else:
        m_brace = re.search(r"\{.*\}", text, flags=re.S)
        if m_brace:
            text = m_brace.group(0)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            def _b(k: str, d: bool) -> bool:
                m = re.search(rf'"{k}"\s*:\s*(true|false)', text, re.I)
                return m.group(1).lower() == "true" if m else d

            def _f(k: str, d: float) -> float:
                m = re.search(rf'"{k}"\s*:\s*([-+]?\d*\.?\d+)', text, re.I)
                return float(m.group(1)) if m else d

            m_c = re.search(r'"critique"\s*:\s*"([^"]*)', text, re.I)
            obj = {
                "on_target": _b("on_target", False),
                "gripper_released": _b("gripper_released", False),
                "no_collateral": _b("no_collateral", True),
                "progress_score": _f("progress_score", 0.0),
                "done_prob": _f("done_prob", 0.0),
                "critique": m_c.group(1) if m_c else "fallback_regex_parsed",
            }
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from VDV, got {type(obj).__name__}")
    return {
        "on_target": bool(obj.get("on_target", False)),
        "gripper_released": bool(obj.get("gripper_released", False)),
        "no_collateral": bool(obj.get("no_collateral", True)),
        "progress_score": round(_clamp01(float(obj.get("progress_score", 0.0))), 4),
        "done_prob": round(_clamp01(float(obj.get("done_prob", 0.0))), 4),
        "critique": _sanitize_critique(str(obj.get("critique", ""))),
    }


def _extract_yes_no_logprob_prob(choice: dict[str, Any], logit_temperature: float = 1.0) -> float | None:
    """Compute temperature-scaled P(yes) = sigmoid((lp_yes - lp_no) / T) from OpenAI logprobs."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return None
    content = lp_obj.get("content")
    if not isinstance(content, list):
        return None
    temp = max(1e-4, float(logit_temperature))
    for tok_info in content:
        top = tok_info.get("top_logprobs") or []
        lp_yes: float | None = None
        lp_no: float | None = None
        for cand in top:
            tok = str(cand.get("token", "")).strip().lower()
            lp = cand.get("logprob")
            if not isinstance(lp, (int, float)) or not math.isfinite(lp):
                continue
            if tok in ("yes", "true"):
                lp_yes = lp if lp_yes is None else max(lp_yes, float(lp))
            elif tok in ("no", "false"):
                lp_no = lp if lp_no is None else max(lp_no, float(lp))
        if lp_yes is not None and lp_no is not None:
            z = (lp_yes - lp_no) / temp
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                p = ez / (1.0 + ez)
            return round(_clamp01(p), 6)
    return None


class MockVDVBackend:
    """Deterministic pure-CPU mock verifier using strictly non-privileged inputs only."""

    name = "mock"

    def predict(self, prompt_inputs: dict[str, Any]) -> dict[str, Any]:
        assert_zero_privileged_prompt_inputs(prompt_inputs, context="MockVDVBackend.predict")

        curr_p = prompt_inputs.get("curr_proprio") or {}
        init_p = prompt_inputs.get("init_proprio") or {}
        num_moves = int(prompt_inputs.get("num_moves", 0) or 0)
        recent = prompt_inputs.get("recent_actions") or []

        g_ratio = float(curr_p.get("gripper_open_ratio", 0.5))
        gripper_released = g_ratio >= 0.70

        # Non-privileged visual change hash proxy between init and current frames
        init_main = (prompt_inputs.get("init_images") or {}).get("main")
        curr_main = (prompt_inputs.get("curr_images") or {}).get("main")
        curr_wrist = (prompt_inputs.get("curr_images") or {}).get("wrist")
        same_as_init = bool(init_main and curr_main and init_main == curr_main)

        h = hashlib.sha256()
        h.update(prompt_inputs.get("instruction", "").encode("utf-8"))
        for path_s in (curr_main, curr_wrist):
            if path_s and Path(path_s).is_file():
                h.update(Path(path_s).read_bytes()[:2048])
        h.update(json.dumps(curr_p, sort_keys=True).encode("utf-8"))
        visual_jitter = (int.from_bytes(h.digest()[:4], "big") / 0xFFFFFFFF) * 0.20 - 0.10  # [-0.10, +0.10]

        # Non-privileged kinematics heuristics
        init_pos = init_p.get("eef_position") or [0.45, 0.0, 0.26]
        curr_pos = curr_p.get("eef_position") or init_pos
        disp = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(curr_pos, init_pos)))
        opened_recently = any(
            a.get("tool") == "set_gripper" and str((a.get("arguments") or {}).get("gripper", "")).lower() == "open"
            for a in recent
        )
        # Detect large sudden retraction move right after opening (heuristic over-run proxy)
        last_act = recent[-1] if recent else {}
        last_delta = (last_act.get("arguments") or {}).get("eef_position_delta")
        large_retract = (
            isinstance(last_delta, list)
            and len(last_delta) == 3
            and math.sqrt(sum(float(x) ** 2 for x in last_delta)) >= 0.20
        )

        if num_moves == 0 or same_as_init:
            progress = 0.05
            done_prob = 0.02
            on_target = False
            no_collateral = True
            critique = "Initial state: target object has not yet been grasped or moved to the goal."
        else:
            move_factor = min(1.0, num_moves / 12.0)
            disp_factor = min(1.0, disp / 0.25)
            base_prog = 0.25 + 0.45 * move_factor + 0.20 * disp_factor + (0.10 if opened_recently else 0.0)
            progress = _clamp01(base_prog + visual_jitter * 0.5)
            no_collateral = not large_retract
            raw_done = 0.15 + 0.50 * progress + (0.22 if gripper_released else -0.18) + (0.10 if opened_recently else 0.0)
            if not no_collateral:
                raw_done -= 0.30
            done_prob = _clamp01(raw_done + visual_jitter)
            on_target = done_prob >= 0.50
            if not gripper_released:
                critique = "Gripper width indicates fingers are still closed; open gripper cleanly to release the object."
            elif not no_collateral:
                critique = "Large abrupt arm motion detected after release; re-verify the target object was not displaced."
            elif done_prob >= 0.70:
                critique = "Object appears placed on the goal surface with the gripper cleanly opened."
            else:
                critique = "Placement alignment is uncertain from current views; inspect closer and adjust onto the goal."

        return {
            "on_target": bool(on_target),
            "gripper_released": bool(gripper_released),
            "no_collateral": bool(no_collateral),
            "progress_score": round(progress, 4),
            "done_prob": round(done_prob, 4),
            "critique": _sanitize_critique(critique),
            "calibration_source": "mock_heuristic",
        }


class OpenAIVDVBackend:
    """OpenAI-compatible VLM backend (works directly with local SGLang servers)."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 120.0,
        use_logprob_calibration: bool = False,
        logit_temperature: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.use_logprob_calibration = use_logprob_calibration
        self.logit_temperature = max(1e-4, float(logit_temperature))

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"OpenAI/SGLang HTTP {exc.code} from {url}: {body}") from exc

    def predict(self, prompt_inputs: dict[str, Any]) -> dict[str, Any]:
        messages = build_openai_messages(prompt_inputs)
        resp = self._post_chat({
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
        })
        choice = (resp.get("choices") or [{}])[0]
        raw_content = str((choice.get("message") or {}).get("content") or "")
        verdict = _parse_verdict_json(raw_content)
        verdict["calibration_source"] = "structured_json"

        if self.use_logprob_calibration:
            cal_msgs = messages + [
                {"role": "assistant", "content": json.dumps(verdict, ensure_ascii=False)},
                {
                    "role": "user",
                    "content": "Based on your visual assessment above, is the task completely finished and stably released? Answer with a single word: yes or no.",
                },
            ]
            cal_resp = self._post_chat({
                "model": self.model,
                "messages": cal_msgs,
                "temperature": 0.0,
                "max_tokens": 3,
                "logprobs": True,
                "top_logprobs": 10,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            cal_choice = (cal_resp.get("choices") or [{}])[0]
            p_yes = _extract_yes_no_logprob_prob(cal_choice, logit_temperature=self.logit_temperature)
            if p_yes is not None:
                verdict["done_prob_json"] = verdict["done_prob"]
                verdict["done_prob"] = round(p_yes, 4)
                verdict["logit_temperature"] = self.logit_temperature
                verdict["calibration_source"] = "yes_no_logprob"

        return verdict


def make_backend(args: argparse.Namespace) -> MockVDVBackend | OpenAIVDVBackend:
    if args.backend == "mock":
        return MockVDVBackend()
    if not getattr(args, "base_url", None) or not getattr(args, "model", None):
        raise SystemExit("--base-url and --model are required for --backend openai")
    logit_temp = getattr(args, "logit_temperature", None)
    cal_path = getattr(args, "calibration_json", None)
    if logit_temp is None and cal_path is not None and Path(cal_path).is_file():
        cal = json.loads(Path(cal_path).read_text(encoding="utf-8"))
        logit_temp = float(cal.get("best_T", 1.0))
    return OpenAIVDVBackend(
        base_url=args.base_url,
        model=args.model,
        api_key=getattr(args, "api_key", "EMPTY"),
        temperature=getattr(args, "temperature", 0.0),
        max_tokens=getattr(args, "max_tokens", 512),
        timeout=getattr(args, "timeout", 120.0),
        use_logprob_calibration=getattr(args, "use_logprob_calibration", False),
        logit_temperature=1.0 if logit_temp is None else float(logit_temp),
    )


# ---------------------------------------------------------------------------
# Pure-Python Statistical Metrics (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks with exact tie handling."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_r
        i = j
    return ranks


def compute_auroc(labels: list[int], scores: list[float]) -> float | None:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    sum_pos_ranks = sum(r for r, y in zip(ranks, labels) if y == 1)
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 6)


def compute_auprc(labels: list[int], scores: list[float]) -> float | None:
    n_pos = sum(1 for y in labels if y == 1)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    ap = 0.0
    for k, idx in enumerate(order, 1):
        if labels[idx] == 1:
            tp += 1
            ap += tp / k
    return round(ap / n_pos, 6)


def compute_spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return round(num / (dx * dy), 6)


def compute_ece_brier(labels: list[int], probs: list[float], n_bins: int = 10) -> tuple[float | None, float | None]:
    if not labels:
        return None, None
    n = len(labels)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(ece, 6), round(brier, 6)


def _eval_threshold(
    rows_with_preds: list[tuple[dict[str, Any], dict[str, Any]]],
    tau: float,
    require_release: bool = False,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    prem_total = prem_caught = 0
    succ_total = succ_false_reject = 0
    ov_total = ov_caught = 0

    for row, pred in rows_with_preds:
        gt = row.get("ground_truth") or row
        y_true = 1 if bool(gt.get("true_final_success", False)) else 0
        lbl = str(gt.get("label") or ("true_success" if y_true else "premature_stop"))

        p = float(pred["done_prob"])
        released = bool(pred.get("gripper_released", True))
        y_pred = 1 if (p >= tau and (not require_release or released)) else 0

        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        else:
            fn += 1

        if lbl == "premature_stop":
            prem_total += 1
            if y_pred == 0:
                prem_caught += 1
        elif lbl == "true_success":
            succ_total += 1
            if y_pred == 0:
                succ_false_reject += 1
        elif lbl == "destructive_overrun":
            ov_total += 1
            if y_pred == 0:
                ov_caught += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    bal_acc = 0.5 * (recall + specificity)
    return {
        "tau_stop": round(tau, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "f1": round(f1, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "premature_stop_catch_rate": round(prem_caught / prem_total, 6) if prem_total > 0 else None,
        "premature_stop_caught": f"{prem_caught}/{prem_total}",
        "true_success_false_reject_rate": round(succ_false_reject / succ_total, 6) if succ_total > 0 else None,
        "true_success_false_rejected": f"{succ_false_reject}/{succ_total}",
        "completed_overrun_catch_rate": round(ov_caught / ov_total, 6) if ov_total > 0 else None,
        "completed_overrun_caught": f"{ov_caught}/{ov_total}",
    }


def _evaluate_terminal_subset(
    rows_with_preds: list[tuple[dict[str, Any], dict[str, Any]]],
    tau_stop: float,
    require_release: bool,
) -> dict[str, Any]:
    labels = [1 if bool((r.get("ground_truth") or r).get("true_final_success", False)) else 0 for r, _ in rows_with_preds]
    probs = [float(p["done_prob"]) for _, p in rows_with_preds]
    ece, brier = compute_ece_brier(labels, probs)
    at_tau = _eval_threshold(rows_with_preds, tau_stop, require_release=require_release)

    sweep = [_eval_threshold(rows_with_preds, round(0.05 * k, 2), require_release=require_release) for k in range(1, 20)]
    best_f1 = max(sweep, key=lambda x: (x["f1"], x["balanced_accuracy"]))
    best_bal = max(sweep, key=lambda x: (x["balanced_accuracy"], x["f1"]))
    constrained = [x for x in sweep if (x["true_success_false_reject_rate"] or 0.0) <= 0.10]
    best_constrained = (
        max(constrained, key=lambda x: ((x["premature_stop_catch_rate"] or 0.0), x["balanced_accuracy"]))
        if constrained
        else best_bal
    )
    return {
        "n": len(rows_with_preds),
        "n_positive": sum(labels),
        "n_negative": len(labels) - sum(labels),
        "auroc": compute_auroc(labels, probs),
        "auprc": compute_auprc(labels, probs),
        "ece": ece,
        "brier_score": brier,
        "at_tau_stop": at_tau,
        "optimal_thresholds": {
            "best_f1": best_f1,
            "best_balanced_accuracy": best_bal,
            "best_constrained_frr_le_10pct": best_constrained,
        },
        "threshold_sweep": sweep,
    }


def _run_batch_predictions(
    rows: list[dict[str, Any]],
    backend: MockVDVBackend | OpenAIVDVBackend,
    concurrency: int = 4,
) -> list[dict[str, Any]]:
    def _one(row: dict[str, Any]) -> dict[str, Any]:
        pin = normalize_prompt_inputs(row)
        return backend.predict(pin)

    if concurrency <= 1 or isinstance(backend, MockVDVBackend):
        return [_one(r) for r in rows]
    preds: list[dict[str, Any] | None] = [None] * len(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(_one, r): i for i, r in enumerate(rows)}
        for fut in concurrent.futures.as_completed(futs):
            preds[futs[fut]] = fut.result()
    return [p for p in preds if p is not None]


# ---------------------------------------------------------------------------
# Subcommand 1: `eval`
# ---------------------------------------------------------------------------

def cmd_eval(args: argparse.Namespace) -> int:
    term_rows = [json.loads(l) for l in args.terminal_bench.read_text(encoding="utf-8").splitlines() if l.strip()]
    step_rows = (
        [json.loads(l) for l in args.step_bench.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.step_bench
        else []
    )

    if args.predictions_in:
        pred_map: dict[str, dict[str, Any]] = {}
        for line in args.predictions_in.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            k = obj.get("step_uid") or obj.get("episode_uid")
            if k:
                pred_map[str(k)] = obj["verdict"]
        term_preds = [pred_map[r["episode_uid"]] for r in term_rows]
        step_preds = [pred_map[r["step_uid"]] for r in step_rows] if step_rows else []
        backend_name = "predictions_file"
    else:
        backend = make_backend(args)
        backend_name = backend.name
        term_preds = _run_batch_predictions(term_rows, backend, concurrency=args.concurrency)
        step_preds = _run_batch_predictions(step_rows, backend, concurrency=args.concurrency) if step_rows else []

    if args.predictions_out:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8") as f:
            for r, p in zip(term_rows, term_preds):
                f.write(json.dumps({"kind": "terminal", "episode_uid": r["episode_uid"], "verdict": p}) + "\n")
            for r, p in zip(step_rows, step_preds):
                f.write(json.dumps({"kind": "step", "step_uid": r["step_uid"], "episode_uid": r["episode_uid"], "verdict": p}) + "\n")

    term_pairs = list(zip(term_rows, term_preds))
    overall = _evaluate_terminal_subset(term_pairs, tau_stop=args.tau_stop, require_release=args.require_release)

    by_in_task: dict[str, Any] = {}
    for split_val in ("train", "val"):
        sub = [(r, p) for r, p in term_pairs if r.get("split_in_task") == split_val]
        if sub:
            m = _evaluate_terminal_subset(sub, tau_stop=args.tau_stop, require_release=args.require_release)
            m.pop("threshold_sweep", None)
            by_in_task[split_val] = m

    by_ood: dict[str, Any] = {}
    for split_val in ("id_train_val", "ood_test"):
        sub = [(r, p) for r, p in term_pairs if r.get("split_ood_task") == split_val]
        if sub:
            m = _evaluate_terminal_subset(sub, tau_stop=args.tau_stop, require_release=args.require_release)
            m.pop("threshold_sweep", None)
            by_ood[split_val] = m

    step_metrics: dict[str, Any] | None = None
    if step_rows:
        step_labels = [1 if bool(r["ground_truth"]["step_task_success"]) else 0 for r in step_rows]
        step_gt_prog = [float(r["ground_truth"]["step_progress"]) for r in step_rows]
        step_pred_done = [float(p["done_prob"]) for p in step_preds]
        step_pred_prog = [float(p["progress_score"]) for p in step_preds]

        # Destructive over-run transition detection across all over-run episodes
        ov_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = collections.defaultdict(list)
        for r, p in zip(step_rows, step_preds):
            if r.get("is_overrun_episode") and r.get("overrun_pair_group"):
                ov_groups[str(r["overrun_pair_group"])].append((r, p))

        ov_details = []
        monotonic_detected = 0
        strict_crossing_detected = 0
        for g_uid, items in sorted(ov_groups.items()):
            items.sort(key=lambda x: int(x[0]["move_id"]))
            succ_items = [(r, p) for r, p in items if bool(r["ground_truth"]["step_task_success"])]
            drop_items = [
                (r, p)
                for r, p in items
                if r.get("overrun_transition_role") in ("post_disturbance_fail", "final")
                and not bool(r["ground_truth"]["step_task_success"])
            ]
            if not succ_items or not drop_items:
                continue
            peak_succ_p = max(float(p["done_prob"]) for _, p in succ_items)
            last_succ_r, last_succ_p_obj = succ_items[-1]
            last_succ_p = float(last_succ_p_obj["done_prob"])
            post_fail_r, post_fail_p_obj = drop_items[0]
            post_fail_p = float(post_fail_p_obj["done_prob"])
            delta_drop = round(last_succ_p - post_fail_p, 6)
            mono_ok = post_fail_p < max(last_succ_p, peak_succ_p)
            cross_ok = (max(last_succ_p, peak_succ_p) >= args.tau_stop) and (post_fail_p < args.tau_stop)
            if mono_ok:
                monotonic_detected += 1
            if cross_ok:
                strict_crossing_detected += 1
            ov_details.append({
                "episode_uid": g_uid,
                "last_success_move_id": last_succ_r["move_id"],
                "post_fail_move_id": post_fail_r["move_id"],
                "last_success_done_prob": last_succ_p,
                "peak_success_done_prob": peak_succ_p,
                "post_fail_done_prob": post_fail_p,
                "delta_drop": delta_drop,
                "monotonic_drop_detected": mono_ok,
                "strict_threshold_crossing": cross_ok,
            })

        n_ov = len(ov_details)
        step_metrics = {
            "total_steps": len(step_rows),
            "positive_steps": sum(step_labels),
            "negative_steps": len(step_labels) - sum(step_labels),
            "step_done_auroc": compute_auroc(step_labels, step_pred_done),
            "step_done_auprc": compute_auprc(step_labels, step_pred_done),
            "step_progress_spearman_rho": compute_spearman_rho(step_gt_prog, step_pred_prog),
            "step_done_prob_vs_progress_spearman_rho": compute_spearman_rho(step_gt_prog, step_pred_done),
            "overrun_episodes_evaluated": n_ov,
            "overrun_monotonic_drop_rate": round(monotonic_detected / n_ov, 6) if n_ov > 0 else None,
            "overrun_strict_crossing_rate": round(strict_crossing_detected / n_ov, 6) if n_ov > 0 else None,
            "overrun_details": ov_details,
        }

    report = {
        "backend": backend_name,
        "model": getattr(args, "model", None) if backend_name == "openai" else "mock_cpu",
        "tau_stop": args.tau_stop,
        "require_release": bool(args.require_release),
        "terminal_overall": overall,
        "terminal_by_split_in_task": by_in_task,
        "terminal_by_split_ood_task": by_ood,
        "step_metrics": step_metrics,
        "privileged_leak_count": 0,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "terminal_overall"} | {
        "terminal_overall_summary": {k: v for k, v in overall.items() if k != "threshold_sweep"}
    }, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: `export-rl-scores`
# ---------------------------------------------------------------------------

def compute_vdv_rl_reward(
    *,
    done_prob_final: float,
    peak_progress_vis: float,
    peak_done_prob: float,
    alpha_progress: float = 0.25,
    beta_overrun: float = 0.50,
) -> tuple[float, float]:
    """Compute exact oracle-free visual RL reward:
       R_vdv = done_prob_final + alpha_p * peak_progress_vis - beta_overrun * max(0, peak_done_prob - done_prob_final)
    """
    overrun_drop = max(0.0, float(peak_done_prob) - float(done_prob_final))
    r_vdv = float(done_prob_final) + float(alpha_progress) * float(peak_progress_vis) - float(beta_overrun) * overrun_drop
    return round(r_vdv, 6), round(overrun_drop, 6)


def cmd_export_rl_scores(args: argparse.Namespace) -> int:
    term_rows = [json.loads(l) for l in args.terminal_bench.read_text(encoding="utf-8").splitlines() if l.strip()]
    step_rows = (
        [json.loads(l) for l in args.step_bench.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.step_bench
        else []
    )

    if args.predictions_in:
        pred_map: dict[str, dict[str, Any]] = {}
        for line in args.predictions_in.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            k = obj.get("step_uid") or obj.get("episode_uid")
            if k:
                pred_map[str(k)] = obj["verdict"]
        term_preds = [pred_map[r["episode_uid"]] for r in term_rows]
        step_preds = [pred_map[r["step_uid"]] for r in step_rows] if step_rows else []
        backend_name = "predictions_file"
    else:
        backend = make_backend(args)
        backend_name = backend.name
        term_preds = _run_batch_predictions(term_rows, backend, concurrency=args.concurrency)
        step_preds = _run_batch_predictions(step_rows, backend, concurrency=args.concurrency) if step_rows else []

    # Aggregate step-level peak_done_prob & peak_progress_vis per episode_uid (oracle-free!)
    step_peak_done: dict[str, float] = {}
    step_peak_prog: dict[str, float] = {}
    for r, p in zip(step_rows, step_preds):
        uid = str(r["episode_uid"])
        dp = float(p["done_prob"])
        pr = float(p["progress_score"])
        step_peak_done[uid] = max(step_peak_done.get(uid, 0.0), dp)
        step_peak_prog[uid] = max(step_peak_prog.get(uid, 0.0), pr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    overrun_penalized = 0
    rewards: list[float] = []

    with args.output.open("w", encoding="utf-8") as f:
        for r, p in zip(term_rows, term_preds):
            uid = str(r["episode_uid"])
            done_final = float(p["done_prob"])
            prog_final = float(p["progress_score"])
            peak_done = max(done_final, step_peak_done.get(uid, done_final))
            peak_prog = max(prog_final, step_peak_prog.get(uid, prog_final))

            r_vdv, overrun_drop = compute_vdv_rl_reward(
                done_prob_final=done_final,
                peak_progress_vis=peak_prog,
                peak_done_prob=peak_done,
                alpha_progress=args.alpha_progress,
                beta_overrun=args.beta_overrun,
            )
            if overrun_drop > 1e-6:
                overrun_penalized += 1
            rewards.append(r_vdv)

            # Note: use unique `episode_uid`, exact `run_dir`, and `(task, init_state)` so
            # `scripts/build_verl_replay.py --verifier-scores` matches 100% cleanly without
            # colliding across shard-0..5's shared bare `episode-00000-r000` names!
            out_row = {
                "episode_uid": uid,
                "raw_episode_id": r.get("episode_id"),
                "run_dir": r.get("run_dir"),
                "task": r.get("task_name"),
                "init_state": r.get("init_state"),
                "verifier_bonus": r_vdv,
                "score": r_vdv,
                "done_prob_final": round(done_final, 4),
                "peak_done_prob": round(peak_done, 4),
                "peak_progress_vis": round(peak_prog, 4),
                "overrun_drop": overrun_drop,
                "alpha_progress": args.alpha_progress,
                "beta_overrun": args.beta_overrun,
                "on_target": bool(p["on_target"]),
                "gripper_released": bool(p["gripper_released"]),
                "no_collateral": bool(p["no_collateral"]),
                "critique": _sanitize_critique(p.get("critique", "")),
                "backend": backend_name,
            }
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            exported += 1

    summary = {
        "output": str(args.output.resolve()),
        "episodes_exported": exported,
        "episodes_with_overrun_penalty": overrun_penalized,
        "alpha_progress": args.alpha_progress,
        "beta_overrun": args.beta_overrun,
        "reward_min": round(min(rewards), 6) if rewards else None,
        "reward_mean": round(sum(rewards) / len(rewards), 6) if rewards else None,
        "reward_max": round(max(rewards), 6) if rewards else None,
        "backend": backend_name,
    }
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: `gate-check` (Test-Time MCP Post-Completion Gate API)
# ---------------------------------------------------------------------------

def run_gate_check(
    prompt_inputs: dict[str, Any],
    *,
    backend: MockVDVBackend | OpenAIVDVBackend,
    tau_stop: float = 0.75,
    require_release: bool = True,
    retry_count: int = 0,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Evaluate a proposed episode termination at test time.

    Accepts termination iff:
      (done_prob >= tau_stop AND (not require_release OR gripper_released) AND no_collateral)
      OR retry_count >= max_retries (bounded retry budget).
    Otherwise returns a concise, strictly non-oracle visual critique for targeted retry.
    """
    clean_in = normalize_prompt_inputs(prompt_inputs)
    verdict = backend.predict(clean_in)

    prob_ok = float(verdict["done_prob"]) >= float(tau_stop)
    rel_ok = (not require_release) or bool(verdict["gripper_released"])
    col_ok = bool(verdict["no_collateral"])
    passed_gate = prob_ok and rel_ok and col_ok

    forced_accept = False
    if passed_gate:
        accept_stop = True
        reason = "verified_complete"
        retry_prompt = ""
    elif retry_count >= max_retries:
        accept_stop = True
        forced_accept = True
        reason = "max_retries_reached"
        retry_prompt = ""
    else:
        accept_stop = False
        failed_checks = []
        if not prob_ok:
            failed_checks.append(f"low_confidence({verdict['done_prob']:.2f}<{tau_stop:.2f})")
        if not rel_ok:
            failed_checks.append("gripper_not_released")
        if not col_ok:
            failed_checks.append("possible_collateral_disturbance")
        reason = ",".join(failed_checks)
        critique = _sanitize_critique(verdict.get("critique", ""))
        retry_prompt = (
            f"Visual verification check did not confirm stable completion ({reason}). "
            f"Visual feedback: {critique} "
            "Inspect the workspace carefully and perform any needed corrective action before finishing."
        )
        assert_zero_privileged_prompt_inputs({"retry_prompt": retry_prompt}, context="gate_check.retry_prompt")

    return {
        "accept_stop": accept_stop,
        "forced_accept": forced_accept,
        "reason": reason,
        "retry_count": retry_count,
        "max_retries": max_retries,
        "tau_stop": tau_stop,
        "require_release": require_release,
        "critique": _sanitize_critique(verdict.get("critique", "")),
        "retry_prompt": retry_prompt,
        "verdict": verdict,
    }


def cmd_gate_check(args: argparse.Namespace) -> int:
    if args.record_json:
        raw = json.loads(args.record_json.read_text(encoding="utf-8"))
        pin = normalize_prompt_inputs(raw)
    else:
        if not args.instruction or not args.curr_main:
            raise SystemExit("Provide --record-json OR (--instruction and --curr-main)")
        proprio = json.loads(args.proprio_json) if args.proprio_json else None
        pin = normalize_prompt_inputs({
            "instruction": args.instruction,
            "init_images": {"main": args.init_main} if args.init_main else {},
            "curr_images": {
                **({"main": args.curr_main} if args.curr_main else {}),
                **({"wrist": args.curr_wrist} if args.curr_wrist else {}),
            },
            "curr_proprio": proprio,
            "num_moves": args.num_moves,
        })

    backend = make_backend(args)
    decision = run_gate_check(
        pin,
        backend=backend,
        tau_stop=args.tau_stop,
        require_release=args.require_release,
        retry_count=args.retry_count,
        max_retries=args.max_retries,
    )
    print(json.dumps(decision, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Comprehensive CPU Self-Test (including build_verl_replay.py integration!)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    import build_vdv_eval_bench as bench_mod
    import build_verl_replay as replay_mod

    # 1. Exact metric math tests
    assert compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]) == 1.0
    assert compute_auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert compute_spearman_rho([0.1, 0.4, 0.7, 1.0], [0.2, 0.5, 0.8, 0.95]) == 1.0
    ece0, brier0 = compute_ece_brier([1, 0], [1.0, 0.0])
    assert ece0 == 0.0 and brier0 == 0.0

    # 2. Exact R_vdv overrun penalty math
    r_clean, drop0 = compute_vdv_rl_reward(done_prob_final=0.90, peak_progress_vis=0.95, peak_done_prob=0.90, alpha_progress=0.25, beta_overrun=0.50)
    assert abs(r_clean - (0.90 + 0.25 * 0.95)) < 1e-6 and drop0 == 0.0
    r_ov, drop1 = compute_vdv_rl_reward(done_prob_final=0.20, peak_progress_vis=0.95, peak_done_prob=0.92, alpha_progress=0.25, beta_overrun=0.50)
    expected_ov = 0.20 + 0.25 * 0.95 - 0.50 * (0.92 - 0.20)
    assert abs(r_ov - expected_ov) < 1e-6 and abs(drop1 - 0.72) < 1e-6

    # 3. Zero-privileged-leak guard rejects leaked prompt inputs
    rejected = False
    try:
        normalize_prompt_inputs({"instruction": "place bowl", "task_success": True})
    except ValueError:
        rejected = True
    assert not rejected, "normalize_prompt_inputs should only extract whitelisted non-privileged keys"
    rejected_val = False
    try:
        normalize_prompt_inputs({"instruction": "Check task_success before stopping"})
    except ValueError:
        rejected_val = True
    assert rejected_val, "Zero-privileged guard failed to reject task_success inside instruction!"

    # 4. Logprob yes/no calibration extraction test
    cal_prob = _extract_yes_no_logprob_prob({
        "logprobs": {
            "content": [{
                "token": "yes",
                "top_logprobs": [
                    {"token": " yes", "logprob": -0.2},
                    {"token": " no", "logprob": -1.8},
                ],
            }]
        }
    })
    assert cal_prob is not None and abs(cal_prob - (math.exp(-0.2) / (math.exp(-0.2) + math.exp(-1.8)))) < 1e-5

    # 5. End-to-end synthetic Run B -> build_vdv_eval_bench -> visual_verifier (eval, export-rl-scores, gate-check) -> build_verl_replay --verifier-scores
    with tempfile.TemporaryDirectory(prefix="vdv_verifier_test_") as td:
        root = Path(td)
        runs = root / "runB"
        bench_mod._write_synthetic_episode(
            runs / "shard-0/episode-00000-r000",
            ep_id="episode-00000-r000",
            task_name="pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            init_state=0,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.45),
                ("set_gripper", {"gripper": "close"}, 0.025, False, 0.72),
                ("move_by", {"eef_position_delta": [0.0, 0.12, 0.05]}, 0.025, True, 1.0),
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),
            ],
            final_msg="Done — placed and released.",
        )
        bench_mod._write_synthetic_episode(
            runs / "shard-1/episode-00000-r000",  # Same bare episode_id across different shard!
            ep_id="episode-00000-r000",
            task_name="pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            init_state=0,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.05, 0.0, -0.05]}, 0.079, False, 0.30),
                ("set_gripper", {"gripper": "close"}, 0.024, False, 0.55),
            ],
            final_msg="Done — finished.",
        )
        bench_mod._write_synthetic_episode(
            runs / "shard-2/episode-00002-r000",
            ep_id="episode-00002-r000",
            task_name="pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
            init_state=7,
            status="completed",
            step_specs=[
                ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.50),
                ("set_gripper", {"gripper": "close"}, 0.024, False, 0.80),
                ("move_by", {"eef_position_delta": [0.0, 0.1, -0.02]}, 0.024, True, 1.0),
                ("set_gripper", {"gripper": "open"}, 0.079, True, 1.0),
                ("move_by", {"eef_position_delta": [-0.2, 0.0, 0.15]}, 0.079, False, 0.82),
            ],
            final_msg="Done — checked from wrist.",
        )

        bench_dir = root / "bench"
        bench_mod.build_benchmark([runs], bench_dir, step_sample_every=2)
        term_path = bench_dir / "vdv_terminal_bench.jsonl"
        step_path = bench_dir / "vdv_step_bench.jsonl"

        # 5a. Run `eval` subcommand (mock)
        metrics_path = root / "eval_metrics.json"
        preds_path = root / "eval_preds.jsonl"
        eval_ns = argparse.Namespace(
            terminal_bench=term_path,
            step_bench=step_path,
            output=metrics_path,
            predictions_in=None,
            predictions_out=preds_path,
            backend="mock",
            tau_stop=0.60,
            require_release=True,
            concurrency=1,
        )
        assert cmd_eval(eval_ns) == 0
        rep = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert rep["terminal_overall"]["n"] == 3
        assert rep["terminal_overall"]["auroc"] is not None
        assert rep["step_metrics"]["overrun_episodes_evaluated"] == 1
        assert rep["privileged_leak_count"] == 0

        # 5b. Run `export-rl-scores` subcommand (reusing saved predictions)
        rl_scores_path = root / "vdv_rl_scores.jsonl"
        exp_ns = argparse.Namespace(
            terminal_bench=term_path,
            step_bench=step_path,
            output=rl_scores_path,
            predictions_in=preds_path,
            backend="mock",
            alpha_progress=0.25,
            beta_overrun=0.50,
            concurrency=1,
        )
        assert cmd_export_rl_scores(exp_ns) == 0
        score_rows = [json.loads(l) for l in rl_scores_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(score_rows) == 3
        # Verify the over-run episode (shard-2) got a positive overrun_drop penalty!
        ov_row = next(r for r in score_rows if "shard-2" in r["episode_uid"])
        assert ov_row["overrun_drop"] > 0.0, f"Expected overrun_drop > 0 on synthetic overrun ep, got {ov_row}"

        # 5c. Direct compatibility test with `scripts/build_verl_replay.py`!
        v_ep, v_turn = replay_mod.load_verifier_scores(rl_scores_path)
        assert len(v_ep) >= 3 and len(v_turn) == 0
        # Confirm shard-0/episode-00000-r000 and shard-1/episode-00000-r000 resolve to DISTINCT scores!
        s0_key = str((runs / "shard-0/episode-00000-r000").resolve())
        s1_key = str((runs / "shard-1/episode-00000-r000").resolve())
        assert s0_key in v_ep and s1_key in v_ep and v_ep[s0_key] != v_ep[s1_key]

        req_dir = root / "verl_out/requests"
        req_dir.mkdir(parents=True, exist_ok=True)
        enc = replay_mod._SimpleTokenEncoder(None)
        tools = replay_mod.oracle_free_robot_tools()
        eps = []
        for idx, ep_d in enumerate(sorted(runs.glob("shard-*/episode-*"))):
            ep = replay_mod.parse_neso_episode(
                ep_d,
                tools=tools,
                encoder=enc,
                requests_dir=req_dir,
                episode_uid=f"{ep_d.parent.name}_{ep_d.name}_{idx:04d}",
                verifier_ep_scores=v_ep,
                verifier_turn_scores=v_turn,
                verifier_weight=1.0,
            )
            assert ep is not None and ep["verifier_matched"] is True
            eps.append(ep)
        assert len(eps) == 3 and all(ep["verifier_matched"] for ep in eps)
        assert eps[0]["verifier_bonus"] != eps[1]["verifier_bonus"]
        try:
            import pyarrow  # noqa: F401
            manifest = replay_mod.write_verl_replay_dataset(eps, root / "verl_out", group_by="seed", min_group_size=2)
            assert manifest["verifier_matched_episodes"] == 3 and manifest["leak_count"] == 0
        except ImportError:
            # Bare stdlib Python without pyarrow: verify parsed episode rewards & zero-leak requests directly
            for ep in eps:
                assert ep["verifier_matched"] is True and math.isfinite(ep["reward"])
                for row in ep["rows"]:
                    req_txt = Path(row["request_path"]).read_text(encoding="utf-8")
                    assert "task_success" not in req_txt.lower()

        # 5d. Test `gate-check` subcommand (accept, reject, and forced-accept at max_retries)
        term_rows = [json.loads(l) for l in term_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        closed_row = next(r for r in term_rows if "shard-1" in r["episode_uid"])
        dec_rej = run_gate_check(closed_row, backend=MockVDVBackend(), tau_stop=0.75, require_release=True, retry_count=0, max_retries=2)
        assert dec_rej["accept_stop"] is False and "gripper_not_released" in dec_rej["reason"]
        assert not find_privileged_leaks(dec_rej["retry_prompt"])

        dec_forced = run_gate_check(closed_row, backend=MockVDVBackend(), tau_stop=0.75, require_release=True, retry_count=2, max_retries=2)
        assert dec_forced["accept_stop"] is True and dec_forced["forced_accept"] is True

        open_row = next(r for r in term_rows if "shard-0" in r["episode_uid"])
        dec_acc = run_gate_check(open_row, backend=MockVDVBackend(), tau_stop=0.40, require_release=True, retry_count=0, max_retries=2)
        assert dec_acc["accept_stop"] is True and dec_acc["forced_accept"] is False

    print("VISUAL_VERIFIER_SELF_TEST_OK: eval, export-rl-scores (with overrun penalty + build_verl_replay.py integration), gate-check, logprob calibration, and zero-privileged-leak guard verified.")
    return 0


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=("mock", "openai"), default="mock")
    p.add_argument("--base-url", type=str, default=None, help="OpenAI/SGLang base URL (e.g. http://127.0.0.1:18000)")
    p.add_argument("--model", type=str, default=None, help="Served VLM model name")
    p.add_argument("--api-key", type=str, default="EMPTY")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--use-logprob-calibration", action="store_true", help="Query yes/no top_logprobs for calibrated done_prob")
    p.add_argument("--logit-temperature", type=float, default=None, help="Post-hoc temperature scaling T on yes/no logits")
    p.add_argument("--calibration-json", type=Path, default=None, help="Optional calibration.json from train_vdv_4b.py (reads best_T)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run comprehensive CPU unit & integration tests")
    sub = ap.add_subparsers(dest="cmd")

    p_eval = sub.add_parser("eval", help="Evaluate VDV over terminal and step benchmark JSONLs")
    p_eval.add_argument("--terminal-bench", type=Path, required=True)
    p_eval.add_argument("--step-bench", type=Path, default=None)
    p_eval.add_argument("--output", type=Path, default=None, help="Output metrics JSON path")
    p_eval.add_argument("--predictions-in", type=Path, default=None, help="Optional saved predictions JSONL")
    p_eval.add_argument("--predictions-out", type=Path, default=None, help="Optional path to save predictions JSONL")
    p_eval.add_argument("--tau-stop", type=float, default=0.50)
    p_eval.add_argument("--require-release", action="store_true", help="Require gripper_released=True to accept stop")
    _add_backend_args(p_eval)

    p_exp = sub.add_parser("export-rl-scores", help="Export oracle-free R_vdv scores for build_verl_replay.py --verifier-scores")
    p_exp.add_argument("--terminal-bench", type=Path, required=True)
    p_exp.add_argument("--step-bench", type=Path, default=None, help="Optional step bench for peak_done_prob overrun penalty")
    p_exp.add_argument("--predictions-in", type=Path, default=None, help="Optional saved predictions JSONL from `eval`")
    p_exp.add_argument("--output", type=Path, required=True, help="Output JSONL for build_verl_replay.py --verifier-scores")
    p_exp.add_argument("--alpha-progress", type=float, default=0.25)
    p_exp.add_argument("--beta-overrun", type=float, default=0.50)
    _add_backend_args(p_exp)

    p_gate = sub.add_parser("gate-check", help="Single-turn test-time MCP post-completion gate decision")
    p_gate.add_argument("--record-json", type=Path, default=None, help="JSON file with one benchmark/input record")
    p_gate.add_argument("--instruction", type=str, default=None)
    p_gate.add_argument("--init-main", type=str, default=None)
    p_gate.add_argument("--curr-main", type=str, default=None)
    p_gate.add_argument("--curr-wrist", type=str, default=None)
    p_gate.add_argument("--proprio-json", type=str, default=None)
    p_gate.add_argument("--num-moves", type=int, default=1)
    p_gate.add_argument("--tau-stop", type=float, default=0.75)
    p_gate.add_argument("--require-release", action=argparse.BooleanOptionalAction, default=True)
    p_gate.add_argument("--retry-count", type=int, default=0)
    p_gate.add_argument("--max-retries", type=int, default=2)
    _add_backend_args(p_gate)

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "export-rl-scores":
        return cmd_export_rl_scores(args)
    if args.cmd == "gate-check":
        return cmd_gate_check(args)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
