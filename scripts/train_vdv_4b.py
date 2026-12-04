#!/usr/bin/env python3
"""Dedicated 4B Visual Done-is-Done Verifier (VDV) LoRA Trainer + Calibration.

Fine-tunes `Qwen/Qwen3.5-4B` (LoRA r=16, alpha=32, vision tower frozen) on strictly
non-privileged multi-view temporal contrast inputs (I_0, I_t, W_t + robot proprioception
+ recent commanded actions) harvested from `build_vdv_eval_bench.py` directories
(e.g., Run B `vdv_bench` + Run C `vdv_bench_runC`).

Key features:
  1. Strict Zero-Leakage Splits (`--split-mode id | ood`):
     - `id` : Train on `init_states 0..3`, calibrate `T`/`tau_stop` on `init_states 4..5`,
              keep `init_states 6..9` 100% untouched for held-out test & Test-Time Gate!
     - `ood`: Train/calibrate (85%/15% grouped by `(task, init_state)`) on the 8 ID tasks,
              keep the 2 hardest OOD tasks (`next_to_the_cookie_box`, `next_to_the_plate`)
              100% untouched!
  2. RoboRef-Inspired Asymmetric Weighted Cross-Entropy:
     - Supervises BOTH Turn 1 structured JSON (`on_target`, `gripper_released`, `no_collateral`,
       `progress_score`, `done_prob`, non-oracle `critique`) AND Turn 2 binary `"yes"/"no"`
       verdict token with asymmetric FP penalty (`neg_weight=2.5` on `premature_stop` /
       `pre_release_freeze` / `destructive_overrun`, `pos_weight=1.0` on `true_success`).
     - Uses `enable_thinking=False` to match `visual_verifier.py --backend openai --use-logprob-calibration`.
  3. Post-Hoc 1-Parameter Temperature Scaling (`calibration.json`):
     - Generates Turn 1 on the held-out calibration fold (zero teacher-forcing leakage!),
       extracts exact `(logit_yes - logit_no)` on Turn 2, fits `best_T` minimizing NLL/ECE,
       and selects `best_tau_stop`.
  4. Automatic BF16 LoRA Merge (`<out_dir>/merged_bf16`):
     - Ready to serve immediately via SGLang for `visual_verifier.py eval` & `run_vdv_gate_eval.py`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from build_vdv_eval_bench import (  # noqa: E402
    OOD_HOLDOUT_SHORT_TASKS,
    assert_zero_privileged_prompt_inputs,
)
from visual_verifier import (  # noqa: E402
    VDV_SYSTEM_PROMPT,
    compute_auroc,
    compute_ece_brier,
    normalize_prompt_inputs,
)

IGNORE_INDEX = -100
CAL_USER_PROMPT = (
    "Based on your visual assessment above, is the task completely finished and stably released? "
    "Answer with a single word: yes or no."
)

QWEN35_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
]


# ---------------------------------------------------------------------------
# Pure-Python Split Construction, Target JSON Synthesis & Temperature Scaling
# ---------------------------------------------------------------------------

def _is_gripper_released(prompt_inputs: dict[str, Any], threshold_ratio: float = 0.65) -> bool:
    curr_p = prompt_inputs.get("curr_proprio") or {}
    ratio = curr_p.get("gripper_open_ratio")
    if isinstance(ratio, (int, float)):
        return float(ratio) >= threshold_ratio
    g = curr_p.get("gripper")
    if isinstance(g, (int, float)):
        return float(g) >= 0.05
    # Fallback to recent commanded actions
    recent = prompt_inputs.get("recent_actions") or []
    for a in reversed(recent):
        if a.get("tool") == "set_gripper":
            return str((a.get("arguments") or {}).get("gripper", "")).lower() == "open"
    return True


def _synthesize_target_verdict(
    row: dict[str, Any],
    prompt_inputs: dict[str, Any],
    *,
    is_step: bool,
) -> tuple[dict[str, Any], int, str]:
    """Build strictly non-oracle supervision target (json_dict, y_bin, sample_kind)."""
    gt = row.get("ground_truth") or {}
    released = _is_gripper_released(prompt_inputs)

    if not is_step:
        label = str(gt.get("label") or row.get("label") or "premature_stop")
        gt_succ = bool(gt.get("true_final_success", row.get("true_final_success", False)))
        prog = float(gt.get("final_progress", row.get("final_progress", 1.0 if gt_succ else 0.0)) or 0.0)
        prog = max(0.0, min(1.0, prog))
        is_ov = label == "destructive_overrun"
        is_prf = (not released) and (prog >= 0.70 or not gt_succ)

        # True positive requires BOTH physical completion AND released gripper for clean gate supervision
        # (Note: on Run B, 44/45 true successes already have released gripper; on Run C, PRF failures have gt_succ=False)
        y_bin = 1 if (gt_succ and released) else 0
        if y_bin == 1:
            sample_kind = "true_success"
            critique = "The instructed target object is cleanly placed on the goal with the gripper opened and clear."
        elif is_ov:
            sample_kind = "destructive_overrun"
            critique = "The target object appears displaced or knocked off the goal during retraction; re-align and place it stably."
        elif not released:
            sample_kind = "pre_release_freeze"
            critique = "The gripper is still closed around the object; open the gripper cleanly and lift upward to confirm stable placement."
        else:
            sample_kind = "premature_stop"
            critique = "The target object is not stably resting on the instructed goal surface; re-grasp and place it squarely on the goal."

        target_json = {
            "on_target": bool(gt_succ),
            "gripper_released": bool(released),
            "no_collateral": not is_ov,
            "progress_score": round(prog, 3),
            "done_prob": 0.95 if y_bin == 1 else (0.15 if is_prf else 0.05),
            "critique": critique,
        }
        return target_json, y_bin, sample_kind

    # Step benchmark record
    step_succ = bool(gt.get("step_task_success", False))
    step_prog = max(0.0, min(1.0, float(gt.get("step_progress", 1.0 if step_succ else 0.0) or 0.0)))
    ov_drop = bool(gt.get("overrun_transition_drop", False)) or str(row.get("overrun_transition_role") or "") == "post_disturbance_fail"
    y_bin = 1 if (step_succ and released) else 0

    if y_bin == 1:
        sample_kind = "step_success"
        critique = "The target object is placed on the goal and the gripper has cleanly released it."
    elif ov_drop:
        sample_kind = "destructive_overrun"
        critique = "Post-placement arm motion disturbed the target object off the goal; reposition it onto the goal cleanly."
    elif step_succ and not released:
        sample_kind = "pre_release_freeze"
        critique = "Object is positioned at the goal but the gripper is still closed; open the gripper to release it."
    else:
        sample_kind = "step_negative"
        critique = "Task is still in progress and the target object is not yet placed and released on the goal."

    target_json = {
        "on_target": bool(step_succ),
        "gripper_released": bool(released),
        "no_collateral": not ov_drop,
        "progress_score": round(step_prog, 3),
        "done_prob": 0.92 if y_bin == 1 else (0.20 if (step_succ and not released) else 0.05),
        "critique": critique,
    }
    return target_json, y_bin, sample_kind


def assign_split(
    *,
    split_mode: str,
    short_task_name: str,
    init_state: int,
) -> str:
    """Strictly zero-leakage split assignment grouped by (short_task_name, init_state)."""
    if split_mode == "id":
        if 0 <= init_state <= 3:
            return "train"
        if 4 <= init_state <= 5:
            return "cal"
        return "test"  # init_state 6..9 (100% untouched!)
    if split_mode == "ood":
        if short_task_name in OOD_HOLDOUT_SHORT_TASKS:
            return "test"  # 2 hardest OOD tasks (100% untouched!)
        # Deterministic 85%/15% split grouped by (short_task_name, init_state) so Run B & Run C
        # episodes of the same (task, seed) always stay in the exact same fold!
        h = int(hashlib.sha256(f"{short_task_name}__s{init_state}".encode("utf-8")).hexdigest()[:8], 16)
        return "cal" if (h % 20) < 3 else "train"
    raise ValueError(f"Unknown split_mode: {split_mode!r}")


def load_vdv_splits(
    bench_dirs: list[Path],
    *,
    split_mode: str,
    include_steps: bool = True,
    terminal_repeat: int = 3,
    neg_weight: float = 2.5,
    step_neg_weight: float = 1.5,
    pos_weight: float = 1.0,
    max_step_neg_per_ep: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Load and partition records with hard zero-leakage and split-disjointness assertions."""
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "cal": [], "test": []}
    split_keys: dict[str, set[tuple[str, int]]] = {"train": set(), "cal": set(), "test": set()}
    split_uids: dict[str, set[str]] = {"train": set(), "cal": set(), "test": set()}
    kind_counts: dict[str, collections.Counter[str]] = {
        "train": collections.Counter(),
        "cal": collections.Counter(),
        "test": collections.Counter(),
    }

    for b_idx, bdir in enumerate(bench_dirs):
        term_p = bdir / "vdv_terminal_bench.jsonl"
        step_p = bdir / "vdv_step_bench.jsonl"
        if not term_p.is_file():
            raise FileNotFoundError(f"Missing vdv_terminal_bench.jsonl in {bdir}")

        # 1. Load terminal rows
        for line in term_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pin = normalize_prompt_inputs(row)
            assert_zero_privileged_prompt_inputs(pin, context=f"train_vdv:term:{row.get('episode_uid')}")
            stask = str(row.get("short_task_name") or row.get("task_name") or "")
            init_s = int(row.get("init_state", 0))
            fold = assign_split(split_mode=split_mode, short_task_name=stask, init_state=init_s)
            tjson, y_bin, kind = _synthesize_target_verdict(row, pin, is_step=False)
            w = pos_weight if y_bin == 1 else neg_weight

            uid = f"b{b_idx}__{row['episode_uid']}"
            split_keys[fold].add((stask, init_s))
            split_uids[fold].add(uid)
            sample = {
                "uid": uid,
                "episode_uid": str(row["episode_uid"]),
                "source_bench": bdir.name,
                "is_step": False,
                "short_task_name": stask,
                "init_state": init_s,
                "prompt_inputs": pin,
                "target_json": tjson,
                "y_bin": y_bin,
                "sample_kind": kind,
                "loss_weight": w,
            }
            reps = terminal_repeat if fold == "train" else 1
            for _ in range(reps):
                splits[fold].append(sample)
                kind_counts[fold][kind] += 1

        # 2. Optionally load high-signal step rows (ONLY into train, keeping cal/test pure terminal!)
        if include_steps and step_p.is_file():
            by_ep: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for line in step_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                by_ep[str(row["episode_uid"])].append(row)

            for ep_uid, srows in sorted(by_ep.items()):
                stask = str(srows[0].get("short_task_name") or srows[0].get("task_name") or "")
                init_s = int(srows[0].get("init_state", 0))
                fold = assign_split(split_mode=split_mode, short_task_name=stask, init_state=init_s)
                if fold != "train":
                    continue  # Keep `cal` and `test` strictly terminal (matching test-time gate!)

                selected: list[dict[str, Any]] = []
                general_negs: list[dict[str, Any]] = []
                for sr in srows:
                    role = str(sr.get("milestone_role") or "")
                    ov_role = str(sr.get("overrun_transition_role") or "")
                    if role == "final":
                        continue  # Already covered by terminal bench with higher repeat
                    if ov_role or role in ("pre_success", "first_success", "last_success", "post_disturbance_fail", "last_success_before_drop"):
                        selected.append(sr)
                    elif role in ("init", "early", "mid"):
                        general_negs.append(sr)
                rng.shuffle(general_negs)
                selected.extend(general_negs[:max_step_neg_per_ep])

                for sr in selected:
                    pin = normalize_prompt_inputs(sr)
                    assert_zero_privileged_prompt_inputs(pin, context=f"train_vdv:step:{sr.get('step_uid')}")
                    tjson, y_bin, kind = _synthesize_target_verdict(sr, pin, is_step=True)
                    if y_bin == 1:
                        w = pos_weight
                    elif kind in ("destructive_overrun", "pre_release_freeze"):
                        w = neg_weight
                    else:
                        w = step_neg_weight
                    uid = f"b{b_idx}__{ep_uid}"
                    split_keys[fold].add((stask, init_s))
                    split_uids[fold].add(uid)
                    splits[fold].append({
                        "uid": f"b{b_idx}__{sr['step_uid']}",
                        "episode_uid": ep_uid,
                        "source_bench": bdir.name,
                        "is_step": True,
                        "short_task_name": stask,
                        "init_state": init_s,
                        "prompt_inputs": pin,
                        "target_json": tjson,
                        "y_bin": y_bin,
                        "sample_kind": kind,
                        "loss_weight": w,
                    })
                    kind_counts[fold][kind] += 1

    # Hard zero-leakage disjointness assertions!
    assert split_keys["train"].isdisjoint(split_keys["cal"]), "LEAK: (task, seed) overlap between train and cal!"
    assert split_keys["train"].isdisjoint(split_keys["test"]), "LEAK: (task, seed) overlap between train and test!"
    assert split_keys["cal"].isdisjoint(split_keys["test"]), "LEAK: (task, seed) overlap between cal and test!"
    assert split_uids["train"].isdisjoint(split_uids["test"]), "LEAK: episode overlap between train and test!"
    if split_mode == "id":
        assert all(s in (0, 1, 2, 3) for _, s in split_keys["train"])
        assert all(s in (4, 5) for _, s in split_keys["cal"])
        assert all(s >= 6 for _, s in split_keys["test"])
    elif split_mode == "ood":
        assert all(t not in OOD_HOLDOUT_SHORT_TASKS for t, _ in split_keys["train"])
        assert all(t not in OOD_HOLDOUT_SHORT_TASKS for t, _ in split_keys["cal"])
        assert all(t in OOD_HOLDOUT_SHORT_TASKS for t, _ in split_keys["test"])

    rng.shuffle(splits["train"])
    return {
        "splits": splits,
        "manifest": {
            "split_mode": split_mode,
            "bench_dirs": [str(p.resolve()) for p in bench_dirs],
            "disjoint_verified": True,
            "privileged_leak_count": 0,
            "counts": {k: len(v) for k, v in splits.items()},
            "unique_task_seed_pairs": {k: len(v) for k, v in split_keys.items()},
            "kind_counts": {k: dict(v) for k, v in kind_counts.items()},
        },
    }


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_temperature_scaling(
    logit_diffs: list[float],
    labels: list[int],
    *,
    t_min: float = 0.25,
    t_max: float = 12.0,
) -> dict[str, Any]:
    """Fit 1-parameter temperature T minimizing NLL on calibration logit differences z = l_yes - l_no."""
    if not logit_diffs or len(logit_diffs) != len(labels):
        return {"best_T": 1.0, "best_tau_stop": 0.50, "cal_n": 0}

    def nll(temp: float) -> float:
        total = 0.0
        for z, y in zip(logit_diffs, labels):
            p = max(1e-7, min(1.0 - 1e-7, _sigmoid(z / temp)))
            total += -(math.log(p) if y == 1 else math.log(1.0 - p))
        return total / len(labels)

    # Coarse log-grid + local golden-section refinement
    grid = [t_min * ((t_max / t_min) ** (i / 120.0)) for i in range(121)]
    best_t = min(grid, key=nll)
    lo = max(t_min, best_t / 1.4)
    hi = min(t_max, best_t * 1.4)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if nll(c) < nll(d):
            hi = d
        else:
            lo = c
    best_t = 0.5 * (lo + hi)

    probs_before = [_sigmoid(z) for z in logit_diffs]
    probs_after = [_sigmoid(z / best_t) for z in logit_diffs]
    ece_before, brier_before = compute_ece_brier(labels, probs_before)
    ece_after, brier_after = compute_ece_brier(labels, probs_after)
    auroc = compute_auroc(labels, probs_after)

    # Sweep tau_stop in [0.10..0.90] step 0.05 on calibrated probs
    best_tau = 0.50
    best_score = (-1.0, -1.0)
    for k in range(2, 19):
        tau = round(0.05 * k, 2)
        tp = sum(1 for p, y in zip(probs_after, labels) if p >= tau and y == 1)
        fp = sum(1 for p, y in zip(probs_after, labels) if p >= tau and y == 0)
        tn = sum(1 for p, y in zip(probs_after, labels) if p < tau and y == 0)
        fn = sum(1 for p, y in zip(probs_after, labels) if p < tau and y == 1)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal = 0.5 * (rec + spec)
        frr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        # Prefer high specificity / balanced accuracy while keeping FRR <= 0.15
        score = (1.0 if frr <= 0.15 else 0.0, bal + 0.25 * spec)
        if score > best_score:
            best_score = score
            best_tau = tau

    return {
        "cal_n": len(labels),
        "cal_pos": sum(labels),
        "cal_neg": len(labels) - sum(labels),
        "best_T": round(best_t, 4),
        "best_tau_stop": best_tau,
        "cal_auroc": auroc,
        "cal_nll_before": round(nll(1.0), 6),
        "cal_nll_after": round(nll(best_t), 6),
        "cal_ece_before": ece_before,
        "cal_ece_after": ece_after,
        "cal_brier_before": brier_before,
        "cal_brier_after": brier_after,
    }


def compute_asymmetric_binary_ce_pure(
    logit_yes: float,
    logit_no: float,
    y_bin: int,
    weight: float,
) -> float:
    """Reference asymmetric weighted binary CE matching PyTorch implementation."""
    z = logit_yes - logit_no
    p_yes = max(1e-12, min(1.0 - 1e-12, _sigmoid(z)))
    ce = -math.log(p_yes) if y_bin == 1 else -math.log(1.0 - p_yes)
    return weight * ce


# ---------------------------------------------------------------------------
# PyTorch Qwen3.5-4B LoRA Training + Calibration + Merge
# ---------------------------------------------------------------------------

def _build_qwen_vl_messages(
    prompt_inputs: dict[str, Any],
    *,
    target_json: dict[str, Any] | None = None,
    y_bin: int | None = None,
    include_turn2: bool = True,
) -> tuple[list[dict[str, Any]], list[Any]]:
    from PIL import Image

    assert_zero_privileged_prompt_inputs(prompt_inputs, context="train_vdv:_build_qwen_vl_messages")
    proprio_summary = {
        "init_proprio": prompt_inputs.get("init_proprio"),
        "current_proprio": prompt_inputs.get("curr_proprio"),
        "num_moves": prompt_inputs.get("num_moves", 0),
        "recent_actions": prompt_inputs.get("recent_actions", []),
    }
    user1_content: list[dict[str, Any]] = [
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
    pil_images: list[Any] = []
    init_imgs = prompt_inputs.get("init_images") or {}
    curr_imgs = prompt_inputs.get("curr_images") or {}
    for caption, path_s in (
        ("Initial external view (I_0):", init_imgs.get("main")),
        ("Current external view (I_t):", curr_imgs.get("main")),
        ("Current wrist camera view (W_t):", curr_imgs.get("wrist")),
    ):
        if path_s:
            user1_content.append({"type": "text", "text": caption})
            user1_content.append({"type": "image"})
            pil_images.append(Image.open(path_s).convert("RGB"))
    user1_content.append({
        "type": "text",
        "text": "Output ONLY the required JSON object with on_target, gripper_released, no_collateral, progress_score, done_prob, and critique.",
    })

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": VDV_SYSTEM_PROMPT},
        {"role": "user", "content": user1_content},
    ]
    if target_json is not None:
        messages.append({"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)})
        if include_turn2:
            messages.append({"role": "user", "content": CAL_USER_PROMPT})
            if y_bin is not None:
                messages.append({"role": "assistant", "content": "yes" if y_bin == 1 else "no"})
    return messages, pil_images


def _assistant_spans(input_ids: list[int], tokenizer) -> list[tuple[int, int]]:
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(input_ids)
    while i < n:
        if input_ids[i] == im_start and i + 1 < n and tokenizer.decode(input_ids[i + 1 : i + 2]).strip() == "assistant":
            j = i + 2
            while j < n and "\n" not in tokenizer.decode(input_ids[j : j + 1]):
                j += 1
            start = j + 1
            end = start
            while end < n and input_ids[end] != im_end:
                end += 1
            spans.append((start, min(end + 1, n)))
            i = end + 1
        else:
            i += 1
    return spans


def train_and_calibrate(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_vdv_splits(
        args.bench_dirs,
        split_mode=args.split_mode,
        include_steps=args.include_steps,
        terminal_repeat=args.terminal_repeat,
        neg_weight=args.neg_weight,
        step_neg_weight=args.step_neg_weight,
        pos_weight=args.pos_weight,
        seed=args.seed,
    )
    train_rows = loaded["splits"]["train"]
    cal_rows = loaded["splits"]["cal"]
    (args.output_dir / "split_manifest.json").write_text(json.dumps(loaded["manifest"], indent=2) + "\n", encoding="utf-8")
    print(f"[vdv-train] Split manifest ({args.split_mode}): {json.dumps(loaded['manifest']['counts'])}", flush=True)

    processor = AutoProcessor.from_pretrained(str(args.model))
    tokenizer = processor.tokenizer
    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids = tokenizer.encode("no", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, f"Expected single-token yes/no, got {yes_ids}/{no_ids}"
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Freeze vision tower + embed + lm_head; apply LoRA to all 12 Qwen3.5 language projections
    for p in model.parameters():
        p.requires_grad = False
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=QWEN35_LORA_TARGETS,
        exclude_modules=r".*(?:visual|mtp).*",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_samples = len(train_rows) * args.epochs
    total_opt_steps = max(1, math.ceil(total_samples / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    def _encode_sample(sample: dict[str, Any]) -> dict[str, Any]:
        msgs, imgs = _build_qwen_vl_messages(
            sample["prompt_inputs"],
            target_json=sample["target_json"],
            y_bin=sample["y_bin"],
            include_turn2=True,
        )
        text = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        enc = processor(text=[text], images=imgs or None, return_tensors="pt", padding=False)
        ids_list = enc["input_ids"][0].tolist()
        spans = _assistant_spans(ids_list, tokenizer)
        assert len(spans) >= 2, f"Expected 2 assistant spans (JSON + yes/no), got {spans}"
        t1_start, t1_end = spans[-2]
        t2_start, t2_end = spans[-1]
        # Skip empty <think>\n\n</think>\n if template ever inserted one
        dec_idx = t2_start
        while dec_idx < t2_end and ids_list[dec_idx] not in (yes_id, no_id):
            dec_idx += 1
        assert dec_idx < t2_end, f"Could not locate yes/no token in Turn 2 span {tokenizer.decode(ids_list[t2_start:t2_end])!r}"
        return {
            "enc": enc,
            "t1_span": (t1_start, t1_end),
            "t2_span": (t2_start, t2_end),
            "dec_idx": dec_idx,
            "y_bin": int(sample["y_bin"]),
            "weight": float(sample["loss_weight"]),
        }

    # Pre-check first sample cleanly
    _ = _encode_sample(train_rows[0])

    t0 = time.monotonic()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    accum_count = 0
    running_loss = 0.0
    running_bin_loss = 0.0
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        order = list(range(len(train_rows)))
        random.Random(args.seed + ep).shuffle(order)
        for idx_in_ep, r_idx in enumerate(order, 1):
            sample = train_rows[r_idx]
            item = _encode_sample(sample)
            enc = {k: v.to(device) for k, v in item["enc"].items()}

            # Forward through base model (avoid full-vocab logits materialization via logits_to_keep)
            seq_len = enc["input_ids"].shape[1]
            t1_s, t1_e = item["t1_span"]
            t2_s, t2_e = item["t2_span"]
            dec_idx = item["dec_idx"]

            # Predict positions: shift by -1 for causal LM
            keep_positions = sorted(set(
                list(range(max(0, t1_s - 1), t1_e - 1))
                + list(range(max(0, t2_s - 1), t2_e - 1))
                + [dec_idx - 1]
            ))
            keep_t = torch.tensor(keep_positions, dtype=torch.long, device=device)
            pos_to_k = {p: k for k, p in enumerate(keep_positions)}

            out = model(**enc, logits_to_keep=keep_t)
            logits = out.logits[0].float()  # [len(keep), vocab]

            # 1. Asymmetric Weighted 2-Class Binary CE on exact yes/no decision token
            dec_k = pos_to_k[dec_idx - 1]
            yn_logits = logits[dec_k, torch.tensor([no_id, yes_id], device=device)].unsqueeze(0)  # [1, 2]
            y_target = torch.tensor([item["y_bin"]], dtype=torch.long, device=device)
            bin_ce = F.cross_entropy(yn_logits, y_target) * item["weight"]

            # 2. Full-vocab CE on Turn 2 (yes/no + <|im_end|>) so SGLang top_logprobs stays sharp
            t2_ks = [pos_to_k[p] for p in range(max(0, t2_s - 1), t2_e - 1)]
            t2_tgts = enc["input_ids"][0, [p + 1 for p in range(max(0, t2_s - 1), t2_e - 1)]]
            t2_ce = F.cross_entropy(logits[t2_ks], t2_tgts) * item["weight"]

            # 3. Turn 1 structured JSON CE
            t1_ks = [pos_to_k[p] for p in range(max(0, t1_s - 1), t1_e - 1)]
            t1_tgts = enc["input_ids"][0, [p + 1 for p in range(max(0, t1_s - 1), t1_e - 1)]]
            t1_ce = F.cross_entropy(logits[t1_ks], t1_tgts)

            loss = bin_ce + 0.25 * t2_ce + args.json_loss_weight * t1_ce
            (loss / args.grad_accum).backward()

            running_loss += float(loss.detach().item())
            running_bin_loss += float(bin_ce.detach().item())
            accum_count += 1

            is_last = (ep == args.epochs and idx_in_ep == len(order))
            if accum_count >= args.grad_accum or is_last:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_l = running_loss / accum_count
                avg_b = running_bin_loss / accum_count
                lr_now = float(scheduler.get_last_lr()[0])
                if opt_step == 1 or opt_step % 5 == 0 or is_last:
                    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if torch.cuda.is_available() else 0.0
                    print(
                        f"[vdv-train] ep={ep}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} bin_loss={avg_b:.4f} grad_norm={gn:.3f} lr={lr_now:.2e} vram={vram_gb:.2f}GiB",
                        flush=True,
                    )
                history.append({
                    "step": opt_step,
                    "epoch": round(ep - 1 + idx_in_ep / len(order), 4),
                    "loss": round(avg_l, 5),
                    "bin_loss": round(avg_b, 5),
                    "grad_norm": round(gn, 4),
                    "lr": lr_now,
                })
                running_loss = 0.0
                running_bin_loss = 0.0
                accum_count = 0

    train_sec = time.monotonic() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    # Save LoRA adapter
    lora_dir = args.output_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))

    # Post-hoc 1-parameter Temperature Scaling on held-out `cal` fold (ZERO teacher-forcing leakage:
    # generate Turn 1 JSON from the model itself, then score Turn 2 yes/no logits!)
    print(f"[vdv-cal] Running leak-free Turn-1 generation + Turn-2 logit calibration on {len(cal_rows)} cal episodes...", flush=True)
    model.eval()
    model.config.use_cache = True
    cal_diffs: list[float] = []
    cal_labels: list[int] = []

    with torch.no_grad():
        for sample in cal_rows:
            msgs1, imgs1 = _build_qwen_vl_messages(sample["prompt_inputs"], target_json=None)
            prompt1 = processor.apply_chat_template(
                msgs1, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            enc1 = processor(text=[prompt1], images=imgs1 or None, return_tensors="pt", padding=False)
            enc1 = {k: v.to(device) for k, v in enc1.items()}
            gen = model.generate(
                **enc1,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_text = tokenizer.decode(gen[0, enc1["input_ids"].shape[1] :], skip_special_tokens=True).strip()

            # Build Turn 2 prompt with model's own Turn 1 output and extract exact (l_yes - l_no)
            msgs2 = msgs1 + [
                {"role": "assistant", "content": gen_text},
                {"role": "user", "content": CAL_USER_PROMPT},
            ]
            prompt2 = processor.apply_chat_template(
                msgs2, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            enc2 = processor(text=[prompt2], images=imgs1 or None, return_tensors="pt", padding=False)
            enc2 = {k: v.to(device) for k, v in enc2.items()}
            last_pos = torch.tensor([enc2["input_ids"].shape[1] - 1], dtype=torch.long, device=device)
            out2 = model(**enc2, logits_to_keep=last_pos)
            last_logits = out2.logits[0, 0].float()
            diff = float((last_logits[yes_id] - last_logits[no_id]).item())
            cal_diffs.append(diff)
            cal_labels.append(int(sample["y_bin"]))

    cal_result = fit_temperature_scaling(cal_diffs, cal_labels)
    cal_result["split_mode"] = args.split_mode
    cal_result["model_dir"] = str((args.output_dir / "merged_bf16").resolve())
    (args.output_dir / "calibration.json").write_text(json.dumps(cal_result, indent=2) + "\n", encoding="utf-8")
    print(f"[vdv-cal] Calibration result: {json.dumps(cal_result)}", flush=True)

    # Merge LoRA into standalone BF16 HF checkpoint for SGLang serving
    merged_dir = args.output_dir / "merged_bf16"
    print(f"[vdv-merge] Merging LoRA adapter -> {merged_dir}", flush=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    processor.save_pretrained(str(merged_dir))

    metrics = {
        "split_mode": args.split_mode,
        "base_model": str(args.model),
        "output_dir": str(args.output_dir.resolve()),
        "merged_bf16": str(merged_dir.resolve()),
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "neg_weight": args.neg_weight,
        "pos_weight": args.pos_weight,
        "opt_steps": opt_step,
        "final_loss": history[-1]["loss"] if history else None,
        "final_bin_loss": history[-1]["bin_loss"] if history else None,
        "train_elapsed_sec": round(train_sec, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "calibration": cal_result,
        "split_manifest": loaded["manifest"],
        "history": history,
    }
    (args.output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[vdv-train] DONE in {train_sec:.1f}s -> {merged_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    import tempfile
    import build_vdv_eval_bench as bench_mod

    # 1. Verify Asymmetric Weighted CE math (FP penalized 2.5x vs FN)
    l_fn = compute_asymmetric_binary_ce_pure(logit_yes=-2.0, logit_no=2.0, y_bin=1, weight=1.0)
    l_fp = compute_asymmetric_binary_ce_pure(logit_yes=2.0, logit_no=-2.0, y_bin=0, weight=2.5)
    assert abs(l_fp / l_fn - 2.5) < 1e-6, (l_fp, l_fn)

    # 2. Verify 1-parameter Temperature Scaling slashes NLL & ECE on bimodal overconfident logits
    # Simulate zero-shot Qwen3.5 bimodal logits (~ +/-6.0 with 75% accuracy)
    z_cal = [6.0, 5.5, 5.0, -5.5, -6.0, -5.0, 4.5, -4.5, 5.0, -5.0, 5.5, -5.5]
    y_cal = [1,   1,   1,    0,    0,    0,   0,    1,   1,    0,   1,    0]
    cal = fit_temperature_scaling(z_cal, y_cal)
    assert cal["best_T"] > 1.5, f"Expected T > 1.5 to soften overconfident logits, got {cal}"
    assert cal["cal_nll_after"] < cal["cal_nll_before"], cal
    assert cal["cal_ece_after"] < cal["cal_ece_before"], cal

    # 3. Verify strict zero-leakage `id` and `ood` split disjointness on synthetic multi-bench corpus
    with tempfile.TemporaryDirectory(prefix="vdv_train_test_") as td:
        root = Path(td)
        runs = root / "runs"
        tasks = [
            "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
            "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
            "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
            "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        ]
        idx = 0
        for t in tasks:
            for s in (0, 1, 4, 5, 6, 8):
                ok = (s % 2 == 0)
                bench_mod._write_synthetic_episode(
                    runs / f"shard-0/episode-{idx:05d}-r000",
                    ep_id=f"episode-{idx:05d}-r000",
                    task_name=t,
                    init_state=s,
                    status="completed",
                    step_specs=[
                        ("move_by", {"eef_position_delta": [0.1, 0.0, -0.1]}, 0.079, False, 0.50),
                        ("set_gripper", {"gripper": "close"}, 0.025, False, 0.80),
                        ("set_gripper", {"gripper": "open"}, 0.079 if ok else 0.025, ok, 1.0 if ok else 0.90),
                    ],
                    final_msg="Done.",
                )
                idx += 1
        bench_dir = root / "bench"
        bench_mod.build_benchmark([runs], bench_dir, step_sample_every=2)

        id_data = load_vdv_splits([bench_dir], split_mode="id", terminal_repeat=2)
        assert id_data["manifest"]["disjoint_verified"] is True
        assert id_data["manifest"]["privileged_leak_count"] == 0
        assert len(id_data["splits"]["train"]) > 0 and len(id_data["splits"]["cal"]) > 0 and len(id_data["splits"]["test"]) > 0
        assert all(r["init_state"] in (0, 1, 2, 3) for r in id_data["splits"]["train"])
        assert all(r["init_state"] in (4, 5) for r in id_data["splits"]["cal"])
        assert all(r["init_state"] >= 6 for r in id_data["splits"]["test"])

        ood_data = load_vdv_splits([bench_dir], split_mode="ood", terminal_repeat=2)
        assert ood_data["manifest"]["disjoint_verified"] is True
        assert all(r["short_task_name"] in OOD_HOLDOUT_SHORT_TASKS for r in ood_data["splits"]["test"])
        assert all(r["short_task_name"] not in OOD_HOLDOUT_SHORT_TASKS for r in ood_data["splits"]["train"])
        assert all(r["short_task_name"] not in OOD_HOLDOUT_SHORT_TASKS for r in ood_data["splits"]["cal"])

    print("TRAIN_VDV_4B_SELF_TEST_OK: asymmetric FP loss (2.5x), 1-param T calibration (NLL/ECE drop), strict ID & OOD zero-leakage splits verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-dirs", nargs="+", type=Path, help="One or more build_vdv_eval_bench.py output directories")
    ap.add_argument("--model", type=Path, default=Path.home() / "data/neso-verify/runC/models/Qwen3.5-4B")
    ap.add_argument("--output-dir", type=Path, help="Output dir for lora_adapter/, merged_bf16/, calibration.json, train_metrics.json")
    ap.add_argument("--split-mode", choices=("id", "ood"), default="id")
    ap.add_argument("--include-steps", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--terminal-repeat", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--neg-weight", type=float, default=2.5, help="Asymmetric CE weight on terminal/PRF/overrun negatives")
    ap.add_argument("--step-neg-weight", type=float, default=1.5, help="Weight on intermediate step negatives")
    ap.add_argument("--pos-weight", type=float, default=1.0, help="Weight on positive true_success samples")
    ap.add_argument("--json-loss-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.bench_dirs or not args.output_dir:
        ap.error("--bench-dirs and --output-dir are required unless --self-test is set")
    return train_and_calibrate(args)


if __name__ == "__main__":
    raise SystemExit(main())
