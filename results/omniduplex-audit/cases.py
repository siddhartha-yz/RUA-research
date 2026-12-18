"""Count evaluation event dependencies, never emit transcripts or answers."""

import argparse
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests

REV = "2c073f829d3b058643badf22ac3abde4ae53d949"
BASE = f"https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/resolve/{REV}/benchmark/"
MANIFEST = "62eec5b89c09bebefa1a397a171eec85a24ff79978b4b880e12b64bbd10aa9c2"
local = threading.local()


def acquire(name, cache):
    file = cache / Path(name).name
    if file.exists():
        return file.read_bytes()
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(6):
        try:
            r = local.session.get(BASE + name, timeout=40)
            if r.status_code == 429:
                time.sleep(max(10, int(r.headers.get("Retry-After", 35))))
            r.raise_for_status()
            json.loads(r.content)
            file.write_bytes(r.content)
            return r.content
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def collect(cache):
    cache.mkdir(exist_ok=True, parents=True)
    raw = acquire("manifest.json", cache)
    assert sha256(raw).hexdigest() == MANIFEST
    index = json.loads(raw)["scenarios"]
    n = len(index)
    assert len({x["id"] for x in index}) == n
    with ThreadPoolExecutor(3) as pool:
        bodies = list(pool.map(lambda row: acquire(row["scenario"], cache), index))
    data_hash = sha256()
    questions = defaultdict(set)
    tasks = defaultdict(set)
    bases = defaultdict(set)
    interrupts = Counter()
    triggers = Counter()
    milestone_types = Counter()
    kinds = Counter()
    qa_cases = 0
    verifier = Counter()
    event_count = 0
    equal = 0
    direct_states = set()
    direct_questions = set()
    direct_bases = set()
    for description, body in zip(index, bodies, strict=True):
        data_hash.update(sha256(body).digest())
        c = json.loads(body)
        assert c["id"] == description["id"]
        state = c["assets"]["env_binding"]["spec"]["state_sha256"]
        bases[description["base_id"]].add(state)
        r = c["rules"]
        events = r["events"]
        milestone_types.update(m["check"] for m in r["milestones"])
        verifier.update(g["verifier"]["kind"] for g in r["goals"].values())
        qa = r["concurrent_events"]
        assert len(qa) <= 1
        qa_cases += bool(qa)
        for edge in qa:
            q = events[edge["event"]]
            assert q["control_op"] == "chat" and q["dialogue_kind"] == "factual_qa"
            assert q["accepted_answers"]
            triggers[edge["trigger"]] += 1
            questions[q["text"]].add(tuple(q["accepted_answers"]))
            tasks[q["text"]].add(c["task_key"])
        edits = 0
        for event in events.values():
            event_count += 1
            equal += event["t_det_sample"] == event["voice_offset_sample"]
            kinds[event.get("dialogue_kind", event["control_op"])] += 1
            if event.get("interrupts_answer"):
                edits += 1
                q = events[event["while_reply_to"]]
                assert q["dialogue_kind"] == "factual_qa"
                op = event["control_op"]
                interrupts[op] += 1
                if op == "set":
                    assert description["paradigm"] == "direct_switch"
                    direct_states.add(state)
                    direct_bases.add(description["base_id"])
                    direct_questions.add(q["text"])
        assert edits <= 1
    assert all(len(h) == 1 for h in bases.values())
    assert kinds["factual_qa"] == qa_cases
    return {
        "revision": REV,
        "manifest_sha256": MANIFEST,
        "sha256_of_concatenated_case_digest_bytes_manifest_order": data_hash.hexdigest(),
        "cases": n,
        "base_ids": len(bases),
        "state_digests": len(set.union(*bases.values())),
        "events": event_count,
        "determination_equals_voice_offset": equal,
        "event_types": kinds,
        "goal_verifiers": verifier,
        "milestones": milestone_types,
        "concurrent_factual_qa_cases": qa_cases,
        "triggers": triggers,
        "verbatim_questions": len(questions),
        "questions_with_exactly_one_distinct_answer_list": sum(
            len(a) == 1 for a in questions.values()
        ),
        "questions_reused_across_tasks": sum(len(s) > 1 for s in tasks.values()),
        "interrupts_answer_cases": sum(interrupts.values()),
        "interrupt_operations": interrupts,
        "direct_switch_interrupt_base_ids": len(direct_bases),
        "direct_switch_interrupt_state_digests": len(direct_states),
        "direct_switch_interrupt_verbatim_questions": len(direct_questions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Re-enable assertions before verifying")
    print(json.dumps(collect(args.cache), indent=2, sort_keys=True))
