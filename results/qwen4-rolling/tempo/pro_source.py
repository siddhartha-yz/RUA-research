"""Bind the task to the recorded GPT-6 Astra input, independently of its score.

Read only public CC BY 4.0 Agent-as-Policy metadata. Do not load any actions,
messages or reference imagery into a policy. The policy runner never takes the
results file. Verify each external BDDL and initial-state digest before use.
"""

import argparse
import gzip
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

from astra_source import DIGESTS, SOURCE, TASKS

REV = "c86fc3b8293185a6f373677018ff3e37f8391602"
REPO = "eafdb809426b13153aa1e4c42d6601844217dfec"
HF = "https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/" + REV + "/"
CREDIT = "Adapted from Agent as Policy, Simulation Episodes, CC BY 4.0. Selected instructions and metadata only."
SUITES = tuple("libero_goal_" + s for s in ("lan", "swap", "object", "task"))


def validate(path, tag):
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == tag, path


def starts(root, row):
    """Read the one f8 payload in the pinned archives, without unpickling."""
    import numpy as np

    path = root / row["meta"]["init"]
    validate(path, row["meta"]["init_sha256"])
    with zipfile.ZipFile(path) as z:
        member = z.getinfo("archive/data.pkl")
        assert member.file_size == 31752
        data = z.read(member)
    ops = list(pickletools.genops(data))
    assert [a for o, a, _ in ops if o.name == "BININT1"] == [0, 1, 50, 79, 3, 0]
    assert [a for o, a, _ in ops if o.name == "SHORT_BINUNICODE"][-2:] == ["f8", "<"]
    (body,) = (a for o, a, _ in ops if o.name == "BINBYTES")
    assert len(body) == 31600
    states = np.frombuffer(body, dtype="<f8").reshape(50, 79).copy()
    assert np.isfinite(states).all()
    for case, arm in row["arms"].items():
        np.testing.assert_allclose(
            states[int(case), 1:8], arm, atol=0.000000501, rtol=0
        )
    return states


def inputs(root, files, scores=False):
    tasks = {}
    timings = []
    for i, tag in enumerate(DIGESTS):
        p = root / f"collect-{i:04d}.jsonl.gz"
        assert hashlib.sha256(p.read_bytes()).hexdigest().startswith(tag)
        with gzip.open(p) as f:
            for line in f:
                trial = json.loads(line)
                x = trial["official_result"]
                suite, task = x["suite"], x["task_id"]
                if suite not in SUITES or task not in TASKS:
                    continue
                case = x["init_index"]
                assert x["variant"] == "libero-pro" and case in range(10)
                assert trial["episode"]["instruction"] == x["instruction"]
                assert (
                    trial["launch"]["model"] == "gpt-6-astra"
                    and trial["launch"]["effort"] == "high"
                )
                b = x["benchmark"]
                assert (
                    b["source"]["commit"] == REPO
                    and b["source"]["hf_data"]["revision"] == REV
                )
                assert x["wait_steps"] == 10 and b["protocol"]["control_freq_hz"] == 20
                assert not b["known_issues"], (suite, task, b["known_issues"])
                key = f"{suite}/{task}"
                spec = {
                    "suite": suite,
                    "number": task,
                    "instruction": x["instruction"],
                    "filename_language": x["instruction_task_language"],
                    "name": x["task_name"],
                    "seed": x["seed"],
                }
                for name in ("bddl_loaded", "init"):
                    rel = b["files"][name].split("libero/libero/")[-1]
                    assert rel in (
                        f"bddl_files/{suite}/{x['task_name']}.bddl",
                        f"init_files/{suite}/{x['task_name']}.pruned_init",
                    )
                    spec[name] = rel
                    spec[name + "_sha256"] = b["files"][name + "_sha256"]
                    if key not in tasks:
                        validate(files / rel, spec[name + "_sha256"])
                if key not in tasks:
                    tasks[key] = {"meta": spec, "arms": {}}
                assert tasks[key]["meta"] == spec, (key, case, spec)
                assert case not in tasks[key]["arms"]
                tasks[key]["arms"][case] = b["robot_start"]["arm_qpos_from_init_state"]
                if not scores:
                    continue
                m = trial["episode_metrics"]
                assert x["evaluated"] and not m["infrastructure_failure"]
                assert (
                    x["steps_used"] == m["low_level_actions"]
                    and abs(m["control_time_s"] - x["steps_used"] / 20) < 1e-6
                )
                assert x["first_success_step"] == (
                    x["steps_used"] if x["success"] else None
                )
                timings.append(
                    {
                        "task": key,
                        "case": case,
                        "trial": trial["episode_id"],
                        "steps": x["steps_used"],
                        "success": x["success"],
                        "budget": x["step_lim"],
                        "wall_s": round(m["wall_duration_s"], 6),
                        "motor_s": round(m["control_time_s"], 6),
                        "calls": m["tool_requests"],
                    }
                )
    assert len(tasks) == 20 and all(
        set(d["arms"]) == set(range(10)) for d in tasks.values()
    )
    result = {
        "source": SOURCE,
        "asset_revision": REV,
        "source_revision": REPO,
        "credit": CREDIT,
    }
    if scores:
        result["credit"] = (
            "Adapted from Agent as Policy, Simulation Episodes, CC BY 4.0. "
            "Selected numeric results and episode identifiers. Times rounded to six decimals."
        )
        result["license"] = "https://creativecommons.org/licenses/by/4.0/"
        result.update(rows=sorted(timings, key=lambda r: (r["task"], r["case"])))
    else:
        result.update(cases=tasks)
    return result


def download(spec, folder):
    import urllib.request

    data = json.loads(spec.read_bytes())
    assert data["asset_revision"] == REV and data["source"] == SOURCE
    for row in data["cases"].values():
        for name in ("bddl_loaded", "init"):
            meta = row["meta"]
            rel = meta[name]
            assert not rel.startswith("/") and ".." not in rel and rel.count("/") == 2
            path = folder / rel
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(HF + rel, timeout=60) as f:
                    body = f.read(1024**2)
                assert hashlib.sha256(body).hexdigest() == meta[name + "_sha256"]
                path.write_bytes(body)
            validate(path, meta[name + "_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("files", type=Path)
    p.add_argument("--metadata", type=Path)
    p.add_argument("--scores", action="store_true")
    a = p.parse_args()
    if a.metadata:
        data = inputs(a.metadata, a.files, a.scores)
        a.spec.write_text(
            json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n"
        )
        print(
            len(data.get("cases", data.get("rows"))),
            hashlib.sha256(a.spec.read_bytes()).hexdigest(),
        )
    else:
        assert not a.scores
        download(a.spec, a.files)
