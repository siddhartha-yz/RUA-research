"""只读材料审计。默认仅读取训练索引、两份 manifest 和评测配置。"""

import argparse
import collections
import hashlib
import json
import pathlib
import re
import statistics
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument(
    "--cache", type=pathlib.Path, default=pathlib.Path(".cache/duplex-public-audit")
)
args = parser.parse_args()
args.cache.mkdir(exist_ok=True, parents=True)
sources = {}


def read(repo, revision, name):
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
    f = args.cache / (revision + "-" + name.replace("/", "-"))
    if not f.exists():
        with urllib.request.urlopen(url, timeout=90) as resp:
            data = resp.read()
        f.write_bytes(data)
    data = f.read_bytes()
    sources[url] = hashlib.sha256(data).hexdigest()
    return data


def du(name):
    return read(
        "habaniu/Libero-OmniDuplex", "2c073f829d3b058643badf22ac3abde4ae53d949", name
    )


train = json.loads(du("demonstrations/manifest.json"))
test = json.loads(du("benchmark/manifest.json"))
cfg = du("benchmark/eval_profile_v1.yaml").decode()
e = train["episodes"]
s = test["scenarios"]
eid = {i["id"]: i for i in e}
assert len(eid) == len(e)
assert len({x["id"] for x in s}) == len(s)
for p in train["pairs"]:
    pair = [eid[p["branches"][i]] for i in ("reference", "intervention")]
    assert all(i["family_id"] == p["family_id"] for i in pair)
hist = collections.Counter
out = {
    "n_train": len(e),
    "n_train_families": len({i["family_id"] for i in e}),
    "n_pairs": len(train["pairs"]),
    "pair_types": hist(i["paradigm"] for i in train["pairs"]),
    "n_pairs_with_prefix_hashes": sum(
        bool(i["fork"]["prefix_sha256"]) for i in train["pairs"]
    ),
    "train_suite": hist(i["scene"]["suite"] for i in e),
    "n_test": len(s),
    "n_base": len({i["base_id"] for i in s}),
    "cases_per_base": hist(hist(i["base_id"] for i in s).values()),
    "cases_per_workflow": hist(i["source_program"] for i in s),
    "groups_voice_wording_script": hist(
        "/".join(i["group"][k] for k in ("voice", "wording", "script")) for i in s
    ),
    "clock": [
        line.strip()
        for line in cfg.splitlines()
        if re.match(
            r"  (sim_physics_step_hz|freeze_sim_during_inference|record_wall_time_telemetry|handover_slice_s):",
            line,
        )
    ],
    "latency_anchor": test["latency_anchor"],
}
for k in ["task_key", "source_program"]:
    a = {i[k] for i in e}
    b = {i[k] for i in s}
    out[k] = {"train": len(a), "test": len(b), "shared": len(a & b)}
out["test_paradigm"] = hist(i["paradigm"] for i in s)
out["test_base_paradigm"] = hist({i["base_id"]: i["paradigm"] for i in s}.values())
pair_families = {p["family_id"] for p in train["pairs"]}
source_to_family = collections.defaultdict(set)
family_to_source = collections.defaultdict(set)
for i in e:
    origin = (i["task_key"], i["scene"]["demo_id"])
    source_to_family[origin].add(i["family_id"])
    family_to_source[i["family_id"]].add(origin)
out["family_structure"] = {
    "n_pair_families": len(pair_families),
    "training_episodes_by_group": hist(i["source_program"].split("/")[0] for i in e),
    "paired_family_episodes_by_group": hist(
        i["source_program"].split("/")[0] for i in e if i["family_id"] in pair_families
    ),
    "n_task_demo_keys": len(source_to_family),
    "task_demo_keys_with_multiple_families": sum(
        len(v) > 1 for v in source_to_family.values()
    ),
    "max_families_per_task_demo": max(map(len, source_to_family.values())),
    "max_task_demo_keys_per_family": max(map(len, family_to_source.values())),
}
windows = du("demonstrations/windows.jsonl")
categories = hist()
layout = hist()
total = 0
counts = hist()
for line in windows.splitlines():
    row = json.loads(line)
    assert row["episode_id"] in eid
    categories[row["coarse_category"]] += 1
    layout[str((row["decision_tick"] % 10, row["horizon_steps"]))] += 1
    counts[row["episode_id"]] += 1
    total += 1
out["indexed_windows"] = {
    "n": total,
    "episodes": len(counts),
    "layout_mod10_horizon": layout,
    "coarse": categories,
}
pairs = train["pairs"]
out["fork_tick_mod10"] = hist(p["fork"]["physics_fork_tick"] % 10 for p in pairs)
out["fork_delta_seconds_median_only_not_reaction_time"] = {
    k: round(
        statistics.median(
            p["fork"]["physics_fork_tick"] / 10 - p["fork"]["audio_fork_sample"] / 24000
            for p in pairs
            if p["paradigm"] == k
        ),
        4,
    )
    for k in sorted(out["pair_types"])
}
out["cache_GiB_for_2048_BF16"] = {
    n: round(total * 2048 * 2 * n / 2**30, 2) for n in (32, 64, 128, 256, 512)
}
out["sha256"] = sources
print(json.dumps(out, indent=2, ensure_ascii=False))
