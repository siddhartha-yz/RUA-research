"""Recompute the readout summaries from numeric, anonymized public observations."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def result(values, groups):
    # Rebuild the groups after every subset. Both orders of a verb pair stay together.
    q = np.asarray(values, dtype=float)
    g = np.unique(groups, return_inverse=True)[1]
    assert len(q) == len(g) > 0 and np.all(np.isfinite(q))
    n = 1 + max(g)
    w = np.random.default_rng(4049).multinomial(n, np.full(n, 1 / n), size=5000)
    counts = w @ np.bincount(g, minlength=n).astype(float)
    sums = w @ np.bincount(g, weights=q, minlength=n)
    lo, hi = np.percentile(sums / counts, [2.5, 97.5])
    return [
        len(q),
        int(n),
        round(float(q.sum()), 4),
        *[round(float(x) * 100, 2) for x in [q.mean(), lo, hi]],
    ]


def metrics(rows, key="space", parent=None):
    if parent is None:
        parent = rows
    groups = np.array([x["source"] for x in parent])
    d = np.array([x[key] for x in rows])
    assert d.shape == (len(rows), 2) and np.isfinite(d).all()
    u, v = d.T
    better = np.sign(v - u)
    first = np.sign(u)
    second = np.sign(v)
    y = np.array([x["answer"] for x in rows])
    assert np.isin(y, [-1, 0, 1]).all()
    correct = y == [0, 1]
    both = correct.all(axis=1)
    heads = np.array([x["exact_word"] for x in rows])
    top = collections.Counter(i for q in rows for i in q["top"])
    return {
        "top": dict(sorted(top.items())),
        "up_tied_down": [int((better == i).sum()) for i in (1, 0, -1)],
        "up_with_half_ties": result((1 + better) / 2, groups),
        "first_token_both": result((first < 0) & (second > 0), groups),
        "first_token_same": int((first * second > 0).sum()),
        "first_token_swapped": int(((first > 0) & (second < 0)).sum()),
        "any_ties": int((first * second == 0).sum()),
        "first_token_per_request": result(
            ((1 - first) / 2 + (1 + second) / 2).reshape(-1) / 2, groups
        ),
        "answer_right_wrong_other": [
            int(correct.sum()),
            int((y == [1, 0]).sum()),
            int((y == -1).sum()),
        ],
        "answer_both": result(both, groups),
        "answer_both_verbatim": result((heads == [0, 1]).all(axis=1), groups),
    }


def summarize(data):
    side = data["sidecar"]
    assert side["dropped"] == side["max_error_old"] == side["max_error_toggle"] == 0
    for k in (
        "features_exact",
        "same_raw_token",
        "monitor_on_equal_off",
        "monitor_on_equal_after_off",
        "monitor_on_equal_archive",
    ):
        assert side[k] == side["n"] == 14
    rows = data["pairs"]
    assert len(rows) == 106 and len({x["source"] for x in rows}) == 73
    source = np.array([x["source"] for x in rows])
    action = np.array([x["motion"] for x in rows])
    assert action.shape == (106, 3) and np.isin(action, [-1, 1]).all()
    wins = action > 0
    assert wins.sum(0).tolist() == [47, 50, 53]
    raw = np.array([x["space"] for x in rows])
    up = np.sign(raw[:, 1] - raw[:, 0])
    both = np.array([x["answer"] == [0, 1] for x in rows])
    episodes = data["episodes"]
    assert [x["index"] for x in episodes] == [3, 7, 12, 13, 14, 16, 17]
    traces = data["milk"]
    assert len(traces) == 130 and [t["j"] for t in traces] == list(range(130))
    returns = [a for r in rows for a in r["return_then_move"] if a is not None]
    assert len(returns) == 116
    summary = {
        "explicit_return_then_place": [returns.count(i) for i in (0, 1, -1)],
        "verified": data["verified"],
        "episode_tops": data["episode_tops"],
        "named_episodes": {
            "both_answer": sum(x["answer"] == [0, 1] for x in episodes),
            "new_answer": sum(x["answer"][1] == 1 for x in episodes),
            "old_answer": sum(x["answer"][0] == 0 for x in episodes),
            "new_reached": sum(x["new"] for x in episodes),
            "new_touched": sum(x["touch"] is not None for x in episodes),
            "free_both": sum(x["free_start"] == [0, 1] for x in episodes),
        },
        "milk_answers": [[t["j"], t["answer"]] for t in traces if "answer" in t],
        "top_milk": dict(collections.Counter(t["top"] for t in traces)),
        "milk_cream_tie_outranks": [
            sum(t["rank"][0] < t["rank"][1] for t in traces),
            sum(t["rank"][0] > t["rank"][1] for t in traces),
            sum(t["rank"][0] == t["rank"][1] for t in traces),
        ],
        "main": metrics(rows),
        "bare": metrics(rows, "bare"),
        "float": metrics(rows, "fp"),
        "intact": metrics([x for x in rows if x["intact"]]),
        "action_pairing": [result(w, source) for w in wins.T],
        "action_all19_when_raw_up": result(wins[up > 0, 2], source[up > 0]),
        "action_all19_when_not_raw_up": result(wins[up <= 0, 2], source[up <= 0]),
        "action_when_both_named": [result(w[both], source[both]) for w in wins.T],
        "action_when_not_both_named": [result(w[~both], source[~both]) for w in wins.T],
    }
    if "control" in data:
        counts = data["control"]
        assert (
            counts["sim_states_exact"] == 651
            and counts["robot_states_including_final_exact"] == 131
        )
        assert counts["sampled_full_feature_matches"] == 20
        assert all(
            counts[k] == 130
            for k in [
                "actions_exact",
                "states_exact",
                "last_exact",
                "digests_exact",
                "exact_native_logits",
            ]
        )
        assert all(t["rank"][0] > 1 and t["rank"][1] > 1 for t in traces)
        live = np.array([t["live_answer"] for t in traces])
        clock = np.array([[t["command_ms"], t["response_ms"]] for t in traces])
        assert np.isin(live, [-1, 0, 1]).all() and np.all(clock > 0)
        assert (clock[:, 0] < clock[:, 1]).tolist() == [
            t["before_response"] for t in traces
        ]
        summary.update(
            control=counts,
            live_answers=[int((live == k).sum()) for k in (0, 1, -1)],
            sent_before_reply=int((clock[:, 0] < clock[:, 1]).sum()),
            command_response_ms_p50_p95=np.round(
                np.percentile(clock, [50, 95], axis=0), 2
            ).tolist(),
            live_matches_sample=sum(
                t["answer"] == t["live_answer"] for t in traces if "answer" in t
            ),
        )
    if "verbs" in rows[0]:
        pairs = [v for x in rows for v in x["verbs"]]
        parents = [x for x in rows for _ in range(2)]
        assert len(pairs) == 212
        paired = np.array([x["space"] for x in pairs])
        up_v = np.sign(paired[:, 1] - paired[:, 0]).reshape(-1, 2)
        ok_v = np.array([x["answer"] == [0, 1] for x in pairs]).reshape(-1, 2)
        assert len(summary["milk_answers"]) == 20
        stats = data["verified"]
        assert stats["vocab_exact"] == stats["top_same"] == 240 + 443
        assert stats["all_rows_fp32"] == 28 and stats["all_rows_at_saved_fp16"] == 212
        assert stats["extra_milk_last_row_exact"] == 19
        summary.update(
            verbs=metrics(pairs, parent=parents),
            verbs_bare=metrics(pairs, "bare", parents),
            verbs_both_orders_up=result((up_v > 0).all(axis=1), source),
            verbs_both_orders_named=result(ok_v.all(axis=1), source),
            verbs_minus_original_shift_pp=result((up_v.mean(1) - up) / 2, source),
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="?", type=Path, default=HERE / "same_h_rows.json")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    obj = summarize(json.loads(args.data.read_text()))
    text = json.dumps(obj, allow_nan=False, indent=1) + "\n"
    if args.save:
        args.save.write_text(text)
    elif args.data == HERE / "same_h_rows.json":
        assert json.loads(text) == json.loads(
            (HERE / "same_h_results.json").read_text()
        )
        print("All archived summaries match.")
    else:
        print(text, end="")
