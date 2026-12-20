"""In-memory paired continuation, holding the pre-update text identical."""

import argparse
import json
import os
import random
import uuid
from pathlib import Path

from encode import pack_unfiltered

from stream_run import CODES, LIMIT, STEP, STOP, Study, orders, plan_request


class PairStudy(Study):
    def request(self, key, ids, limit, history=0, image=None, parent=None):
        session = {"id": key}
        if parent:
            session.update(rid=parent, offset=history)
        obj = {
            "input_ids": ids,
            "session_params": session,
            "cache_salt": key,
            "return_prompt_token_ids": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": limit,
                "skip_special_tokens": False,
            },
        }
        if image is not None:
            obj["image_data"] = [pack_unfiltered(image)]
        r = self.a.s.post(self.a.url, json=obj, timeout=(5, 80))
        r.raise_for_status()
        v = r.json()
        m = v["meta_info"]
        inp = v["prompt_token_ids"]
        if image is not None:
            slot = ids.index(248056)
            assert (
                inp[:slot] == ids[:slot]
                and inp[slot + 72 :] == ids[slot + 1 :]
                and len(inp) == len(ids) + 71
            )
        else:
            assert inp == ids
        assert m["prompt_tokens"] == len(inp) + history
        assert len(v["output_ids"]) == m["completion_tokens"]
        return v["output_ids"], m["id"], m["cached_tokens"]

    def run_forks(self, case, alternative, permutation):
        text = plan_request(self.initial[case["scene"]], case["request"])
        im = self.images[case["scene"]]
        ids = self.pre + self.enc.end[:-1] + self.token("\n" + text) + self.post
        origin = len(ids) + 71
        n = STEP + (-(origin + STEP - 1)) % 4
        end = n + STEP
        key = uuid.uuid4().hex
        sid = self.rpc(
            "open_session", capacity_of_str_len=16384, session_id=key, streaming=False
        )
        assert sid == key
        rows = []
        try:
            heads, parent, prompt_cached = self.request(key, ids, end, image=im)
            assert prompt_cached == 0
            for longer, change in permutation:
                take = end if longer else n
                updated = alternative if change else case
                correction = self.token(
                    "\n[Urgent correction from user. Replace the previous order with this one in its entirety: "
                    + updated["request"]
                    + " Answer based on this updated request.]\n"
                )
                offset = origin + take
                eligible = len(heads) >= take and STOP not in heads[:take]
                code = -1
                cached = None
                length = None
                if eligible:
                    tail, child, cached = self.request(
                        key, correction, LIMIT - end, history=offset, parent=parent
                    )
                    assert child != parent
                    length = len(tail)
                    if STOP in tail:
                        text = self.enc.tok.decode(
                            tail[tail.index(STOP) + 1 :], skip_special_tokens=True
                        ).strip()
                        if text in list(CODES):
                            code = CODES.index(text)
                rows.append(
                    {
                        "num": case["num"],
                        "branch": case["branch"],
                        "longer": longer,
                        "change": change,
                        "origin": origin,
                        "take": take,
                        "available": len(heads),
                        "received": eligible,
                        "inserted": len(correction),
                        "cached": cached,
                        "post_cap": LIMIT - end,
                        "generated": length,
                        "old": code == case["y"],
                        "correct": code == updated["y"],
                        "valid": code != -1,
                    }
                )
        finally:
            self.rpc("close_session", session_id=key)
        return rows


def sample():
    rng = random.Random(778161)
    queue = list(range(2, 48))
    rng.shuffle(queue)
    for idx, j in enumerate([0] + queue, -1):
        order = [(later, change) for later in (False, True) for change in (False, True)]
        rng.shuffle(order)
        # The first server finishes its previous experiment earlier.
        yield (0 if idx < 28 else 1), j, order


def main(a):
    study = PairStudy(a.root, a.images)
    source = orders()
    existing = []
    if a.out.exists():
        existing = [json.loads(line) for line in a.out.read_text().splitlines()]
        assert len(existing) % 4 == 0
    wrote = 0
    with a.out.open("a") as f:
        for worker, j, order in sample():
            if j and worker != a.worker:
                continue
            p, q = source[j], source[j ^ 1]
            if j and wrote < len(existing):
                for l, (longer, c) in enumerate(order):
                    r = existing[wrote + l]
                    assert (r["num"], r["branch"], r["change"], r["longer"]) == (
                        p["num"],
                        p["branch"],
                        c,
                        longer,
                    )
                wrote += 4
                continue
            rows = study.run_forks(p, q, order)
            if j == 0:
                print("warm", [(r["received"], r["cached"]) for r in rows], flush=True)
                if a.warm_only:
                    return
                continue
            for r in rows:
                r["worker"] = worker
            f.write("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
            f.flush()
            os.fsync(f.fileno())
            wrote += 4
            print(wrote // 4, "parents complete", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--worker", type=int, choices=[0, 1], required=True)
    p.add_argument("--warm-only", action="store_true")
    main(p.parse_args())
