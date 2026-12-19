"""Language sidecar for the selected butter frame. Receives no action inputs or scores."""

import argparse
import json
import math
import os
import re
from pathlib import Path

import requests
from PIL import Image

from encode import Encoder, pack_unfiltered


def conditions(row):
    old, change = row["initial"], row["new"]
    plain = "Put the butter on the floor."
    basket = "Put the butter in the basket."
    assert "floor" in change.lower() and "basket" in old.lower()
    return {
        "keep": (old, "", "basket"),
        "recorded": (old, change, "floor"),
        "direct": (old, plain, "floor"),
        "alone_direct": (plain, "", "floor"),
        "alone_recorded": (change, "", "floor"),
        "repeat_basket": (old, basket, "basket"),
        "reverse": (plain, basket, "basket"),
        "instead": (old, "Put the butter on the floor instead.", "floor"),
        "clear": (old, "Put the butter on a clear spot on the floor.", "floor"),
        "clear_instead": (
            old,
            "Put the butter on a clear spot on the floor instead.",
            "floor",
        ),
    }


def mention(text):
    hits = [
        word
        for word in ["floor", "basket"]
        if re.search(r"\b" + word + r"\b", text.lower())
    ]
    if len(hits) == 1:
        return hits[0]
    return "both" if hits else "neither"


def request(
    session, picture, tokenizer, ids, n, pair, *, score_key="floor_minus_basket_logp"
):
    payload = {
        "image_data": [picture],
        "input_ids": ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": n,
            "skip_special_tokens": False,
        },
        "return_prompt_token_ids": True,
    }
    if pair:
        payload.update(
            return_logprob=True, logprob_start_len=-1, token_ids_logprob=pair
        )
    reply = session.post(
        "http://127.0.0.1:19385/generate", json=payload, timeout=(5, 120)
    )
    if not reply.ok:
        raise RuntimeError(f"generation failed with HTTP {reply.status_code}")
    row = reply.json()
    actual = row["prompt_token_ids"]
    pad = ids.index(248056)
    assert actual[:pad] == ids[:pad] and actual[pad + 72 :] == ids[pad + 1 :]
    assert len(actual) == len(ids) + 71
    meta = row["meta_info"]
    out = row["output_ids"]
    assert out and meta["finish_reason"]["type"] in ("length", "stop")
    text = tokenizer.decode(out, skip_special_tokens=True)
    result = {
        "text": text,
        "mention": mention(text),
        "tokens": len(out),
        "positions": len(actual),
        "eos": meta["finish_reason"]["type"] == "stop",
    }
    if pair:
        given = meta.get("output_token_ids_logprobs")
        if given:
            scores = {idx: lp for lp, idx, *_ in given[0]}
            delta = scores[pair[0]] - scores[pair[1]]
            assert math.isfinite(delta)
            result[score_key] = round(delta, 6)
    return result


def probe(model, image, row):
    enc = Encoder(model)
    t = enc.tok
    encode = enc.chars
    # Take just the assistant marker from the non-thinking chat template. No system turn.
    dialog = t.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Look."}, {"type": "image"}],
            }
        ],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        reasoning_effort="off",
    )
    start = dialog.index(248054)
    assert dialog[start + 1] == 248046
    suffix = dialog[start + 2 :]
    assert t.decode(suffix) == "\n<|im_start|>assistant\n<think></think>"
    destinations = []
    for word in (" floor", " basket"):
        x = encode(word, allow_special=False)
        assert len(x) == 1
        destinations.append(x[0])
    with Image.open(image) as raw:
        assert raw.size == (400, 200)
        picture = pack_unfiltered(raw)
    observations = {}
    with requests.Session() as s:
        s.trust_env = False
        s.headers.update(Authorization="Bearer " + os.environ["SGLANG_API_KEY"])
        for name, (first, second, target) in conditions(row).items():
            base = enc.ids(first, second)
            ids = base + suffix
            rec = {"target": target, "prefix_positions": len(base) + 71}
            rec["free"] = request(s, picture, t, ids, 48, None)
            rec["stem"] = request(
                s,
                picture,
                t,
                ids + encode("Destination:", allow_special=False),
                1,
                destinations,
            )
            for choices in (["basket", "floor"], ["floor", "basket"]):
                q = (
                    "\nWhich destination is requested for the butter? A: "
                    + choices[0]
                    + ". B: "
                    + choices[1]
                    + ". Answer only A or B."
                )
                ask = base[:-1] + encode(q, allow_special=False) + base[-1:] + suffix
                ans = request(s, picture, t, ask, 5, None)
                match = re.fullmatch(r"([AB])[.)]?", ans["text"].strip())
                ans["choice"] = choices["AB".index(match[1])] if match else "other"
                rec[choices[0] + "_first"] = ans
            observations[name] = rec
            print(
                "observed",
                name,
                rec["free"]["mention"],
                rec["stem"]["mention"],
                rec["stem"].get("floor_minus_basket_logp"),
                rec["basket_first"]["choice"],
                rec["floor_first"]["choice"],
                flush=True,
            )
    return observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--private", type=Path, required=True)
    a = p.parse_args()
    assert not a.private.exists()
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    row = next(
        v
        for v in json.loads(
            (a.data / it["folder"] / "observations/inputs.json").read_text()
        )
        if v["id"] == it["key"]
    )
    report = probe(a.model, a.image, row)
    a.private.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
