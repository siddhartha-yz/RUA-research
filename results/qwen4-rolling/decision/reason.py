"""Measure real Qwen4 decoding to a motor decision. Never retain the private scratch text.

The same fixed A-N output alphabet is used. Missing/ambiguous answers fail.
"""

import time
import numpy as np
from PIL import Image
from encode import pack_unfiltered
from commands import options, CODES


def plan_request(initial, latest):
    return (
        "External view on the left, wrist on the right. You are in charge of an arm.\n"
        + f"Initial request: {initial}\n"
        + f"New instruction: {latest}\n"
        "We need the operation immediately AFTER the original item has been returned. "
        "Take all corrections into account. "
        "Which item will you reach for next? Answer only with one capital letter.\n"
        + options()
    )


def generate(agent, image, text, effort, limit):
    e = agent.enc
    start = time.perf_counter()
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    pic = pack_unfiltered(image)
    assert effort in ("off", "low", "high")
    chat = e.tok.apply_chat_template(
        [dict(role="user", content="__question__")],
        add_generation_prompt=True,
        tokenize=False,
        **(
            dict(enable_thinking=False)
            if effort == "off"
            else dict(reasoning_effort=effort)
        ),
    )
    a, b = chat.split("__question__")
    ids = (
        e.chars(a, allow_special=True)
        + e.end[:-1]
        + e.chars("\n" + text, allow_special=False)
        + e.chars(b, allow_special=True)
    )
    assert ids[-1] == (248069 if effort == "off" else 248068)
    sent = time.perf_counter()
    result = agent.s.post(
        agent.url,
        timeout=(5, 150),
        json={
            "input_ids": ids,
            "image_data": [pic],
            "return_prompt_token_ids": True,
            "sampling_params": {
                "max_new_tokens": limit,
                "temperature": 0,
                "skip_special_tokens": False,
            },
        },
    )
    if not result.ok:
        raise RuntimeError(f"status {result.status_code}")
    q = result.json()
    tok = q["output_ids"]
    a = ids.index(248056)
    u = q["prompt_token_ids"]
    assert u[:a] == ids[:a] and u[a + 72 :] == ids[a + 1 :] and len(u) == len(ids) + 71
    end = time.perf_counter()
    finish = effort == "off" or 248069 in tok
    reasoning = (
        0 if effort == "off" else (tok.index(248069) + 1 if finish else len(tok))
    )
    # Discard everything inside the thinking span. Do not mine it for a guessed code.
    after = tok[reasoning:]
    code = -1
    if finish:
        answer = e.tok.decode(after, skip_special_tokens=True).strip()
        if answer in list(CODES):
            code = CODES.index(answer)
    return dict(
        code=code,
        effort=effort,
        finished=finish,
        reason_tokens=reasoning,
        total=len(tok),
        answer_tokens=len(after),
        ms=(end - start) * 1000,
        api_ms=(end - sent) * 1000,
        prompt=len(u),
    )


if __name__ == "__main__":
    import sys
    from client import Agent

    a = Agent()
    text = plan_request(
        "Put the butter in the basket.",
        "Return the butter. These are the three items on a shopping list: milk, cream cheese, orange juice. "
        "Exchange the first and the second entries. Then exchange the first and the third entries. "
        "Deliver the final third entry into the basket.",
    )
    im = Image.open(sys.argv[1]).convert("RGB")
    for e in ("off", "low", "high"):
        print(generate(a, im, text, e, 512), flush=True)
