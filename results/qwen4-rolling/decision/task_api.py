"""Single-stream interface between the controller and the private Qwen process.

JSON, no deserialization of native objects. Only two texts, RGB, proprioception
and the agent's own previous codes are allowed to cross the boundary.
"""

import base64
import json
import os
from pathlib import Path
import socket
import struct
import time
import numpy as np
from commands import progress, CODES, WORDS, options


def question(initial, latest, gap, last, record):
    if not record or record[-1] == 10:
        return progress(initial, latest, gap, last)
    name = WORDS[record[-1]]
    status = (
        f"gripping the {name}"
        if last == "close" and 12 < gap < 73
        else "grip unconfirmed"
    )
    return (
        f"History:\nUser: {initial}\nRobot picked up the original product.\n"
        f"User then said: {latest}\n"
        f"Actions already completed: original product returned. Then reached for {name}. "
        f"Status: {status}, gap {gap:.0f} mm.\n"
        "Respect the latest request. A replacement item inherits the requested destination "
        "unless the user changed it. Do not repeat a completed return. "
        "What should the robot do NOW? Reply with one letter only.\n" + options()
    )


def send(s, x):
    b = json.dumps(x, allow_nan=False).encode()
    assert len(b) < 500000
    s.sendall(struct.pack("!I", len(b)) + b)


def receive(s):
    def read(n):
        pieces = []
        while n:
            chunk = s.recv(n)
            if not chunk:
                raise EOFError("Truncated reply")
            pieces.append(chunk)
            n -= len(chunk)
        return b"".join(pieces)

    n = struct.unpack("!I", read(4))[0]
    assert 0 < n < 500000
    return json.loads(read(n))


def ask(w, rgb, initial, latest, gap, last, record, forecast=None):
    start = time.perf_counter()
    assert rgb.shape == (200, 400, 3) and rgb.dtype == np.uint8
    payload = dict(
        initial=initial,
        latest=latest,
        gap=float(gap),
        last=last,
        record=list(record),
        rgb=base64.b64encode(rgb.tobytes()).decode("ascii"),
    )
    if forecast is not None:
        assert forecast in ("off", "low", "high") and tuple(record) == (10,)
        payload["forecast"] = forecast
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(165)
        s.connect(str(w / "answer.sock"))
        send(s, payload)
        out = receive(s)
    out["elapsed_ms"] = 1000 * (time.perf_counter() - start)
    assert 0 <= out["code"] < len(CODES) or out["code"] == -1 and "finished" in out
    return out


def serve(agent, w, decide):
    assert w.is_dir() and not w.stat().st_mode & 0o077
    dest = w / "answer.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(str(dest))
        try:
            srv.listen(16)
            print("Ready", flush=True)
            while True:
                with srv.accept()[0] as c:
                    c.settimeout(100)
                    data = receive(c)
                    assert set(data) - {"forecast"} == {
                        "initial",
                        "latest",
                        "gap",
                        "last",
                        "record",
                        "rgb",
                    }
                    rgb = np.frombuffer(
                        base64.b64decode(data.pop("rgb"), validate=True), np.uint8
                    ).reshape(200, 400, 3)
                    output = decide(agent, rgb, data)
                    try:
                        send(c, output)
                    except BrokenPipeError:
                        print("expired request", flush=True)
        finally:
            dest.unlink(missing_ok=True)


def frozen(agent, rgb, data):
    q = question(**data)
    out = agent.call(rgb, q)
    return {k: out[k] for k in ("code", "conf", "unconstrained", "api_ms")}


if __name__ == "__main__":
    from client import Agent

    serve(Agent(), Path(os.environ["Q4_DECISION_WORK"]), frozen)
