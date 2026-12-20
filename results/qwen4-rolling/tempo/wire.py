"""One in-flight request per connection. The actor gets only RGB, arm readings, and the actual prompt."""

import os
import socket
import subprocess
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Remote:
    def __init__(self, script, cmd, python, path, extras=None):
        self.busy = False
        a, b = socket.socketpair()
        try:
            self.proc = subprocess.Popen(
                [
                    str(python),
                    "-u",
                    str(HERE / script),
                    "--sock",
                    str(b.fileno()),
                    *map(str, cmd),
                ],
                pass_fds=(b.fileno(),),
                env={**os.environ, "PYTHONPATH": str(path), **(extras or {})},
            )
            self.conn = Connection(a.detach())
        finally:
            b.close()
        if not self.conn.poll(300):
            self.close()
            raise TimeoutError(script)
        self.meta = self.conn.recv()
        assert self.meta["ready"]

    def send(self, batch, seed):
        assert not self.busy and len(batch) >= 1
        self.busy = True
        self.start = time.perf_counter_ns()
        self.conn.send((batch, seed))

    def ready(self):
        return self.busy and self.conn.poll(0)

    def get(self):
        assert self.busy
        if not self.conn.poll(150):
            raise TimeoutError("actor timeout")
        ans, begin, end = self.conn.recv()
        now = time.perf_counter_ns()
        self.busy = False
        assert self.start <= begin <= end <= now
        return ans, np.array([self.start, begin, end, now], dtype=np.int64)

    def close(self):
        if self.proc.poll() is None:
            try:
                if self.busy:
                    self.get()
                self.conn.send(None)
                self.proc.wait(timeout=12)
            except (
                EOFError,
                BrokenPipeError,
                ConnectionError,
                TimeoutError,
                subprocess.TimeoutExpired,
            ):
                if self.proc.poll() is None:
                    self.proc.terminate()
                self.proc.wait(timeout=15)
        self.conn.close()


def pi(steps=5, chunk=5, batch=1):
    if os.environ.get("OPENPI_LIBERO"):
        assert chunk == 10 and batch == 1
        return Remote(
            "open_actor.py",
            ["--steps", steps],
            os.environ["PI_PY"],
            os.environ["PI_PATH"],
        )
    return Remote(
        "pi_actor.py",
        ["--chunk", chunk, "--steps", steps, "--batch", batch],
        os.environ["PI_PY"],
        os.environ["PI_PATH"],
    )


if __name__ == "__main__":
    p = pi()
    try:
        print(p.meta)
        dummy = {
            "front": np.zeros((256, 256, 3), "u1"),
            "wrist": np.zeros((256, 256, 3), "u1"),
            "hand": np.array([0, 0, 1, 1, 0, 0, 0, 0.02, -0.02]),
            "request": "move the robot",
        }
        outputs = []
        for _ in range(12):
            p.send([dummy], 2026)
            a, t = p.get()
            print(a.shape, np.round((t - t[0]) / 1e6, 2))
            outputs.append(a)
        np.testing.assert_array_equal(outputs, [outputs[0]] * len(outputs))
    finally:
        p.close()
