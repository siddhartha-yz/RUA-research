"""Paired action-chunk replacements. Raw images, hidden states, controls and poses stay private."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
import uuid
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from corpus import local_inputs
from coverage_replan import make
from coverage_run import get_model
from encode import pack_unfiltered
from grip_query import Observe
from live import cuda
from reaction_run import noise_for, project

N = 60
H = 10


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def displacement(k):
    if k == 8:
        return 0.0, 0.0
    assert 0 <= k < 8
    size = (15 if k < 4 else 30) / np.sqrt(2.0)
    return (float(size * (1 if k % 4 >= 2 else -1)), float(size * (1 if k % 2 else -1)))


def alarm(samples, plan):
    """Return the end of the first qualifying substep in ms, or None."""
    n = 0
    for t, seq in enumerate(samples[: H - 1]):
        if plan[t, 6] > 0:
            break
        for i, b in enumerate(seq):
            n = n + 1 if b else 0
            if n == 10:
                return t * 100 + (i + 1) * 2
    return None


def when(ms):
    return None if ms is None else (int(ms) + 99) // 100


class Worker:
    def __init__(self, a):
        self.a = a
        self.nets = {}
        self.camera = Observe(a.model, a.capture)
        u, v = socket.socketpair()
        self.sim = subprocess.Popen(
            [
                str(a.simulator),
                "-u",
                str(Path(__file__).with_name("revision_world.py")),
                str(v.fileno()),
                str(a.base),
                str(a.lead),
            ],
            pass_fds=(v.fileno(),),
            env={k: x for k, x in os.environ.items() if k != "SGLANG_API_KEY"},
        )
        v.close()
        self.conn = Connection(u.detach())

    def msg(self, *args):
        self.conn.send(args)
        return self.conn.recv()

    def close(self):
        if self.sim.poll() is None:
            try:
                self.conn.send(("exit",))
                self.sim.wait(timeout=40)
            finally:
                if self.sim.poll() is None:
                    self.sim.terminate()
                    self.sim.wait(timeout=30)
        self.conn.close()

    def picture(self, raw, row):
        key = "rp_" + uuid.uuid4().hex
        image = Image.frombuffer("RGB", (400, 200), raw, "raw", "RGB", 0, 1)
        self.camera.request(key, pack_unfiltered(image), row["initial"], row["new"])
        f = self.a.capture / (key + ".npy")
        h = np.load(f, allow_pickle=False)
        assert h.shape == (9, 2048) and np.isfinite(h).all()
        return h

    def head(self, net, h, pose, previous, cmd, age, t):
        local = cuda(local_inputs(pose, previous, cmd))[None]
        eps = self.noise[:, H + self.tick + t : 2 * H + self.tick + t]
        assert eps.shape == (1, H, 7)
        y = net.full(project(net, h), local, cuda([age]), eps)[0].cpu().numpy().copy()
        assert y.shape == (H, 7) and np.isfinite(y).all() and np.max(np.abs(y)) <= 1.0
        return y

    def prepare(self, row, tag, root):
        i = row["i"]
        folder = root / f"{i:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        if tag not in self.nets:
            self.nets[tag] = make(get_model(self.a.base / "fit", tag))
        self.net = self.nets[tag]
        self.tick, prev, cmd, mask, blocked, raw, pose, s = self.msg(
            "start", i, displacement(8)
        )
        self.noise = noise_for(row["id"], 190)
        self.row = row
        self.root = folder
        self.tag = tag
        self.origin_invalid = bool(mask or blocked)
        dst = folder / "initial.npz"
        if dst.is_file():
            with np.load(dst, allow_pickle=False) as z:
                assert int(z["tick"]) == self.tick and str(z["tag"]) == tag
                assert str(z["hash"]) == checksum(raw)
                for k, v in [("pose", pose), ("prev", prev), ("cmd", cmd), ("s", s)]:
                    np.testing.assert_array_equal(z[k], v)
                self.h = z["h"].copy()
                self.first = z["first"].copy()
                np.testing.assert_array_equal(
                    self.first, self.head(self.net, self.h, pose, prev, cmd, 0.0, 0)
                )
        else:
            self.h = self.picture(raw, row)
            self.first = self.head(self.net, self.h, pose, prev, cmd, 0.0, 0)
            np.savez_compressed(
                dst,
                tick=self.tick,
                tag=tag,
                pose=pose,
                prev=prev,
                cmd=cmd,
                s=s,
                hash=checksum(raw),
                h=self.h,
                first=self.first,
            )
        self.pose = pose.copy()
        self.prev = prev.copy()
        self.cmd = cmd.copy()

    def play(self, k, case="keep", at=None, lag=0):
        folder = self.root / f"{k:02d}"
        folder.mkdir(exist_ok=True)
        finish = folder / (case + ".json")
        if finish.is_file():
            res = read(finish)
            assert res["extra"] == at and res["lag"] == lag
            return res
        assert (case == "keep") == (at is None)
        assert at is None or 1 <= at <= 9
        assert 0 <= lag <= 9
        tick, prev, last, mask, blocked, raw, pose, s = self.msg(
            "start", self.row["i"], displacement(k)
        )
        assert tick == self.tick
        for x, y in [(prev, self.prev), (last, self.cmd), (pose, self.pose)]:
            np.testing.assert_array_equal(x, y)
        record = {
            "extra": at,
            "lag": lag,
            "origin_blocked": self.origin_invalid,
            "blocked": bool(mask or blocked or self.origin_invalid),
            "start_touch": bool(mask),
        }
        if record["blocked"]:
            assert at is None
            write(finish, record)
            return record
        actions = []
        poses = [pose]
        states = [s]
        samples = []
        hashes = [checksum(raw)]
        proposals = [self.first]
        stamps = [0]
        schedule = self.first.copy()
        logs = []
        extra = None
        for t in range(N):
            if case == "keep":
                replace = False
            elif case == "yoked":
                replace = t == at
            else:
                # The job's expected time is an assertion only. The sensor
                # history of this branch alone determines the actual call.
                replace = t < H and when(alarm(samples, self.first)) == t
                assert replace == (t == at)
            if replace or (t and t % H == 0):
                vision = not replace or case != "state"
                begin = time.perf_counter_ns()
                h = self.picture(raw, self.row) if vision else self.h
                read_done = time.perf_counter_ns()
                y = self.head(
                    self.net, h, pose, prev, last, 0.0 if vision else t / H, t
                )
                end = time.perf_counter_ns()
                logs.append(
                    {
                        "t": t,
                        "vision": vision,
                        "observe": (read_done - begin) / 1e6,
                        "act": (end - read_done) / 1e6,
                    }
                )
                stamps.append(t)
                proposals.append(y)
                if replace:
                    extra = h
                    # y[j] is for t+j. No attenuation or edited Cartesian controls.
                    if t + lag < H:
                        schedule[t + lag :] = y[lag : H - t]
                else:
                    schedule = y.copy()
            u = schedule[t % H].copy()
            raw, new, x, bits = self.msg("act", u)
            actions.append(u)
            samples.append(bits)
            hashes.append(checksum(raw))
            poses.append(new)
            states.append(x)
            prev, pose, last = pose, new, u
        outcomes = self.msg("score")
        event = alarm(samples, self.first)
        record.update(event=event, score=outcomes, calls=logs)
        assert len(logs) == 5 + int(at is not None)
        assert len(states) == len(poses) == N + 1
        path = folder / (case + ".npz")
        np.savez_compressed(
            path,
            actions=actions,
            poses=poses,
            states=states,
            switches=np.frombuffer(b"".join(samples), np.uint8).reshape(N, 50),
            hashes=hashes,
            plans=proposals,
            stamps=stamps,
            extra=np.empty(0) if extra is None else extra,
        )
        verify_path(folder, case, at, lag, self.first, self.h)
        write(finish, record)
        return record


def verify_path(folder, case, at, lag, first, h):
    with np.load(folder / (case + ".npz"), allow_pickle=False) as r:
        assert np.array_equal(first, r["plans"][0])
        plan = np.concatenate(
            [p for t, p in zip(r["stamps"], r["plans"], strict=True) if t % H == 0]
        )
        if at is not None:
            assert r["stamps"][1] == at and r["extra"].shape == h.shape
            if case == "state":
                np.testing.assert_array_equal(r["extra"], h)
            z = at + lag
            if z < H:
                plan[z:H] = r["plans"][1, lag : H - at]
            z = min(z, H)
            with np.load(folder / "keep.npz", allow_pickle=False) as base:
                for field in ("poses", "states", "hashes", "switches", "actions"):
                    n = z + int(field in ("poses", "states", "hashes"))
                    np.testing.assert_array_equal(r[field][:n], base[field][:n])
                if case != "yoked":
                    assert when(alarm(base["switches"], first)) == at
        np.testing.assert_array_equal(plan, r["actions"])


def log(item):
    return (
        "excluded"
        if item["blocked"]
        else (
            str(item["event"])
            + "/"
            + str(int(item["score"]["lift"]))
            + "/"
            + str(int(item["score"]["second"]))
        )
    )


def dev(w, a, rows):
    for row in (r for r in rows if r["division"] == "train"):
        for tag in ["s8", "w8"]:
            w.prepare(row, tag, a.dest / tag)
            out = w.play(8)
            print("dev", row["i"], tag, log(out), flush=True)


def held(w, a, rows):
    group = [r for r in rows if r["division"] != "train"]
    assert len(group) == 13
    if a.phase == "base":
        for row in group:
            w.prepare(row, a.tag, a.dest)
            items = [w.play(k) for k in range(9)]
            print(
                "base",
                row["i"],
                len([r for r in items if not r["blocked"]]),
                sum(r.get("event") is not None for r in items),
                flush=True,
            )
        return
    slots = {}
    for k in range(9):
        flags = []
        for row in group:
            i = row["i"]
            ref = read(a.dest / f"{i:03d}/{k:02d}/keep.json")
            if not ref["blocked"]:
                flags.append((i, when(ref["event"])))
        assert len(flags) >= 2
        for (i, t), (_, other) in zip(flags, flags[1:] + flags[:1], strict=True):
            slots[(i, k)] = (t, other)
    for row in group:
        i = row["i"]
        w.prepare(row, a.tag, a.dest)
        for k in range(9):
            if (i, k) not in slots:
                continue
            t, other = slots[(i, k)]
            if a.phase == "extra":
                if t is not None:
                    w.play(k, "fresh", t)
                    w.play(k, "state", t)
                if other is not None and other != t:
                    w.play(k, "yoked", other)
                print("extra", i, k, t, other, flush=True)
            elif a.phase == "late" and t is not None and t + a.lag < H:
                w.play(k, f"late{a.lag}", t, lag=a.lag)
                print("late", a.lag, i, k, t, flush=True)


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(1)
    rows = read(a.base / "input/pairs.json")
    a.dest.mkdir(parents=True, exist_ok=True)
    w = Worker(a)
    try:
        if a.phase == "dev":
            dev(w, a, rows)
        else:
            held(w, a, rows)
    finally:
        w.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dev", "base", "extra", "late"])
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--tag", choices=["s8", "w8", "s2", "w2"], default="s8")
    p.add_argument("--lead", type=int, default=6)
    p.add_argument("--lag", type=int, default=2)
    p.add_argument("--model", type=Path, default=os.getenv("Q4"))
    p.add_argument("--simulator", type=Path, default=os.getenv("LP"))
    p.add_argument("--capture", type=Path, default=os.getenv("Q4_JOINT_CAPTURE"))
    main(p.parse_args())
