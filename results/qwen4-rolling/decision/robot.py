"""Control-side code. There is no simulator, task key, answer text or contact test here.

The caller supplies the pixel arrays, seven robot pose components, jaw opening
and past issued commands. All linguistic conditioning goes through ask().
"""

import time
import numpy as np
import torch
from servo import Servo, remembered_pose
from locate import images, restore
from task_api import ask


class Camera:
    def __init__(self, weights):
        self.model = restore(weights, "cpu")
        self.reset()

    def reset(self):
        self.memory = []

    @torch.inference_mode()
    def observe(self, image, tick):
        crop = images(image[None]).copy()
        xy, s, _ = self.model(torch.from_numpy(crop))
        self.memory.append((tick, xy[0].numpy(), s[0].numpy()))

    def where(self, code):
        frame = max(self.memory, key=lambda q: q[2][code])
        t, xy, conf = frame
        return dict(t=int(t), mm=xy[code].tolist(), s=float(conf[code]))


class Robot:
    def __init__(self, servo, seed, camera, profile="align"):
        self.servo = Servo(servo, seed, profile)
        self.camera = Camera(camera)

    def start(self, past, issued):
        self.servo.active = False
        self.pick = remembered_pose(past, issued)
        self.camera.reset()
        self.done = False
        self.grip = float(np.sign(issued[-1, 6]))
        self.record = []
        self.log = []
        self.note = ""
        self.waiting = False
        self.needs = True

    def halt(self, reason):
        self.done = True
        self.note = reason

    def look(self, rgb, tick):
        if not self.done and (tick % 4 == 0 or self.needs):
            self.camera.observe(rgb, tick)

    def request(self, hand):
        self.waiting = True
        self.needs = False
        gap = float(hand[7] - hand[8]) * 1000
        return (gap, "close" if self.grip > 0 else "open", tuple(self.record))

    def consume(self, code, tick):
        self.waiting = False
        event = dict(t=int(tick), code=int(code))
        self.log.append(event)
        xy = None
        if not 0 <= code <= 13:
            return self.halt("no_single_letter")
        if code < 10:
            if self.grip > 0:
                return self.halt("reach_while_closed")
            event["location"] = where = self.camera.where(code)
            if where["s"] < 0.1:
                return self.halt("no_detection")
            xy = np.array(where["mm"])
        if code in (10, 11) and self.grip < 0:
            return self.halt("release_while_open")
        if code == 12:
            return self.halt("pause")
        if not self.servo.begin(code, self.pick, xy):
            return self.halt("unsupported")
        event["goal"] = self.servo.target.tolist()
        self.record.append(code)

    def step(self, hand, tick):
        if self.waiting or self.done or self.needs:
            return np.r_[np.zeros(6), self.grip]
        u = self.servo.tick(hand)
        if self.grip * u[6] < 0:
            self.log[-1]["jaw_tick"] = tick
        self.grip = float(u[6])
        if not self.servo.active:
            self.log[-1]["settled_at"] = tick
            if self.servo.op == 2:
                self.halt("released_in_goal_motion")
            else:
                if self.servo.op == 0:
                    self.pick = self.servo.contact_pose.copy()
                self.needs = True
                if len(self.record) >= 6:
                    self.halt("too_many_requests")
        return u


class Loop:
    def __init__(self, robot, workspace=None):
        self.robot = robot
        self.workspace = workspace

    def start(self, past, cmd, initial, latest, queue, oracle=None, override=None):
        self.robot.start(past, cmd)
        self.initial = initial
        self.latest = latest
        self.queue = queue
        self.pending = None
        self.requests = []
        self.oracle = oracle
        self.override = override
        self.stamps = []

    def next(self, image, hand, tick):
        begin = time.perf_counter()
        body = self.robot
        if body.needs and not body.done:
            payload = body.request(hand)
            self.requests.append(
                dict(at=tick, history=list(payload[2]), gap=payload[0])
            )
            if self.oracle is not None:
                # Only used as an explicitly identified diagnostic.
                result = {"code": int(self.oracle[len(body.record)]), "oracle": True}
                self.pending = None
            elif self.queue is None:
                result = ask(self.workspace, image, self.initial, self.latest, *payload)
            else:
                self.pending = self.queue.submit(
                    ask,
                    self.workspace,
                    image.copy(),
                    self.initial,
                    self.latest,
                    *payload,
                )
                result = None
        else:
            result = None
        t1 = time.perf_counter()
        body.look(image, tick)
        t2 = time.perf_counter()
        if self.pending is not None and self.pending.done():
            result = self.pending.result()
            self.pending = None
        if result is not None:
            self.requests[-1].update(result, used=tick)
            code = result["code"]
            if self.override is not None:
                code = self.override(len(body.record), code)
                self.requests[-1]["forced"] = int(code)
            body.consume(code, tick)
        control = body.step(hand, tick)
        finish = time.perf_counter()
        self.stamps.append(
            [1000 * (t1 - begin), 1000 * (t2 - t1), 1000 * (finish - t2)]
        )
        return control
