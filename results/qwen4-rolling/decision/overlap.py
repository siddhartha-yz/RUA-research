"""Compute a future selection during a previous, already-selected movement.

An early answer is held until the hand controller is ready. A late answer
holds the end-effector still. Both schedules present exactly the first RGB
to the look-ahead question. A planned code can never override a moving arm.
"""

import time
from task_api import ask
from robot import Loop

MODES = {
    "short": ("off", True),
    "overlap": ("low", True),
    "serial": ("low", False),
    "long": ("high", True),
    "longserial": ("high", False),
}


class Planner(Loop):
    def start(self, *args, **kwargs):
        super().start(*args, **kwargs)
        assert self.queue is not None and self.oracle is None and self.override is None
        self.buffered = None
        self.first = None

    def launch(self, tick, rgb, payload, effort=None, required=None):
        assert self.pending is None and self.buffered is None
        self.requests.append(
            dict(
                at=tick,
                history=list(payload[2]),
                gap=payload[0],
                plan=effort is not None,
                required=required,
            )
        )
        self.pending = self.queue.submit(
            ask,
            self.workspace,
            rgb.copy(),
            self.initial,
            self.latest,
            *payload,
            forecast=effort,
        )

    def collect(self, tick):
        if self.pending is not None and self.pending.done():
            self.buffered = self.pending.result()
            self.requests[-1].update(self.buffered, observed=tick)
            self.pending = None

    def finish(self):
        # Optional post-deadline logging. Never consume this answer.
        self.collect(None)

    def next(self, image, hand, tick):
        begin = time.perf_counter()
        body = self.robot
        effort, early = MODES[self.mode]
        if tick == 0:
            self.first = image.copy()
        if body.needs and not body.done:
            payload = body.request(hand)
            if payload[2] == (10,):
                if early:
                    assert self.requests[-1]["plan"]
                    self.requests[-1]["required"] = tick
                else:
                    self.launch(tick, self.first, payload, effort, tick)
            else:
                self.launch(tick, image, payload, required=tick)
        t1 = time.perf_counter()
        body.look(image, tick)
        t2 = time.perf_counter()
        self.collect(tick)
        if body.waiting and self.buffered is not None:
            event = self.requests[-1]
            assert event["required"] is not None and event["required"] <= tick
            event["used"] = tick
            code = self.buffered["code"]
            self.buffered = None
            body.consume(code, tick)
            if early and body.record == [10] and not body.done:
                # This branch is reachable only if the model itself chose K.
                self.launch(tick, self.first, (event["gap"], "close", (10,)), effort)
        u = body.step(hand, tick)
        finish = time.perf_counter()
        self.stamps.append(
            [1000 * (t1 - begin), 1000 * (t2 - t1), 1000 * (finish - t2)]
        )
        return u
