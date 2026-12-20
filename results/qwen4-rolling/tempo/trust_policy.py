"""Replace an unissued suffix after one control tick. Never attenuate a control.

One regular query every H ticks. In each interval, an optional query can
supersede the remaining commands, without moving the next scheduled query.
All decisions see only current and past sensors, the requested item, and
the outstanding plan. No event time, reward or object position enters here.
"""

import time

import numpy as np
from bag_eval import outcome
from bag_model import Arm
from demos import pixels
from scene import NEUTRAL, frozen


def small(obs):
    """A cheap fixed subsample of images produced by the simulator."""
    a = obs["agentview_image"]
    b = obs["robot0_eye_in_hand_image"]
    assert a.shape == b.shape == (256, 256, 3)
    return np.stack((a[-5::-8, -5::-8], b[-5::-8, -5::-8]))


def proposal(anchor, previous, now, hand, old, request, age, offset):
    assert 1 <= age <= 6 and old.shape == (8, 7)
    future = np.zeros((8, 7), "f")
    future[: 8 - offset] = old[offset:]
    images = np.stack((anchor, previous, now))
    observation = np.concatenate(
        (hand, future.ravel(), request, np.eye(6, dtype="f")[age - 1])
    ).astype("f")
    return images, observation


def play(
    t,
    net,
    init,
    items,
    condition,
    *,
    period=7,
    lag=7,
    limit=200,
    gate=None,
    forced=(),
    record=(),
    restore=None,
):
    assert 2 <= period <= 7 and 0 < lag < limit and not (gate and forced)
    assert all(lag < i < limit and (i - lag) % period for i in (*forced, *record))
    assert len({(i - lag) // period for i in forced}) == len(set(forced))
    t0 = time.perf_counter_ns
    obs = t.reset(init)
    hand = Arm()
    prev = NEUTRAL.copy()
    states = [t.snapshot()]
    marks, trace, flags, actions, proposals, queries, plans = [], [], [], [], [], [], []
    source = {}
    replaced = []
    extras = []
    old = anchor = last = None
    busy = False
    owner = -1
    offset = 0
    input_ns = score_ns = 0
    start = t0()
    for i in range(limit):
        h = hand.observe(obs, prev)
        regular = i >= lag and (i - lag) % period == 0
        age = (i - lag) % period
        if regular:
            busy = False
        fire = i in forced
        collect = i in record
        if (gate is not None or record) and i >= lag:
            stamp = t0()
            thumbnail = small(obs)
            if regular:
                anchor = thumbnail
            elif not busy and (collect or gate is not None):
                assert anchor is not None and last is not None and old is not None
                sample = proposal(
                    anchor, last, thumbnail, h, old, condition, age, offset
                )
                if collect:
                    source[i] = sample
                if gate is not None:
                    fire, raw = gate(*sample)
                    proposals.append([i, age, float(raw), int(fire), t0() - stamp])
            last = thumbnail
            score_ns += t0() - stamp
        # One step latency. The command sent now is always the old one.
        if old is None:
            u = NEUTRAL.copy()
            u[6] = prev[6]
            trace.append([-1, -1])
        else:
            assert 0 <= offset < 8
            u = old[offset].copy()
            trace.append([owner, offset])
            offset += 1
        if regular or fire:
            assert not fire or (not regular and not busy)
            if fire:
                extras.append(i)
                busy = True
            stamp = t0()
            im = pixels(obs)
            input_ns += t0() - stamp
            if restore is not None and i in restore:
                ref = restore[i]
                if not np.array_equal(ref, im):
                    im = ref
                    replaced.append(i)
            before = t0()
            pred = net.predict((im, h, condition))
            elapsed = t0() - before
            assert pred.shape == (8, 8)
            old = pred[:, :7].copy()
            offset = 0 if i == lag else 1
            owner = len(queries)
            queries.append([i, offset, int(fire), elapsed])
            plans.append(old)
            marks.append([i, round(float(pred[0, 7]), 6)])
        prev = u.copy()
        obs, b = t.step(u)
        states.append(t.snapshot())
        flags.append(b)
        actions.append(prev)
        if t.done(items):
            break
    duration = t0() - start
    r = outcome(t, items)
    r.update(
        begin=0,
        initial=frozen(init),
        start=frozen(states[0]),
        alpha=marks,
        period=period,
        lag=lag,
        limit=limit,
        extras=extras,
        changed_pixels=replaced,
        queries=len(queries),
        sensors=len(proposals),
        input_ns=input_ns,
        score_ns=score_ns,
        elapsed_ns=duration,
    )
    return (
        r,
        {
            "init": init,
            "states": states,
            "actions": actions,
            "checks": flags,
            "trace": trace,
            "calls": queries,
            "plans": np.stack(plans),
            "proposals": np.asarray(proposals, dtype="d").reshape(-1, 5),
        },
        source,
    )
