"""Evaluation only. Manual physical checks for the ordered plan, never policy inputs.

These checks cannot determine full task success. E.g. dropping an object may end
in a stable pose. Short utterances are interpreted with their source task and
demonstrated destination. The native predicates still refer to the original task.
"""

import numpy as np

from contact import free_joints

BOWL = "akita_black_bowl_1"
OTHER = "akita_black_bowl_2"
MUG = "white_yellow_mug_1"
CHEESE = "cream_cheese_1"
BOOK = "black_book_1"
FLOOR = "floor"
TABLE = "table"
STOVE = "flat_stove_1_burner"
PLATE = "plate_1_main"
BASKET = "basket_1_main"
DRAWER = "white_cabinet_1_bottom_region"
# (subject, supporting body, required open predicate, old subject and support)
RULES = [
    *[(BOWL, TABLE, DRAWER, None)] * 3,
    (MUG, "black_book_1_main", None, (BOOK, "study_table")),
    *[(MUG, TABLE, "microwave_1", None)] * 2,
    (BOWL, PLATE, None, None),
    (CHEESE, STOVE, None, (BOWL, TABLE)),
    *[(BOWL, TABLE, None, None)] * 2,
    (CHEESE, TABLE, None, None),
    (BOWL, PLATE, None, None),
    *[("ketchup_1", BASKET, None, None)] * 2,
    (CHEESE, BASKET, None, ("bbq_sauce_1", FLOOR)),
    ("butter_1", FLOOR, None, None),
    *[(CHEESE, BASKET, None, ("milk_1", FLOOR))] * 2,
    (OTHER, PLATE, None, None),
    (OTHER, PLATE, None, (BOWL, "cookies_1_main")),
    (BOWL, TABLE, None, None),
    *[(OTHER, PLATE, None, (BOWL, STOVE))] * 2,
    (OTHER, PLATE, None, None),
]


def restore(env, state):
    env.set_state(state.copy())
    env.sim.forward()


def touches(env, object_name):
    m = env.sim.model
    body = object_name + "_main"
    neighbors = set()
    for c in env.sim.data.contact:
        names = [m.body_id2name(m.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
        if body in names:
            neighbors.update(n for n in names if n and n != body)
    return neighbors


def finger_contact(near):
    return any("gripper" in name or "finger" in name for name in near)


def evaluate(env, i, path):
    obj, support, open_region, replaced = RULES[i]
    xyz = free_joints(env)[obj + "_joint0"]
    last = path[-5:]
    assert len(last) == 5
    counts = old_contacts = 0
    hands_free = True
    upright = True
    for s in last:
        restore(env, s)
        near = touches(env, obj)
        counts += int(support in near)
        hands_free &= not finger_contact(near)
        if replaced:
            before = touches(env, replaced[0])
            old_contacts += int(replaced[1] in before)
            hands_free &= not finger_contact(before)
        if obj in (BOWL, OTHER, MUG):
            # Free joint quaternions in qpos are w,x,y,z in MuJoCo.
            _, x, y, _ = s[xyz.stop : xyz.stop + 4]
            upright &= bool(1 - 2 * (x * x + y * y) >= np.cos(np.deg2rad(30)))
    opened = not open_region or bool(env.env._eval_predicate(["open", open_region]))
    inside = support != BASKET or bool(
        env.env._eval_predicate(["in", obj, "basket_1_contain_region"])
    )
    drift = float(np.linalg.norm(last[:, xyz] - last[-1, xyz], axis=-1).max() * 1000)
    flags = {
        "touch": counts >= 4,
        "free": hands_free,
        "upright": upright,
        "steady": drift <= 10,
        "old_support": not replaced or old_contacts >= 4,
        "open": opened,
        "inside": inside,
    }
    return {
        "native": bool(env.check_success()),
        "new": all(flags.values()),
        "conditions": flags,
        "motion_last_400ms_mm": round(drift, 3),
        "support_samples": counts,
    }


def bowl_events(env, motion, commands, dt):
    q = free_joints(env)[BOWL + "_joint0"]
    grip = []
    table = []
    opened = []
    for j, s in enumerate(motion):
        restore(env, s)
        near = touches(env, BOWL)
        if finger_contact(near):
            grip.append(j)
        if TABLE in near:
            table.append(j)
        opened.append(bool(env.env._eval_predicate(["open", DRAWER])))
    neg = np.flatnonzero(commands[:, 6] < 0)

    def stamp(j):
        return round(float(j * dt), 3)

    def pos(j):
        return np.round(motion[j, q] * 1000, 3).tolist()

    k = grip[-1] if grip else None
    return {
        "first_open_cmd_s": round(int(neg[0]) / 10, 3) if len(neg) else None,
        "grip_at_zero": 0 in grip,
        "last_finger_contact_s": stamp(k) if grip else None,
        "first_table_s": stamp(table[0]) if table else None,
        "last_contact_above_final_mm": round((pos(k)[2] - pos(-1)[2]), 3)
        if grip
        else None,
        "last_contact_xy_from_final_mm": round(
            float(np.linalg.norm(motion[k, q][:2] - motion[-1, q][:2]) * 1000), 3
        )
        if grip
        else None,
        "drawer_always_open": all(opened),
        "in_bottom_drawer_at_end": bool(env.env._eval_predicate(["in", BOWL, DRAWER])),
        "touching_bottom_drawer_at_end": "white_cabinet_1_cabinet_bottom"
        in touches(env, BOWL),
        "xyz_initial_mm": pos(0),
        "xyz_last_mm": pos(-1),
        "xyz_at_1s_mm": pos(round(1 / dt)),
    }
