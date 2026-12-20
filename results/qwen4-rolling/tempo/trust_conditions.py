"""Counterbalanced perturbations for blind extra-query allocation."""

import random

ITEMS = (0, 1, 2, 4, 5, 6)
NAMES = ("value", "yoke", "blind", "gap", "sparse", "six", "four")
GROUPS = ("quiet", "other", "early_plus", "early_minus", "late_plus", "late_minus")
P = {"six": 6, "four": 4}
DEV = 22900
TEST = 34200
N = 48


def conditions(layout, item):
    """Schedule depends on layout and item only. No results or policy inputs."""
    assert item in ITEMS
    r = random.Random(876001 + 113 * layout + item)
    lag = r.randrange(5, 10)
    when = lag + r.randrange(14, 20)
    late = lag + r.randrange(23, 31)
    other = r.choice([i for i in ITEMS if i != item])
    control = r.choice([when, late])
    settings = (
        (item, control, -1, 30),
        (other, control, r.choice((2, 6)), 30),
        (item, when, 2, 30),
        (item, when, 6, 30),
        (item, late, 2, 30),
        (item, late, 6, 30),
    )
    # Every trigger schedule will be reused once, on the same initial
    # scene and object, but with a different disturbance or timing.
    rest = [0, 1, 2, 3, 4, 5]
    while True:
        r.shuffle(rest)
        if all(a != b and (a < 2 or a // 2 != b // 2) for a, b in enumerate(rest)):
            break
    return lag, settings, tuple(rest)
