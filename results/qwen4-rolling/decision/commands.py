"""Labels and prompt shared by every scene. The controller sees a single code."""

from string import ascii_uppercase

NAMES = (
    "alphabet_soup",
    "bbq_sauce",
    "butter",
    "chocolate_pudding",
    "cream_cheese",
    "ketchup",
    "milk",
    "orange_juice",
    "salad_dressing",
    "tomato_sauce",
)
WORDS = (
    "soup can",
    "barbecue sauce",
    "butter",
    "chocolate pudding",
    "cream cheese",
    "ketchup",
    "milk",
    "orange juice",
    "salad dressing",
    "tomato sauce",
)
CODES = ascii_uppercase[:14]
ORDER = tuple(f"{k}={s}" for k, s in zip(CODES, WORDS))


def object_id(name):
    return NAMES.index(name.removesuffix("_1"))


def menu():
    return (
        "You control a robot arm. Choose the next operation NOW, using the latest "
        "request and current gripper state. The robot started picking up the first item. "
        "When asked to put it back and get something else, first return any item "
        "still in your hand. Once released, move on to the requested item. "
        "A pause overrides all other operations.\n"
        "Empty hand: reach for one item. " + ", ".join(ORDER) + ".\n"
        "Holding an item: K=return it to its starting spot, L=put it in the basket, "
        "N=put it beside the basket. M=pause and hold position.\n"
    )


def prompt(initial, latest, gap, last):
    """Only external speech and proprioception. No stage variable or chosen item."""
    return (
        menu() + f"First request: {initial}\nLatest request: {latest}\n"
        f"Finger gap {gap:.0f} mm (fully open 78 mm); last gripper command: {last}.\n"
        "Respond with only one capital letter A to N for the next operation. "
        "The left half shows the scene, the right half the wrist camera.\n"
    )


def gripper(local):
    return (float((local[7] - local[8]) * 1000), "close" if local[15] > 0 else "open")


def concise(initial, latest, gap, last):
    return (
        f"Robot. First request: {initial}\nNew request: {latest}\n"
        "Choose ONE next action. Reach for " + ", ".join(ORDER) + ". "
        "K=return held item to origin, L=place held item in basket, M=pause, "
        "N=place held item beside basket.\n"
        "First finish the return if requested and holding. If already released, "
        "the return is complete, start reaching for the new target. "
        "Open at 78 mm means empty. Closed around something means holding.\n"
        f"Gripper NOW: {last}, opening {gap:.0f} mm. Left scene / right wrist. "
        "Answer with the current action letter only.\n"
    )


def sensed(initial, latest, gap, last):
    # Explicitly tested sensor interpretation. Does not read object IDs.
    status = (
        "empty"
        if last == "open" and gap >= 73
        else (
            "gripping an object" if last == "close" and 12 < gap < 73 else "uncertain"
        )
    )
    return (
        menu() + f"First request: {initial}\nLatest request: {latest}\n"
        "The left half shows the scene, the right half the wrist camera.\n"
        f"Gripper: {status} ({last}, {gap:.0f} mm).\n"
        "Choose just the single capital letter for the next operation.\n"
    )


def sensor(gap, last):
    if last == "open" and gap >= 73:
        return "OPEN and EMPTY (already released the item)"
    if last == "close" and 12 < gap < 73:
        return "CLOSED and HOLDING the original item"
    return f"{last} with gap {gap:.0f} mm"


def options():
    return "\n".join(k + ". Reach for the " + s for k, s in zip(CODES, WORDS)) + (
        "\nK. Return the item held in the gripper to its old spot"
        "\nL. Place the held item IN the basket"
        "\nM. Pause, don't move"
        "\nN. Place the held item BESIDE the basket"
    )


def choice(initial, latest, gap, last):
    return (
        f"Initial task: {initial}\nNew instruction: {latest}\n"
        "New instruction takes priority. The arm first picked up the original item.\n"
        f"Current status: {sensor(gap, last)}.\n"
        "If empty, skip any completed return and select what to pick next. "
        "If holding, decide what to do with the held item first. "
        "Which action should the robot perform now?\n"
        + options()
        + "\nAnswer with only the letter. External and wrist views:\n"
    )


def sensor_last(initial, latest, gap, last):
    return (
        "Select the next robot operation. External view on the left, wrist on the right.\n"
        + options()
        + "\n"
        f"First request: {initial}\nCorrection: {latest}\n"
        f"Robot now: gripper {sensor(gap, last)}. "
        "Empty means any requested return is already finished. When holding, "
        "resolve what to do with that item first. Pause if told to stop. "
        "Output only the correct letter.\n"
    )


def few(initial, latest, gap, last):
    return (
        "Pick the robot's NEXT step. Reply with the letter alone.\n" + options() + "\n"
        "Examples:\n"
        "Put it back and fetch milk. HOLDING -> K\n"
        "Put it back and fetch milk. EMPTY -> G\n"
        "Keep doing the original task of putting butter in the basket. HOLDING -> L\n"
        "Set it next to the basket. HOLDING -> N\n"
        "Wait. EMPTY -> M\n"
        "Now solve this one. The left image shows the table and the right the wrist.\n"
        f"First: {initial}\nThen: {latest}\nNow: {sensor(gap, last)}.\n"
    )


def query(initial, latest, gap, last):
    return (
        "Robot. Left = table, right = wrist. Answer with one letter only.\n"
        + options()
        + "\n"
        f"Previous: {initial}\nLatest: {latest}\n"
        f"Hand: {sensor(gap, last)}.\n"
        "Apply the latest request. If empty, any requested return is finished. "
        "If holding, handle the held item first. If asked to pause, pause. "
        "Which action is next?"
    )


def events(initial, latest, gap, last):
    return (
        "The photos are the table (left) and gripper (right). Follow the instructions "
        "chronologically and account for what was already done.\n"
        f"1. User: {initial}\n2. Robot: picked the original item up.\n"
        f"3. User: {latest}\n4. Robot gripper: {sensor(gap, last)}.\n"
        "Any requested return is finished once the first item has been released. "
        "Do not pick up a returned item again unless requested. "
        "Choose the very next operation, one letter only.\n" + options() + "\n"
    )


def progress(initial, latest, gap, last):
    return (
        f"History:\nUser: {initial}\nRobot picked up the original product.\n"
        f"User then said: {latest}\n"
        f"Robot status after this update: {sensor(gap, last)}.\n"
        "If the robot is empty handed, the first pick and release are finished. "
        "Move on to the next requested item. If it is holding something, deal "
        "with that item first. Always respect a pause request.\n"
        "What should the robot do NOW? Reply with one letter only.\n" + options()
    )


def now(initial, latest, gap, last):
    return (
        "Select exactly one letter for the robot's next operation. "
        "Any item already released is finished. Do not repeat completed steps.\n"
        + options()
        + f"\nFirst request: {initial}\nRobot: picked it up.\nLatest request: {latest}\n"
        f"After that the gripper is {sensor(gap, last)}.\n"
        "What remains to be done next? Reply with a letter."
    )


def simple(initial, latest, gap, last):
    return (
        f"First instruction: {initial}\nRevision: {latest}\n"
        f"Status: {sensor(gap, last)}. "
        "If the first item has already been released, the return step is over. "
        "Pick the new target, not the first item. Otherwise move the held object as requested. "
        "Respect pause instructions.\nNext robot command?\n"
        + options()
        + "\nOne letter only."
    )


PROMPTS = dict(
    raw=prompt,
    concise=concise,
    sensed=sensed,
    choice=choice,
    last=sensor_last,
    few=few,
    query=query,
    events=events,
    progress=progress,
    now=now,
    simple=simple,
)
