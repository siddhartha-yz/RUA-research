"""Use the unmodified generative backend. Only a final letter controls the robot."""

import os
from pathlib import Path
from client import Agent
from task_api import serve, question
from reason import generate, plan_request
from reason_eval import BUDGET


def decide(agent, rgb, data):
    mode = data.pop("forecast", None)
    if mode is None:
        text = question(**data)
        mode = "off"
    else:
        assert data["record"] == [10]
        text = plan_request(data["initial"], data["latest"])
    return generate(agent, rgb, text, mode, BUDGET[mode])


if __name__ == "__main__":
    serve(Agent(), Path(os.environ["Q4_DECISION_WORK"]), decide)
