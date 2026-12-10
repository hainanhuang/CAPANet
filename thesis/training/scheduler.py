"""Learning rates indexed by completed, successfully committed updates.

The rate returned at a milestone is for the *next* update. Failed attempts do
not change this index. This explicit function is also used to validate a saved
optimizer's next learning rate, so resuming never advances the schedule twice.
"""
from bisect import bisect_right
import math


def _schedule(config, completed):
    train = config["train"]
    total = train["total_updates"]
    if type(completed) is not int or not 0 <= completed <= total:
        raise ValueError("completed updates must be an integer within the training budget")
    schedule = train.get("scheduler", {"type": "cosine"})
    if not isinstance(schedule, dict):
        raise ValueError("scheduler must be an object")
    if schedule.get("type") == "cosine":
        if set(schedule) != {"type"}:
            raise ValueError("cosine scheduler has unexpected settings")
    elif schedule.get("type") == "multistep":
        if set(schedule) != {"type", "milestones", "gamma"}:
            raise ValueError("multistep scheduler needs milestones and gamma")
        milestones, gamma = schedule["milestones"], schedule["gamma"]
        if (not isinstance(milestones, list) or not milestones
                or any(type(m) is not int or not 0 < m < total for m in milestones)
                or milestones != sorted(set(milestones))):
            raise ValueError("milestones must be unique ascending updates inside the training budget")
        if type(gamma) not in (float, int) or not math.isfinite(gamma) or not 0 < gamma < 1:
            raise ValueError("multistep gamma must be finite and strictly between zero and one")
    else:
        raise ValueError("unsupported learning-rate scheduler")
    return train, schedule


def lr_at(config, completed):
    """Return the learning rate for the next update after ``completed``."""
    train, schedule = _schedule(config, completed)
    if schedule["type"] == "multistep":
        decays = bisect_right(schedule["milestones"], completed)
        return train["lr"] * schedule["gamma"] ** decays
    fraction = completed / train["total_updates"]
    return train["min_lr"] + 0.5 * (train["lr"] - train["min_lr"]) * (1 + math.cos(math.pi * fraction))


def scheduler_state(config, completed):
    """Canonical state envelope; compare the complete mapping on restore."""
    _, schedule = _schedule(config, completed)
    state = dict(type=schedule["type"] + "-successful-update-v1",
                 completed=completed, next_lr=lr_at(config, completed))
    if schedule["type"] == "multistep":
        state.update(milestones=list(schedule["milestones"]), gamma=schedule["gamma"])
    return state
