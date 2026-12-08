"""Compute group-relative credit for observed shopping phases."""

from collections import defaultdict
import math


def phase_rewards(observed_turns, progress, gamma):
    """Discount to the first best result, or score the observed failed attempt."""
    if not observed_turns or not progress:
        return []
    milestone, reward = max(progress, key=lambda item: item[1])
    return [
        (turn, reward * gamma ** (milestone - turn))
        for turn in observed_turns
        if not reward or turn <= milestone
    ]


def group_local_advantages(uids, phases):
    """Center per-turn rewards by the mean of each eligible rollout's mean."""
    groups = defaultdict(list)
    for uid, rollout in zip(uids, phases, strict=True):
        for phase, rewards in rollout.items():
            if rewards:
                groups[uid, phase].append(math.fsum(value for _, value in rewards) / len(rewards))
    baselines = {key: math.fsum(values) / len(values) for key, values in groups.items()}
    local = []
    for uid, rollout in zip(uids, phases, strict=True):
        turns = {}
        for phase, rewards in rollout.items():
            if rewards:
                baseline = baselines[uid, phase]
                turns.update((turn, value - baseline) for turn, value in rewards)
        local.append(turns)
    return local, groups
