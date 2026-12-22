import numpy as np
from environment import MOVES


def apply_safety_shield(env, actions):
    actions = np.asarray(actions, dtype=int).copy()
    n = env.n

    if actions.shape != (n,):
        raise ValueError("Expected one action per robot")

    old = list(env.positions)
    active = np.array([g is not None for g in env.goals])

    original = actions.copy()

    # Idle robots cannot move.
    actions[~active] = 0

    targets = [
        tuple(np.asarray(old[i]) + MOVES[actions[i]])
        for i in range(n)
    ]

    rejected = set()
    invalid_rejected = set()

    # Reject obstacle and boundary violations.
    for i in range(n):
        if actions[i] != 0 and not env._valid(targets[i]):
            rejected.add(i)
            invalid_rejected.add(i)

    # Resolve conflicts iteratively.
    while True:
        moving = {
            i for i in range(n)
            if actions[i] != 0 and i not in rejected
        }

        new_rejections = set()

        for i in range(n):
            for j in range(i + 1, n):
                if i not in moving or j not in moving:
                    continue

                same_cell = targets[i] == targets[j]
                swap = targets[i] == old[j] and targets[j] == old[i]

                if same_cell or swap:
                    new_rejections.update((i, j))

        # Reject moves into cells occupied by stationary robots.
        for i in moving:
            for j in range(n):
                if i != j and targets[i] == old[j] and j not in moving:
                    new_rejections.add(i)

        new_rejections -= rejected

        if not new_rejections:
            break

        rejected.update(new_rejections)

    filtered = actions.copy()

    for i in rejected:
        filtered[i] = 0

    interventions = int(np.sum(filtered != original))

    stats = {
        "interventions": interventions,
        "invalid_rejections": len(invalid_rejected),
        "conflict_rejections": len(rejected - invalid_rejected),
    }

    return filtered, stats
