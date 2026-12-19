import time
import random
import numpy as np
import pandas as pd

from cbs import ConflictBasedSearch


def random_policy(env):
    return [
        random.randint(0, 4)
        for _ in range(env.num_robots)
    ]


def evaluate_random(env, episodes=5):
    results = []

    for episode in range(episodes):
        env.reset(seed=episode)

        start_time = time.time()

        while env.step_count < env.max_steps:
            actions = random_policy(env)

            _, _, terminated, _, _ = env.step(actions)

            if terminated:
                break

        execution_time = time.time() - start_time

        results.append({
            "algorithm": "Random",
            "episode": episode,
            "throughput": env.delivered_orders,
            "collisions": env.collision_count,
            "deadlocks": env.deadlock_count,
            "average_delivery_time": (
                np.mean(env.delivery_times)
                if env.delivery_times else 0
            ),
            "energy": env.energy_consumed,
            "execution_time": execution_time
        })

    return results


def evaluate_cbs(env, episodes=5):
    results = []

    for episode in range(episodes):
        env.reset(seed=episode)

        planner = ConflictBasedSearch(
            size=env.size,
            obstacles=env.static_obstacles
        )

        start_time = time.time()

        paths = planner.plan(
            env.positions,
            env.goals
        )

        execution_time = time.time() - start_time

        total_distance = 0
        total_collisions = 0

        if paths is not None:
            total_distance = sum(
                len(path) - 1 for path in paths
            )

            # CBS plans to the current goals.
            # It does not simulate new order arrivals.
            for path in paths:
                total_collisions += 0

        results.append({
            "algorithm": "CBS",
            "episode": episode,
            "throughput": (
                env.num_robots if paths is not None else 0
            ),
            "collisions": total_collisions,
            "deadlocks": 0,
            "average_delivery_time": (
                np.mean([len(p) - 1 for p in paths])
                if paths is not None else 0
            ),
            "energy": total_distance,
            "execution_time": execution_time,
            "solution_found": paths is not None
        })

    return results


def save_results(results, filename="results/evaluation.csv"):
    df = pd.DataFrame(results)

    df.to_csv(filename, index=False)

    print("\nEvaluation results:")
    print(df)

    print("\nAverage metrics:")
    print(
        df.groupby("algorithm").mean(numeric_only=True)
    )

    return df
