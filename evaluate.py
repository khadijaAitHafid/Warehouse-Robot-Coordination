import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cbs import ConflictBasedSearch


def random_policy(env, rng):
    actions = []

    for i in range(env.num_robots):
        if env.goals[i] is None:
            actions.append(0)
        else:
            actions.append(rng.randint(0, 4))

    return actions


def cbs_policy(env, max_iterations=100):
    """
    Replan paths from current robot positions to current goals.
    Execute only the first movement of each path.
    """

    goals = env.goals

    # Ignore robots without an assigned order.
    active = [
        i for i in range(env.num_robots)
        if goals[i] is not None
    ]

    actions = [0] * env.num_robots

    if not active:
        return actions, 0.0, False

    obstacles = (
        set(env.static_obstacles)
        | set(env.dynamic_obstacles)
    )

    planner = ConflictBasedSearch(
        size=env.size,
        obstacles=obstacles,
        max_iterations=max_iterations
    )

    starts = [env.positions[i] for i in active]
    targets = [goals[i] for i in active]

    start_time = time.perf_counter()

    paths = planner.plan(starts, targets)

    planning_time = time.perf_counter() - start_time

    if paths is None:
        return actions, planning_time, False

    for local_id, robot_id in enumerate(active):

        path = paths[local_id]

        if len(path) < 2:
            continue

        current = path[0]
        nxt = path[1]

        dr = nxt[0] - current[0]
        dc = nxt[1] - current[1]

        mapping = {
            (0, 0): 0,
            (-1, 0): 1,
            (1, 0): 2,
            (0, -1): 3,
            (0, 1): 4
        }

        actions[robot_id] = mapping[(dr, dc)]

    return actions, planning_time, True


def run_episode(
    algorithm,
    num_robots,
    size,
    seed,
    max_steps=300,
    arrival_rate=0.15
):
    from environment import WarehouseEnv

    env = WarehouseEnv(
        size=size,
        num_robots=num_robots,
        max_steps=max_steps,
        dynamic_obstacles=True,
        arrival_rate=arrival_rate,
        seed=seed
    )

    env.reset(seed=seed)

    rng = random.Random(seed + 10000)

    successful_plans = 0
    failed_plans = 0
    total_planning_time = 0.0

    start_time = time.perf_counter()

    for _ in range(max_steps):

        if algorithm == "Random":
            actions = random_policy(env, rng)

        elif algorithm == "CBS":
            actions, planning_time, success = cbs_policy(env)

            total_planning_time += planning_time

            if success:
                successful_plans += 1
            else:
                failed_plans += 1

        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        _, _, terminated, truncated, _ = env.step(actions)

        if terminated or truncated:
            break

    episode_time = time.perf_counter() - start_time

    return {
        "algorithm": algorithm,
        "robots": num_robots,
        "warehouse_size": size,
        "seed": seed,
        "arrival_rate": arrival_rate,
        "steps": env.step_count,
        "throughput": env.delivered_orders,
        "collisions": env.collision_count,
        "deadlocks": env.deadlock_count,
        "average_delivery_time": (
            float(np.mean(env.delivery_times))
            if env.delivery_times else np.nan
        ),
        "energy": env.energy_consumed,
        "execution_time": episode_time,
        "planning_time": total_planning_time,
        "successful_plans": successful_plans,
        "failed_plans": failed_plans,
        "remaining_orders": (
            len(env.order_queue)
            + sum(order is not None for order in env.orders)
        )
    }


def run_experiments(
    robot_counts=(2, 3, 5, 8),
    seeds=(42, 43, 44),
    size=10,
    max_steps=300,
    arrival_rate=0.15
):
    results = []

    for robots in robot_counts:
        for seed in seeds:
            for algorithm in ("Random", "CBS"):

                print(
                    f"Running {algorithm}: "
                    f"{robots} robots, seed={seed}"
                )

                result = run_episode(
                    algorithm=algorithm,
                    num_robots=robots,
                    size=size,
                    seed=seed,
                    max_steps=max_steps,
                    arrival_rate=arrival_rate
                )

                results.append(result)

    return pd.DataFrame(results)


def save_results(df):
    os.makedirs("results", exist_ok=True)

    df.to_csv(
        "results/evaluation.csv",
        index=False
    )

    summary = (
        df.groupby(["robots", "algorithm"])
        .agg({
            "throughput": ["mean", "std"],
            "collisions": ["mean", "std"],
            "deadlocks": ["mean", "std"],
            "average_delivery_time": ["mean", "std"],
            "energy": ["mean", "std"],
            "execution_time": ["mean", "std"],
            "planning_time": ["mean", "std"]
        })
    )

    summary.to_csv("results/summary.csv")

    print("\nDetailed results:")
    print(df.to_string(index=False))

    print("\nSummary:")
    print(summary)

    return summary


def create_plots(df):
    os.makedirs("results", exist_ok=True)

    metrics = [
        ("throughput", "Delivered orders"),
        ("collisions", "Collision events"),
        ("deadlocks", "Deadlock detections"),
        ("average_delivery_time", "Average delivery time"),
        ("energy", "Movement energy"),
        ("execution_time", "Execution time (seconds)")
    ]

    for metric, ylabel in metrics:

        grouped = (
            df.groupby(["robots", "algorithm"])[metric]
            .mean()
            .unstack()
        )

        ax = grouped.plot(
            kind="bar",
            figsize=(8, 5)
        )

        ax.set_title(f"{ylabel} vs fleet size")
        ax.set_xlabel("Number of robots")
        ax.set_ylabel(ylabel)

        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            f"results/{metric}.png",
            dpi=150
        )

        plt.close()

    print("\nPlots saved in results/.")


if __name__ == "__main__":

    df = run_experiments()

    save_results(df)

    create_plots(df)
