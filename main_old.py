import os
import random

from environment import WarehouseEnv
from cbs import ConflictBasedSearch
from visualization import draw_warehouse, animate_paths
from evaluate import (
    evaluate_random,
    evaluate_cbs,
    save_results
)


def run_simulation():
    env = WarehouseEnv(
        size=10,
        num_robots=3,
        max_steps=300,
        dynamic_obstacles=True
    )

    observations, info = env.reset(seed=42)

    print("Initial observations:")
    print(observations)

    # Display initial warehouse.
    fig, ax = draw_warehouse(env)
    fig.savefig("results/warehouse.png")
    import matplotlib.pyplot as plt
    plt.close(fig)

    # Test CBS.
    planner = ConflictBasedSearch(
        size=env.size,
        obstacles=env.static_obstacles
    )

    paths = planner.plan(
        env.positions,
        env.goals
    )

    if paths is not None:
        print("\nCBS found conflict-free paths.")

        for i, path in enumerate(paths):
            print(f"Robot {i}: {path}")

        animate_paths(
            env,
            paths,
            save_path="results/cbs_animation.gif"
        )
    else:
        print("\nCBS could not find a solution.")

    # Random baseline evaluation.
    print("\nEvaluating random policy...")
    random_results = evaluate_random(env, episodes=5)

    # CBS baseline evaluation.
    print("\nEvaluating CBS...")
    cbs_results = evaluate_cbs(env, episodes=5)

    results = random_results + cbs_results

    save_results(results)

    print("\nProject execution completed.")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    run_simulation()
