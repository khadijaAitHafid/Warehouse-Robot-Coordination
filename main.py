import os

from environment import WarehouseEnv
from visualization import draw_warehouse
from evaluate import run_experiments, save_results, create_plots


def main():

    os.makedirs("results", exist_ok=True)

    # Basic environment test.
    env = WarehouseEnv(
        size=10,
        num_robots=3,
        max_steps=300,
        arrival_rate=0.15
    )

    observations, info = env.reset(seed=42)

    print("Observation shape:", observations.shape)
    print("Initial positions:", info["positions"])
    print("Initial goals:", info["goals"])

    fig, ax = draw_warehouse(env)
    fig.savefig("results/warehouse.png")
    import matplotlib.pyplot as plt
    plt.close(fig)

    # Common evaluation protocol.
    df = run_experiments(
        robot_counts=(2, 3, 5, 8),
        seeds=(42, 43, 44),
        size=10,
        max_steps=300,
        arrival_rate=0.15
    )

    save_results(df)
    create_plots(df)

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
