import numpy as np
import random
from collections import deque


class WarehouseEnv:
    """
    Multi-robot warehouse environment.

    Actions:
        0 = stay
        1 = up
        2 = down
        3 = left
        4 = right

    Observation shape: (num_robots, 9)
    """

    ACTIONS = {
        0: (0, 0),
        1: (-1, 0),
        2: (1, 0),
        3: (0, -1),
        4: (0, 1)
    }

    def __init__(
        self,
        size=10,
        num_robots=3,
        max_steps=300,
        dynamic_obstacles=True,
        seed=None
    ):
        self.size = size
        self.num_robots = num_robots
        self.max_steps = max_steps
        self.dynamic_obstacles_enabled = dynamic_obstacles

        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.static_obstacles = set()
        self.dynamic_obstacles = set()

        self.starts = []
        self.positions = []
        self.goals = []
        self.orders = []

        self.step_count = 0
        self.delivered_orders = 0
        self.collision_count = 0
        self.deadlock_count = 0
        self.energy_consumed = 0
        self.delivery_times = []

        self._create_warehouse()

    def _create_warehouse(self):
        """Create shelves and warehouse aisles."""

        self.static_obstacles.clear()

        # Shelves with passages between them.
        for row in range(2, self.size - 2):
            for col in [2, 3, 6, 7]:
                self.static_obstacles.add((row, col))

        # Leave entry points open.
        self.static_obstacles.discard((4, 2))
        self.static_obstacles.discard((5, 7))

    def _valid(self, position):
        row, col = position

        return (
            0 <= row < self.size
            and 0 <= col < self.size
            and position not in self.static_obstacles
            and position not in self.dynamic_obstacles
        )

    def _create_dynamic_obstacles(self):
        """Generate occasional temporary obstacles."""

        self.dynamic_obstacles.clear()

        if not self.dynamic_obstacles_enabled:
            return

        if self.rng.random() < 0.15:
            candidates = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if (r, c) not in self.static_obstacles
                and (r, c) not in self.positions
                and (r, c) not in self.goals
            ]

            if candidates:
                self.dynamic_obstacles.add(self.rng.choice(candidates))

    def _generate_order(self, robot_id):
        """Create a pickup and delivery task for a robot."""

        available = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self._valid((r, c))
            and (r, c) not in self.positions
            and (r, c) not in self.goals
        ]

        if len(available) < 2:
            return None

        pickup = self.rng.choice(available)
        available.remove(pickup)
        delivery = self.rng.choice(available)

        return {
            "robot_id": robot_id,
            "pickup": pickup,
            "delivery": delivery,
            "status": "to_pickup",
            "created_at": self.step_count
        }

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
            self.np_rng = np.random.default_rng(seed)

        self.step_count = 0
        self.delivered_orders = 0
        self.collision_count = 0
        self.deadlock_count = 0
        self.energy_consumed = 0
        self.delivery_times = []

        self.dynamic_obstacles.clear()

        possible_starts = [
            (0, 0),
            (0, self.size - 1),
            (self.size - 1, 0),
            (self.size - 1, self.size - 1),
            (0, self.size // 2),
            (self.size - 1, self.size // 2)
        ]

        self.starts = possible_starts[:self.num_robots]
        self.positions = self.starts.copy()

        self.orders = [
            self._generate_order(i)
            for i in range(self.num_robots)
        ]

        self.goals = [
            self._current_target(i)
            for i in range(self.num_robots)
        ]

        self.previous_positions = self.positions.copy()
        self.waiting_steps = [0] * self.num_robots

        return self._get_observations(), self._get_info()

    def _current_target(self, robot_id):
        order = self.orders[robot_id]

        if order is None:
            return self.positions[robot_id]

        if order["status"] == "to_pickup":
            return order["pickup"]

        return order["delivery"]

    def _get_observations(self):
        observations = []

        for i in range(self.num_robots):
            row, col = self.positions[i]
            goal_row, goal_col = self.goals[i]

            observations.append([
                row / self.size,
                col / self.size,
                goal_row / self.size,
                goal_col / self.size,
                (goal_row - row) / self.size,
                (goal_col - col) / self.size,
                self.waiting_steps[i] / 20,
                len(self.dynamic_obstacles) / self.size,
                self.step_count / self.max_steps
            ])

        return np.array(observations, dtype=np.float32)

    def _get_info(self):
        return {
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "delivered_orders": self.delivered_orders,
            "collisions": self.collision_count,
            "deadlocks": self.deadlock_count,
            "energy": self.energy_consumed
        }

    def step(self, actions):
        """
        Execute one joint action.

        actions: list of integers, one action per robot.
        """

        self.step_count += 1
        self._create_dynamic_obstacles()

        old_positions = self.positions.copy()
        proposed_positions = []

        for i, action in enumerate(actions):
            dr, dc = self.ACTIONS[int(action)]
            row, col = old_positions[i]

            candidate = (row + dr, col + dc)

            if self._valid(candidate):
                proposed_positions.append(candidate)
            else:
                proposed_positions.append(old_positions[i])

        # Detect same-cell conflicts.
        rejected = set()

        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                if proposed_positions[i] == proposed_positions[j]:
                    rejected.add(i)
                    rejected.add(j)

                # Detect robots swapping positions.
                if (
                    proposed_positions[i] == old_positions[j]
                    and proposed_positions[j] == old_positions[i]
                    and old_positions[i] != old_positions[j]
                ):
                    rejected.add(i)
                    rejected.add(j)

        rewards = np.full(self.num_robots, -0.1, dtype=np.float32)

        for i in range(self.num_robots):
            if i in rejected:
                proposed_positions[i] = old_positions[i]
                rewards[i] -= 1.0
                self.collision_count += 1

            elif proposed_positions[i] == old_positions[i]:
                self.waiting_steps[i] += 1

            else:
                self.waiting_steps[i] = 0
                self.energy_consumed += 1

        self.positions = proposed_positions

        # Process pickup and delivery.
        for i in range(self.num_robots):
            order = self.orders[i]

            if order is None:
                continue

            if (
                order["status"] == "to_pickup"
                and self.positions[i] == order["pickup"]
            ):
                order["status"] = "to_delivery"
                self.goals[i] = order["delivery"]
                rewards[i] += 2.0

            elif (
                order["status"] == "to_delivery"
                and self.positions[i] == order["delivery"]
            ):
                rewards[i] += 10.0

                self.delivered_orders += 1
                self.delivery_times.append(
                    self.step_count - order["created_at"]
                )

                # Assign a new order.
                self.orders[i] = self._generate_order(i)

                self.goals[i] = self._current_target(i)

        # Basic deadlock indicator:
        # all robots have remained stationary for several steps.
        if all(wait >= 10 for wait in self.waiting_steps):
            self.deadlock_count += 1

        terminated = self.step_count >= self.max_steps
        truncated = False

        return (
            self._get_observations(),
            rewards,
            terminated,
            truncated,
            self._get_info()
        )

    def get_state(self):
        return {
            "size": self.size,
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "static_obstacles": self.static_obstacles.copy(),
            "dynamic_obstacles": self.dynamic_obstacles.copy()
        }
