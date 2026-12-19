import numpy as np
import random


class WarehouseEnv:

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
        arrival_rate=0.15,
        seed=None
    ):
        self.size = size
        self.num_robots = num_robots
        self.max_steps = max_steps
        self.dynamic_obstacles_enabled = dynamic_obstacles
        self.arrival_rate = arrival_rate

        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.static_obstacles = set()
        self.dynamic_obstacles = set()

        self._create_warehouse()

        self.reset(seed)

    def _create_warehouse(self):
        self.static_obstacles.clear()

        for row in range(2, self.size - 2):
            for col in [2, 3, 6, 7]:
                self.static_obstacles.add((row, col))

        self.static_obstacles.discard((4, 2))
        self.static_obstacles.discard((5, 7))

    def _valid(self, position):
        r, c = position

        return (
            0 <= r < self.size
            and 0 <= c < self.size
            and position not in self.static_obstacles
            and position not in self.dynamic_obstacles
        )

    def _free_cells(self):
        occupied = set(self.positions) | set(self.goals)

        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self._valid((r, c))
            and (r, c) not in occupied
        ]

    def _new_order(self):
        cells = self._free_cells()

        if len(cells) < 2:
            return None

        pickup = self.rng.choice(cells)
        cells.remove(pickup)
        delivery = self.rng.choice(cells)

        return {
            "pickup": pickup,
            "delivery": delivery,
            "created_at": self.step_count
        }

    def _assign_orders(self):
        for i in range(self.num_robots):
            if self.orders[i] is None and self.order_queue:
                order = self.order_queue.pop(0)
                self.orders[i] = {
                    **order,
                    "status": "to_pickup"
                }
                self.goals[i] = order["pickup"]

    def _generate_arrivals(self):
        if self.rng.random() < self.arrival_rate:
            order = self._new_order()

            if order is not None:
                self.order_queue.append(order)

    def _create_dynamic_obstacles(self):
        self.dynamic_obstacles.clear()

        if not self.dynamic_obstacles_enabled:
            return

        if self.rng.random() < 0.10:
            candidates = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if (r, c) not in self.static_obstacles
                and (r, c) not in self.positions
                and (r, c) not in self.goals
            ]

            if candidates:
                self.dynamic_obstacles.add(
                    self.rng.choice(candidates)
                )

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
            self.np_rng = np.random.default_rng(seed)

        self.step_count = 0
        self.delivered_orders = 0
        self.collision_count = 0
        self.deadlock_count = 0
        self.energy_consumed = 0
        self.delivery_times = []
        self.order_queue = []

        self.dynamic_obstacles = set()

        starts = [
            (0, 0),
            (0, self.size - 1),
            (self.size - 1, 0),
            (self.size - 1, self.size - 1),
            (0, self.size // 2),
            (self.size - 1, self.size // 2),
            (self.size // 2, 0),
            (self.size // 2, self.size - 1)
        ]

        if self.num_robots > len(starts):
            raise ValueError("Maximum supported robots in this layout: 8")

        self.positions = starts[:self.num_robots]
        self.goals = [None] * self.num_robots
        self.orders = [None] * self.num_robots
        self.waiting_steps = [0] * self.num_robots

        # Initial orders: one for each robot.
        for _ in range(self.num_robots):
            order = self._new_order()
            if order is not None:
                self.order_queue.append(order)

        self._assign_orders()

        return self._get_observations(), self._get_info()

    def _get_observations(self):
        observations = []

        for i, (r, c) in enumerate(self.positions):
            goal = self.goals[i]

            if goal is None:
                gr, gc = r, c
            else:
                gr, gc = goal

            observations.append([
                r / self.size,
                c / self.size,
                gr / self.size,
                gc / self.size,
                (gr - r) / self.size,
                (gc - c) / self.size,
                min(self.waiting_steps[i], 20) / 20,
                len(self.dynamic_obstacles) / self.size,
                self.step_count / self.max_steps
            ])

        return np.asarray(observations, dtype=np.float32)

    def _get_info(self):
        return {
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "delivered_orders": self.delivered_orders,
            "collisions": self.collision_count,
            "deadlocks": self.deadlock_count,
            "energy": self.energy_consumed,
            "queue_length": len(self.order_queue)
        }

    def _detect_deadlock(self):
        """
        Detect a simple waiting cycle.

        A robot is considered blocked when its intended next cell
        is occupied by another robot that is also waiting.
        """

        dependencies = {}

        for i in range(self.num_robots):
            if self.goals[i] is None or self.waiting_steps[i] < 3:
                continue

            r, c = self.positions[i]
            gr, gc = self.goals[i]

            if abs(gr - r) >= abs(gc - c):
                candidate = (r + (1 if gr > r else -1), c) if gr != r else (r, c + (1 if gc > c else -1))
            else:
                candidate = (r, c + (1 if gc > c else -1))

            for j, position in enumerate(self.positions):
                if i != j and candidate == position:
                    dependencies[i] = j

        for start in dependencies:
            seen = set()
            current = start

            while current in dependencies:
                if current in seen:
                    return True
                seen.add(current)
                current = dependencies[current]

        return False

    def step(self, actions):
        if len(actions) != self.num_robots:
            raise ValueError("One action is required for each robot.")

        self.step_count += 1

        self._create_dynamic_obstacles()
        self._generate_arrivals()
        self._assign_orders()

        old_positions = self.positions.copy()
        proposed = []

        for i, action in enumerate(actions):
            if self.goals[i] is None:
                proposed.append(old_positions[i])
                continue

            dr, dc = self.ACTIONS[int(action)]
            r, c = old_positions[i]
            candidate = (r + dr, c + dc)

            proposed.append(
                candidate if self._valid(candidate) else old_positions[i]
            )

        rejected = set()

        for i in range(self.num_robots):
            for j in range(i + 1, self.num_robots):
                if proposed[i] == proposed[j]:
                    rejected.update([i, j])

                if (
                    proposed[i] == old_positions[j]
                    and proposed[j] == old_positions[i]
                    and old_positions[i] != old_positions[j]
                ):
                    rejected.update([i, j])

        rewards = np.full(self.num_robots, -0.1, dtype=np.float32)

        for i in range(self.num_robots):
            if i in rejected:
                proposed[i] = old_positions[i]
                rewards[i] -= 1
                self.collision_count += 1

            elif proposed[i] != old_positions[i]:
                self.energy_consumed += 1
                self.waiting_steps[i] = 0

            else:
                if self.goals[i] is not None:
                    self.waiting_steps[i] += 1

        self.positions = proposed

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
                rewards[i] += 2

            elif (
                order["status"] == "to_delivery"
                and self.positions[i] == order["delivery"]
            ):
                rewards[i] += 10
                self.delivered_orders += 1

                self.delivery_times.append(
                    self.step_count - order["created_at"]
                )

                self.orders[i] = None
                self.goals[i] = None
                self.waiting_steps[i] = 0

        if self._detect_deadlock():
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
