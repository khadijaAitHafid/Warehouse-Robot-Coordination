import heapq
from collections import deque


class ConflictBasedSearch:

    def __init__(self, size, obstacles, max_iterations=300):
        self.size = size
        self.obstacles = set(obstacles)
        self.max_iterations = max_iterations

        self.moves = [
            (0, 0),
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        ]

    def _valid(self, position):
        r, c = position

        return (
            0 <= r < self.size
            and 0 <= c < self.size
            and position not in self.obstacles
        )

    def _neighbors(self, position):
        r, c = position

        result = []

        for dr, dc in self.moves:
            nxt = (r + dr, c + dc)

            if self._valid(nxt):
                result.append(nxt)

        return result

    def _violates_constraint(
        self, agent, current, nxt, time, constraints
    ):
        for constraint in constraints:

            a, kind, p1, p2, t = constraint

            if a != agent:
                continue

            if kind == "vertex":
                if nxt == p1 and time + 1 == t:
                    return True

            elif kind == "edge":
                if (
                    current == p1
                    and nxt == p2
                    and time == t
                ):
                    return True

        return False

    def _low_level_search(
        self, start, goal, agent, constraints
    ):

        queue = deque([(start, 0)])
        parent = {(start, 0): None}

        horizon = self.size * self.size * 2

        while queue:

            position, time = queue.popleft()

            if position == goal:
                path = []
                state = (position, time)

                while state is not None:
                    path.append(state[0])
                    state = parent[state]

                return path[::-1]

            if time >= horizon:
                continue

            for nxt in self._neighbors(position):

                if self._violates_constraint(
                    agent,
                    position,
                    nxt,
                    time,
                    constraints
                ):
                    continue

                state = (nxt, time + 1)

                if state not in parent:
                    parent[state] = (position, time)
                    queue.append(state)

        return None

    def _position_at(self, path, time):
        return path[min(time, len(path) - 1)]

    def _find_conflict(self, paths):

        max_time = max(len(p) for p in paths)

        for t in range(max_time):

            for i in range(len(paths)):
                for j in range(i + 1, len(paths)):

                    pi = self._position_at(paths[i], t)
                    pj = self._position_at(paths[j], t)

                    if pi == pj:
                        return {
                            "type": "vertex",
                            "agent1": i,
                            "agent2": j,
                            "position": pi,
                            "time": t
                        }

                    if t > 0:

                        old_i = self._position_at(paths[i], t - 1)
                        old_j = self._position_at(paths[j], t - 1)

                        if old_i == pj and old_j == pi:
                            return {
                                "type": "edge",
                                "agent1": i,
                                "agent2": j,
                                "old1": old_i,
                                "old2": old_j,
                                "time": t - 1
                            }

        return None

    def plan(self, starts, goals):

        constraints = []
        paths = []

        for i in range(len(starts)):

            path = self._low_level_search(
                starts[i],
                goals[i],
                i,
                constraints
            )

            if path is None:
                return None

            paths.append(path)

        open_list = []
        counter = 0

        def calculate_cost(paths):
            return sum(len(p) - 1 for p in paths)

        heapq.heappush(
            open_list,
            (calculate_cost(paths), counter, constraints, paths)
        )

        iterations = 0

        while open_list:

            iterations += 1

            if iterations > self.max_iterations:
                return None

            _, _, current_constraints, current_paths = heapq.heappop(
                open_list
            )

            conflict = self._find_conflict(current_paths)

            if conflict is None:
                return current_paths

            for agent in (
                conflict["agent1"],
                conflict["agent2"]
            ):

                new_constraints = list(current_constraints)

                if conflict["type"] == "vertex":

                    new_constraints.append((
                        agent,
                        "vertex",
                        conflict["position"],
                        None,
                        conflict["time"]
                    ))

                else:

                    if agent == conflict["agent1"]:
                        p1 = conflict["old1"]
                        p2 = conflict["old2"]
                    else:
                        p1 = conflict["old2"]
                        p2 = conflict["old1"]

                    new_constraints.append((
                        agent,
                        "edge",
                        p1,
                        p2,
                        conflict["time"]
                    ))

                new_path = self._low_level_search(
                    starts[agent],
                    goals[agent],
                    agent,
                    new_constraints
                )

                if new_path is None:
                    continue

                new_paths = list(current_paths)
                new_paths[agent] = new_path

                counter += 1

                heapq.heappush(
                    open_list,
                    (
                        calculate_cost(new_paths),
                        counter,
                        new_constraints,
                        new_paths
                    )
                )

        return None
