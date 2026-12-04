"""Adapt Lot 4's directed scene graph to the existing A* and Neural A* planners."""

from math import dist

import cv2
import numpy as np
import torch

from train import NeuralAstar, astar


GRID_SIZE = 64


class LotRouteComparison:
    def __init__(self, nodes, graph, world_corners, slots, checkpoint):
        self.nodes = nodes
        self.graph = graph
        self.parking_nodes = {
            node for slot in slots.values() for node in (slot.access_node_id, slot.target_node_id)
        }
        self.cell_by_node = self.assign_cells(nodes, world_corners)
        self.node_by_cell = {cell: node for node, cell in self.cell_by_node.items()}
        # Exported weights and coordinates are rounded independently. Use a
        # lower bound that stays admissible for every edge, including zero links.
        self.distance_scale = min(
            (weight / dist(nodes[source], nodes[target])
             for source, neighbors in graph.items() for target, weight in neighbors
             if nodes[source] != nodes[target]),
            default=1.0,
        )
        torch.set_num_threads(min(4, torch.get_num_threads()))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = NeuralAstar(encoder_arch="CNN", encoder_depth=state["encoder_depth"], Tmax=1.0)
        self.model.load_state_dict(state["model_state_dict"])
        self.model.eval()

    @staticmethod
    def assign_cells(nodes, world_corners):
        corners = np.asarray(world_corners)
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        scale = (GRID_SIZE - 3) / max(upper - lower)
        used = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        cells = {}
        for node, (x, y) in nodes.items():
            cell = (
                round((upper[1] - y) * scale) + 1,
                round((x - lower[0]) * scale) + 1,
            )
            if not all(0 <= coordinate < GRID_SIZE for coordinate in cell):
                raise ValueError(f"Route node outside Lot 4: {node}")
            # Nodes at the same world position still have different outgoing links.
            if used[cell]:
                free = np.argwhere(~used)
                closest = np.square(free - cell).sum(axis=1).argmin()
                cell = tuple(free[closest])
            cells[node] = cell
            used[cell] = True
        return cells

    def compare(self, source, slot):
        blocked = self.parking_nodes - {slot.access_node_id, slot.target_node_id}
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        weights = {}
        for node, neighbors in self.graph.items():
            if node in blocked:
                continue
            start = self.cell_by_node[node]
            for neighbor, weight in neighbors:
                if neighbor in blocked:
                    continue
                stop = self.cell_by_node[neighbor]
                key = start, stop
                weights[key] = min(weight, weights.get(key, weight))
                cv2.line(grid, start[::-1], stop[::-1], 1.0)

        transitions = {}
        for (start, stop), weight in weights.items():
            transitions.setdefault(start, []).append((stop, weight))
        start = self.cell_by_node[source]
        goal = self.cell_by_node[slot.target_node_id]
        grid[start] = grid[goal] = 1

        def heuristic(cell):
            return dist(self.nodes[self.node_by_cell[cell]], self.nodes[slot.target_node_id]) * self.distance_scale

        plain_path, expanded = astar(grid, start, goal, transitions, heuristic)
        if plain_path is None:
            return None

        source_map, goal_map = np.zeros_like(grid), np.zeros_like(grid)
        source_map[start], goal_map[goal] = 1, 1
        road_starts, road_ends = np.asarray(list(weights)).transpose(1, 2, 0)
        links = np.stack((np.ravel_multi_index(road_starts, grid.shape),
                          np.ravel_multi_index(road_ends, grid.shape)))
        map_tensor, source_tensor, goal_tensor = (
            torch.from_numpy(array)[None, None] for array in (grid, source_map, goal_map)
        )
        with torch.inference_mode():
            output = self.model(map_tensor, source_tensor, goal_tensor, transitions=torch.from_numpy(links))
        neural_cells = output.paths[0, 0].numpy().astype(bool)
        if neural_cells[start] and neural_cells[goal]:
            neural_path, _ = astar(neural_cells, start, goal, transitions, heuristic)
        else:
            neural_path = None
        if neural_path is None or len(neural_path) != int(neural_cells.sum()):
            raise ValueError(f"Neural A* did not produce a valid directed path for {slot.slot_id}")

        def describe(path, expanded_count):
            return {
                "node_ids": [self.node_by_cell[cell] for cell in path],
                "distance_world": round(sum(weights[a, b] for a, b in zip(path, path[1:])), 6),
                "expanded_nodes": expanded_count,
            }

        return {
            "astar": describe(plain_path, expanded),
            "neural_astar": describe(neural_path, int(output.histories.sum().item())),
        }
