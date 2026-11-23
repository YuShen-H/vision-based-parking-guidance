import csv
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite


@dataclass(frozen=True)
class Slot:
    slot_id: str
    polygon: tuple
    state: str
    access_node_id: str


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_layout(scene):
    slots = {}
    for row in read_rows(scene / "parking_slots_v4.csv"):
        slot_id = row["slot_id"]
        polygon = tuple(
            (float(row[f"p{corner}_world_x"]), float(row[f"p{corner}_world_y"]))
            for corner in range(1, 5)
        )
        if slot_id in slots or row["occupied"] not in {"0", "1"}:
            raise ValueError(f"Invalid or repeated slot {slot_id}")
        state = "occupied" if row["occupied"] == "1" else "empty"
        slots[slot_id] = Slot(slot_id, polygon, state, row["access_node_id"])

    nodes = {}
    for row in read_rows(scene / "route_nodes_v4.csv"):
        node_id = row["node_id"]
        if node_id in nodes:
            raise ValueError(f"Repeated route node {node_id}")
        nodes[node_id] = float(row["world_x"]), float(row["world_y"])

    graph = defaultdict(list)
    for row in read_rows(scene / "route_edges_v4.csv"):
        source, target = row["from_node"], row["to_node"]
        weight = float(row["weight"])
        if source not in nodes or target not in nodes or not isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid route edge {row['edge_id']}: {source} -> {target}")
        graph[source].append((target, weight))

    if "ENTRY" not in nodes or not slots:
        raise ValueError("Lot 4 requires an ENTRY route node and at least one parking slot")
    for slot in slots.values():
        if slot.access_node_id not in nodes:
            raise ValueError(f"Missing access node for {slot.slot_id}: {slot.access_node_id}")
    return slots, nodes, graph


def routes_from_entry(slots, graph, states):
    distances = {"ENTRY": 0.0}
    previous = {}
    queue = [(0.0, "ENTRY")]
    while queue:
        cost, node = heappop(queue)
        if cost != distances[node]:
            continue
        for neighbor, weight in graph[node]:
            new_cost = cost + weight
            if new_cost < distances.get(neighbor, inf):
                distances[neighbor] = new_cost
                previous[neighbor] = node
                heappush(queue, (new_cost, neighbor))

    routes = {}
    for slot_id, slot in slots.items():
        target = slot.access_node_id
        if states[slot_id] != "empty" or target not in distances:
            continue
        path = [target]
        while path[-1] != "ENTRY":
            path.append(previous[path[-1]])
        routes[slot_id] = {
            "access_node_id": target,
            "distance_world": round(distances[target], 5),
            "node_ids": list(reversed(path)),
        }
    return dict(sorted(routes.items(), key=lambda item: (item[1]["distance_world"], item[0])))
