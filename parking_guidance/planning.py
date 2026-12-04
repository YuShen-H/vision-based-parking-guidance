import csv
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Slot:
    slot_id: str
    polygon: tuple
    access_node_id: str
    target_node_id: str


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
        if slot_id in slots:
            raise ValueError(f"Repeated slot {slot_id}")
        slots[slot_id] = Slot(slot_id, polygon, row["access_node_id"], row["target_node_id"])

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
        if slot.access_node_id not in nodes or slot.target_node_id not in nodes:
            raise ValueError(f"Missing access or target node for {slot.slot_id}")
    return slots, nodes, graph
