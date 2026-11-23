import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isclose, isfinite


@dataclass(frozen=True)
class Slot:
    slot_id: str
    polygon: tuple
    state: str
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
        if slot_id in slots or row["occupied"] not in {"0", "1"}:
            raise ValueError(f"Invalid or repeated slot {slot_id}")
        state = "occupied" if row["occupied"] == "1" else "empty"
        slots[slot_id] = Slot(slot_id, polygon, state, row["access_node_id"], row["target_node_id"])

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


def read_scene_routes(scene, slots, graph):
    path = scene / "routes_v4.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run the Lot 4 Blender generator to export its routes.")
    export = json.loads(path.read_text(encoding="utf-8"))
    routes = export["routes"]
    if export["source_node"] != "ENTRY" or routes.keys() != slots.keys():
        raise ValueError("Blender route export does not match this scene's entrance and slots")

    for slot_id, route in routes.items():
        slot = slots[slot_id]
        nodes = route["node_ids"]
        if (len(nodes) < 3 or nodes[0] != export["source_node"]
                or nodes[-2:] != [slot.access_node_id, slot.target_node_id]
                or route["target_node_id"] != slot.target_node_id):
            raise ValueError(f"Blender route for {slot_id} has mismatched endpoints")
        distance = 0.0
        for start, end in zip(nodes, nodes[1:]):
            weights = [weight for neighbor, weight in graph.get(start, ()) if neighbor == end]
            if not weights:
                raise ValueError(f"Blender route for {slot_id} uses a missing edge: {start} -> {end}")
            distance += min(weights)
        if not isclose(distance, route["distance_world"], rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Blender route for {slot_id} does not match the scene's edge weights")

    return export
