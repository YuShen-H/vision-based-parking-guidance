"""Compare A* and Neural A* on the 04 detection destinations."""

import argparse
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import numpy as np
import torch

from prepare_data import VALIDATION, WORKSPACE


PLANNERS = WORKSPACE / 'experiments/neural-astar'
sys.path.insert(0, str(PLANNERS))
from compare_lot_routes import GRID_SIZE, LotRouteComparison
from train import astar


CHECKPOINT = VALIDATION / 'neural-astar-model.pt'
METHODS = ('astar', 'neural_astar')


def shortest_distances(nodes, edges, source):
    """Independent Bellman–Ford reference on the original weighted graph."""
    distances = dict.fromkeys(nodes, float('inf'))
    distances[source] = 0.0
    for _ in range(len(nodes) - 1):
        changed = False
        for edge in edges:
            start, end = edge['from'], edge['to']
            candidate = distances[start] + edge['distance']
            if candidate < distances[end]:
                distances[end] = candidate
                changed = True
        if not changed:
            break
    return distances


def check_path(route, source, slot, edges, nodes):
    ids = route['node_ids']
    if ids[0] != source or ids[-2:] != [slot.access_node_id, slot.target_node_id]:
        raise ValueError(f'{slot.slot_id}: route endpoints or parking approach are incorrect')
    steps = [edges.get(pair) for pair in zip(ids, ids[1:])]
    if any(step is None for step in steps):
        raise ValueError(f'{slot.slot_id}: route traverses a missing or reversed edge')
    if (any(step['kind'] not in ('road', 'entrance') for step in steps[:-2])
            or [step['kind'] for step in steps[-2:]] != ['parking_access', 'parking_entry']):
        raise ValueError(f'{slot.slot_id}: route left the roadway before its final parking approach')
    if not isclose(sum(step['distance'] for step in steps), route['distance_world'], abs_tol=1e-6):
        raise ValueError(f'{slot.slot_id}: route length differs from edge weights')
    x, y = nodes[slot.target_node_id]
    left, top, right, bottom = slot.bounds
    if not (left < x < right and top < y < bottom):
        raise ValueError(f'{slot.slot_id}: route does not end inside the selected slot')


def astar_after_neural_failure(runner, source, slot):
    """Retain the conventional result if the shared adapter rejects a neural path."""
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    allowed = set(runner.nodes) - (runner.parking_nodes - {slot.access_node_id, slot.target_node_id})
    transitions = {}
    for node in allowed:
        cell = runner.cell_by_node[node]
        grid[cell] = 1
        transitions[cell] = [(runner.cell_by_node[end], weight) for end, weight in runner.graph[node]
                             if end in allowed]

    def heuristic(cell):
        return dist(runner.nodes[runner.node_by_cell[cell]], runner.nodes[slot.target_node_id]) * runner.distance_scale

    path, expanded = astar(grid, runner.cell_by_node[source], runner.cell_by_node[slot.target_node_id],
                           transitions, heuristic)
    if path is None:
        return None
    ids = [runner.node_by_cell[cell] for cell in path]
    length = sum(dict(runner.graph[start])[stop] for start, stop in zip(ids, ids[1:]))
    return {'node_ids': ids, 'distance_world': round(length, 6), 'expanded_nodes': expanded}


def summarize(results, destinations):
    subset = [results[slot] for slot in destinations]
    summary = {}
    for method in METHODS:
        routes = [item[method] for item in subset if item[method] is not None]
        shortest = sum(isclose(item[method]['distance_world'], item['shortest_distance'], abs_tol=1e-6)
                       for item in subset if item[method] is not None)
        summary[method] = {
            'total': len(subset), 'legal_routes': len(routes), 'shortest_routes': shortest,
            'mean_distance': round(mean(route['distance_world'] for route in routes), 6) if routes else None,
            'mean_expanded_nodes': round(mean(route['expanded_nodes'] for route in routes), 6) if routes else None,
        }
    return summary


def run(input_path, checkpoint, out):
    inputs = json.loads(input_path.read_text(encoding='utf-8'))
    source = inputs['start_node']
    pixels = inputs['nodes']
    # The existing adapter expects Cartesian coordinates for its rasterization.
    nodes = {node: (x, -y) for node, (x, y) in pixels.items()}
    graph = {node: [] for node in nodes}
    edges = {}
    for edge in inputs['edges']:
        key = edge['from'], edge['to']
        if key in edges or not (edge['distance'] > 0):
            raise ValueError(f'Invalid directed edge {key}')
        graph[key[0]].append((key[1], edge['distance']))
        edges[key] = edge
    reference = shortest_distances(nodes, inputs['edges'], source)
    slots = {slot['id']: SimpleNamespace(slot_id=slot['id'], access_node_id=slot['access'],
                                         target_node_id=slot['target'], bounds=slot['bounds'])
             for slot in inputs['slots']}
    cases = [(scene['id'], slot_id) for scene in inputs['scenes']
             for slot_id, state in scene['detection'].items() if state == 'empty']
    destinations = sorted({slot for _, slot in cases})
    bounds = [(0, -inputs['height']), (inputs['width'], 0)]
    runner = LotRouteComparison(nodes, graph, bounds, slots, checkpoint)

    results = {}
    for slot_id in destinations:
        slot = slots[slot_id]
        error = None
        try:
            routes = runner.compare(source, slot)
        except ValueError as exc:
            if not str(exc).startswith('Neural A* did not produce a valid directed path'):
                raise
            error = str(exc)
            routes = {'astar': astar_after_neural_failure(runner, source, slot), 'neural_astar': None}
        if routes is None or routes['astar'] is None:
            raise ValueError(f'{slot_id}: A* found no route from {source}')

        for route in routes.values():
            if route is not None:
                check_path(route, source, slot, edges, pixels)
        shortest = reference[slot.target_node_id]
        if not isclose(routes['astar']['distance_world'], shortest, abs_tol=1e-6):
            raise ValueError(f'{slot_id}: A* disagrees with the independent shortest distance')
        results[slot_id] = {'shortest_distance': round(shortest, 6), **routes, 'neural_error': error}

    checkpoint_state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    summary = {
        'variant': inputs['variant'], 'start_node': source,
        'input_sha256': sha256(input_path.read_bytes()).hexdigest(),
        'checkpoint': {'file': checkpoint.name, 'sha256': sha256(checkpoint.read_bytes()).hexdigest(),
                       'training_arguments': checkpoint_state.get('args'), 'device_used': 'cpu'},
        'distance_unit': 'scene world units',
        'scene_slot_cases': summarize(results, [slot for _, slot in cases]),
        'unique_destinations': summarize(results, destinations),
        'by_scene': {scene['id']: summarize(results, [slot for key, slot in cases if key == scene['id']])
                     for scene in inputs['scenes']},
    }
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (('summary.json', summary), ('routes.json', results)):
        (out / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    with (out / 'cases.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        truth_by_scene = {scene['id']: scene['ground_truth'] for scene in inputs['scenes'] if 'ground_truth' in scene}
        header = ['scene', 'slot_id', 'method', 'legal_route', 'distance', 'shortest_distance',
                  'excess_distance', 'expanded_nodes']
        writer.writerow(header + (['blender_ground_truth'] if truth_by_scene else []))
        for scene, slot in cases:
            item = results[slot]
            for method in METHODS:
                route = item[method]
                length = route['distance_world'] if route else None
                excess = round(length - item['shortest_distance'], 6) if route else None
                row = [scene, slot, method, route is not None, length, item['shortest_distance'],
                       excess, route['expanded_nodes'] if route else None]
                writer.writerow(row + ([truth_by_scene[scene][slot]] if truth_by_scene else []))
    print(json.dumps(summary['unique_destinations'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=VALIDATION / 'navigation-input.json')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--out', type=Path, default=VALIDATION)
    args = parser.parse_args()
    run(args.input, args.checkpoint, args.out)
