"""Package the Scene 1–5 corner-repaired BEVs and their navigation data."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import shutil
import struct


APP = Path(__file__).resolve().parent
WORKSPACE = APP.parent
LANE_LAYOUT = APP / 'all-50/inputs/blender/common'
BEVS = WORKSPACE / 'experiments/parking-bev/results/scene1-5/04-homography-sena-corner-repair'
EVIDENCE = WORKSPACE / 'experiments/parking_test_result'
VARIANT = '04-homography-sena-corner-repair'
DIST = APP / 'dist'
VALIDATION = APP / 'validation'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_layout(geometry):
    width, height = geometry['canvas']
    ground = geometry['ground']
    scale_x = (width - 1) / (ground['xmax'] - ground['xmin'])
    scale_y = (height - 1) / (ground['ymax'] - ground['ymin'])

    def project(x, y):
        return [round((x - ground['xmin']) * scale_x, 3),
                round((ground['ymax'] - y) * scale_y, 3)]

    nodes = {
        row['node_id']: project(float(row['x_world']), float(row['y_world']))
        for row in read_csv(LANE_LAYOUT / 'route_nodes_expanded_v2.csv')
    }
    edges = [
        {'from': row['from_node'], 'to': row['to_node'],
         'distance': float(row['weight']), 'kind': row['kind']}
        for row in read_csv(LANE_LAYOUT / 'route_edges_expanded_v2.csv')
    ]
    slots = []
    for row in read_csv(LANE_LAYOUT / 'parking_slots_expanded_v2.csv'):
        x, y = (float(row[f'center_{axis}_world']) for axis in ('x', 'y'))
        half_width = float(row['width_world']) / 2
        half_depth = float(row['depth_world']) / 2
        left, top = project(x - half_width, y + half_depth)
        right, bottom = project(x + half_width, y - half_depth)
        slots.append({'id': row['slot_id'], 'row': int(row['row']),
                      'bounds': [left, top, right, bottom],
                      'access': row['access_node_id'], 'target': row['target_node_id']})
    return {'width': width, 'height': height, 'nodes': nodes, 'edges': edges, 'slots': slots}


def iou(first, second):
    left, top, right, bottom = first
    x1, y1, x2, y2 = second
    overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - overlap
    return overlap / union


def match_predictions(detections, slots):
    observed_states = {slot['id']: set() for slot in slots}
    for detection in detections:
        xs, ys = zip(*detection['quad'])
        bounds = (min(xs), min(ys), max(xs), max(ys))
        overlap, slot_id = max((iou(slot['bounds'], bounds), slot['id']) for slot in slots)
        state = detection.get('occupancy')
        if overlap >= 0.5 and state in ('empty', 'occupied'):
            observed_states[slot_id].add(state)
    return {slot_id: next(iter(states)) if len(states) == 1 else 'unknown'
            for slot_id, states in observed_states.items()}


def prepare(geometry_path, predictions_path):
    layout = load_layout(read_json(geometry_path))
    evaluation = read_json(EVIDENCE / 'evaluation.json')
    benchmarks = {record['scene']: record for record in evaluation['results'][VARIANT]['images']}
    records = {PureWindowsPath(record['image']).stem: record['slots']
               for record in read_json(predictions_path)
               if PureWindowsPath(record['image']).parent.name == VARIANT}
    scenes = []
    for number in range(1, 6):
        name = f'scene{number}'
        image = BEVS / f'{name}.png'
        content = image.read_bytes()
        size = struct.unpack('>II', content[16:24])
        benchmark = benchmarks[name]
        checksum = sha256(content).hexdigest()
        if size != (layout['width'], layout['height']) or checksum != benchmark['sha256']:
            raise ValueError(f'{image.name} does not match the evaluated 04 image')

        detection = match_predictions(records[name], layout['slots'])
        counts = {state: list(detection.values()).count(state) for state in ('empty', 'occupied', 'unknown')}
        if predictions_path.resolve() == (EVIDENCE / 'predictions.json').resolve() and any(
            counts[state] != benchmark[f'predicted_{state}'] for state in ('empty', 'occupied')
        ):
            raise ValueError(f'{name}: occupancy counts diverged from the archived 04 evaluation')
        scenes.append({'id': name, 'label': f'Scene {number}', 'image': f'maps/{image.name}',
                       'image_sha256': checksum, 'detection': detection})
        print(f'{name}: {counts["empty"]} empty, {counts["occupied"]} occupied, {counts["unknown"]} unknown')

    maps = DIST / 'maps'
    maps.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        filename = f'{scene["id"]}.png'
        shutil.copyfile(BEVS / filename, maps / filename)
    layout['scenes'] = scenes
    (DIST / 'navigation-data.js').write_text(
        f'globalThis.navigationData = {json.dumps(layout, indent=2, ensure_ascii=False)};\n',
        encoding='utf-8')
    VALIDATION.mkdir(exist_ok=True)
    inputs = {'variant': VARIANT, 'predictions_sha256': sha256(predictions_path.read_bytes()).hexdigest(),
              'start_node': 'ENTRY', **layout}
    (VALIDATION / 'navigation-input.json').write_text(
        json.dumps(inputs, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', required=True, type=Path,
                        help='geometry.json from the Scene 1–5 BEV run')
    parser.add_argument('--predictions', type=Path, default=EVIDENCE / 'predictions.json')
    args = parser.parse_args()
    prepare(args.geometry, args.predictions)
