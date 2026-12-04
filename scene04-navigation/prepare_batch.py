"""Join 50 BEVs, teammate detections and Blender labels by scene and slot ID."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import struct

from prepare_data import APP, VALIDATION, VARIANT, match_predictions, read_csv, read_json


BATCH = APP / 'all-50'
BEVS = BATCH / 'dist/maps'
BLENDER = BATCH / 'inputs/blender'
MANIFEST = BATCH / 'inputs/fusion-manifest.json'
LAYOUT = VALIDATION / 'navigation-input.json'
SLOT_TABLE = 'parking_slots_expanded_v2.csv'
STATES = ('empty', 'occupied', 'unknown')


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def detection_by_scene(path):
    detections = {}
    for record in read_json(path):
        source = PurePosixPath(record['image'].replace('\\', '/'))
        key = '/'.join(source.parts[-3:])
        if source.name != 'bev.png' or key in detections or not record['slots']:
            raise ValueError(f'Unexpected or empty prediction record: {key}')
        detections[key] = record['slots']
    return detections


def prepare(predictions, out):
    layout = read_json(LAYOUT)
    manifest = read_json(MANIFEST)
    expected_images = {f'{level}/scene_{number:03}/bev.png' for level in ('L1', 'L2', 'L3', 'L4', 'L5')
                       for number in range(1, 11)}
    detections = detection_by_scene(predictions)
    if (len(manifest['scenes']) != len(expected_images) or manifest['scene_count'] != len(expected_images)
            or manifest['method'] != VARIANT
            or {scene['image'] for scene in manifest['scenes']} != expected_images
            or detections.keys() != expected_images):
        raise ValueError('The fusion manifest and the prediction file must cover the same 50 scenes')

    slot_ids = {slot['id'] for slot in layout['slots']}
    common_slots = read_csv(BLENDER / 'common' / SLOT_TABLE)
    geometry = {row['slot_id']: {key: value for key, value in row.items() if key != 'occupied'}
                for row in common_slots}
    if geometry.keys() != slot_ids:
        raise ValueError('The Blender slot IDs differ from the calibrated navigation layout')
    for slot in layout['slots']:
        row = geometry[slot['id']]
        if (slot['row'], slot['access'], slot['target']) != (
                int(row['row']), row['access_node_id'], row['target_node_id']):
            raise ValueError(f'{slot["id"]}: parking access differs from Blender')

    graph_files = {name: (BLENDER / 'common' / name).read_bytes()
                   for name in ('route_nodes_expanded_v2.csv', 'route_edges_expanded_v2.csv')}
    nodes = {row['node_id'] for row in read_csv(BLENDER / 'common/route_nodes_expanded_v2.csv')}
    edges = {(row['from_node'], row['to_node'], float(row['weight']), row['kind'])
             for row in read_csv(BLENDER / 'common/route_edges_expanded_v2.csv')}
    if nodes != layout['nodes'].keys() or edges != {
            (edge['from'], edge['to'], edge['distance'], edge['kind']) for edge in layout['edges']}:
        raise ValueError('The Blender lane graph differs from the calibrated navigation layout')

    blender_manifest = {(row['level'], row['scene_id']): row
                        for row in read_csv(BLENDER / 'augmentation_manifest.csv')}
    scenes = []
    for scene in sorted(manifest['scenes'], key=lambda item: (item['level'], item['scene'])):
        level, scene_id = scene['level'], scene['scene']
        key = f'{level}/{scene_id}'
        image = f'{key}/bev.png'
        content = (BEVS / image).read_bytes()
        digest = sha256(content).hexdigest()
        if (scene['image'] != image or digest != scene['sha256']
                or struct.unpack('>II', content[16:24]) != (layout['width'], layout['height'])):
            raise ValueError(f'{key}: BEV differs from the calibrated 04 manifest')
        raw = BLENDER / key
        if any((raw / name).read_bytes() != data for name, data in graph_files.items()):
            raise ValueError(f'{key}: the directed lane graph changed between scenes')
        truth = {}
        for row in read_csv(raw / SLOT_TABLE):
            occupied = row.pop('occupied')
            slot_id = row['slot_id']
            if row != geometry.get(slot_id) or slot_id in truth or occupied not in ('0', '1'):
                raise ValueError(f'{key}/{slot_id}: invalid Blender slot geometry or label')
            truth[slot_id] = 'occupied' if occupied == '1' else 'empty'
        reference = blender_manifest[level, scene_id]
        if (truth.keys() != slot_ids or reference['status'] != 'complete'
                or list(truth.values()).count('occupied') != int(reference['occupied_count'])
                or list(truth.values()).count('empty') != int(reference['vacant_count'])):
            raise ValueError(f'{key}: Blender labels do not agree with the source manifest')

        detected = match_predictions(detections[image], layout['slots'])
        scenes.append({
            'id': key, 'level': level, 'label': f'{level} · Scene {int(scene_id[-3:]):02}',
            'image': f'maps/{image}', 'image_sha256': digest,
            'detection': detected, 'ground_truth': truth,
        })

    payload = {key: layout[key] for key in ('variant', 'start_node', 'width', 'height', 'nodes', 'edges', 'slots')}
    payload.update({
        'predictions_sha256': sha256(predictions.read_bytes()).hexdigest(),
        'manifest_sha256': sha256((MANIFEST).read_bytes()).hexdigest(),
        'layout_sha256': sha256(LAYOUT.read_bytes()).hexdigest(),
        'minimum_slot_iou': 0.5,
        'scenes': scenes,
    })
    write_json(out / 'metrics/navigation-input.json', payload)
    print(f'Prepared {len(scenes)} verified scenes, {len(slot_ids)} slots and {len(edges)} directed edges')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=BATCH / 'inputs/predictions.json')
    parser.add_argument('--out', type=Path, default=BATCH)
    args = parser.parse_args()
    prepare(args.predictions, args.out)
