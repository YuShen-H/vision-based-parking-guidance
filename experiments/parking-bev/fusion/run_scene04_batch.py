"""Extend the existing 04 Homography/SENA and corner-repair pipeline to L1–L5."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import torch

from run_corner_continuity_repair import repair
from run_multiplane_sena import (
    build_refiner, composite_surfaces, lot_interior, plane_match_samples, restore_ground,
)
from run_priority_row_repair import make_camera, repair_row, row_plan
from run_scene1_ghost_cleanup import make_mask_rcnn, rectify_all, vehicle_masks
from run_scene3_markings_roofs import estimate_roof_parallax, marking_corridors, project_roofs
from run_scene3_verified_ground import clean_plate, plan_vehicle_surfaces
from run_sena_bev import make_view, reconstruct as homography_sena
from run_verified_ground_batch import matched_pairs
from run_whole_vehicle_fusion import reconstruct as whole_vehicle


WORK = Path(__file__).resolve().parent
SCENES = [(f'L{level}', f'scene_{number:03d}') for level in range(1, 6) for number in range(1, 11)]
ORIGINAL = WORK / 'scene1-5-corner-test'
ORIGINAL_IDS = {('L3', f'scene_{number:03d}'): number for number in range(1, 6)}


def read_frame(folder, geometry, shape=None):
    frame = {name: geometry.read_rgb(folder / f'Parking_Cam_{name}.png') for name in geometry.VIEWS}
    if shape is not None and any(rgb.shape != shape for rgb in frame.values()):
        raise ValueError(f'Unexpected camera image size in {folder}')
    return frame


def make_rows(base, cameras, empty, plan, appearance):
    result = base.copy()
    edit = np.zeros(base.shape[:2], dtype=bool)
    locked = 0
    for row in plan:
        region, mask, paint, _ = repair_row(result, base, cameras, empty, row, appearance)
        edit[region] |= mask
        locked += paint
    if np.any(np.any(result != base, axis=2) & ~edit):
        raise ValueError('Row fusion edited a protected pixel')
    return result, locked


def make_verified_ground(ground, views, pairs, semantic, bays, archive, blocked_archive,
                         vehicle_archive, quality, allowed, corridors, fraction):
    """Generate the same verified ground donor used by the original 04 pipeline."""
    roofs = {name: label.roof for name, label in semantic.items()}
    roof_args = np.zeros_like(ground), views, roofs, pairs, bays, ~allowed
    refiner, _ = build_refiner(plane_match_samples(pairs, views, semantic, bays, allowed.shape), views)
    plain_roof, plain_mask, plain_bays, plain_info = project_roofs(
        *roof_args, use_sena=False, roof_parallax_fallback=fraction)
    local_roof, local_mask, local_bays, local_info = project_roofs(
        *roof_args, plane_refiner=refiner, roof_parallax_fallback=fraction)
    active = np.zeros_like(allowed)
    for record in plain_bays + local_bays:
        left, top, right, bottom = record['bay_bounds_xyxy']
        active[top:bottom, left:right] = True
    plate, _ = restore_ground(ground, active & allowed, archive, blocked_archive, quality, 0)
    bay_index = {bounds: index for index, bounds in enumerate(bays)}
    plain, planes, _ = composite_surfaces(plate, plain_roof, plain_mask, plain_bays, bay_index,
                                         views, semantic, plain_info['estimated_parallax_fraction'])
    local, _, _ = composite_surfaces(plate, local_roof, local_mask, local_bays, bay_index,
                                     views, semantic, local_info['estimated_parallax_fraction'],
                                     refinement=refiner, fixed_planes=planes)
    plain[~allowed] = local[~allowed] = ground[~allowed]
    original_sena = np.any(plain != local, axis=2)
    aligned, exterior, _, _, _ = plan_vehicle_surfaces(
        local, views, pairs, semantic, bays, allowed, roof_parallax_fallback=fraction)
    verified, _, changed, preserved, stats = clean_plate(
        local, archive, vehicle_archive, quality, allowed, aligned | original_sena,
        exterior, corridors, bays, scene_index=0)
    if np.any(changed & (preserved | aligned | original_sena)):
        raise ValueError('Verified ground edited a protected marking or vehicle')
    return verified, {'roof_feature_matches': plain_info['roof_feature_matches'],
                      'roof_parallax_fraction': plain_info['estimated_parallax_fraction'],
                      'repaired_ground_pixels': stats['pixels_changed']}


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path[:0] = [str(args.rig), str(WORK.parent / 'rgb-vehicle-fusion-work'), str(WORK / 'xfeat')]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays, segment_images
    from segmentation import appearance, fixed_white_paint, segment

    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    cv2.setRNGSeed(26)
    originals = [read_frame(args.rig / 'inputs' / f'scene{n}', geometry) for n in range(1, 6)]
    layout = geometry.read_rgb(args.rig / 'results/scene1/ground.png')
    shape = layout.shape[:2]
    camera_shape = next(iter(originals[0].values())).shape
    empty = read_frame(args.dataset / 'L1' / 'scene_001', geometry, camera_shape)
    cams = calibrate(geometry, originals, layout)
    bays = parking_bays()
    allowed = lot_interior(shape, bays)
    corridors = marking_corridors(shape, bays)
    plan_all = list(row_plan(bays, shape, 'all-bays'))
    plan_priority = list(row_plan(bays, shape, 'priority'))
    paint = {name: fixed_white_paint([frame[name] for frame in originals]) for name in geometry.VIEWS}
    feature_model = XFeat(weights=str(WORK / 'xfeat/weights/xfeat.pt'), top_k=3500, detection_threshold=.025)
    sample = originals[2]
    sample_views = {name: make_view(rgb, cams[name], feature_model, shape) for name, rgb in sample.items()}
    sample_roofs = {name: cv2.warpPerspective(segment(rgb, paint[name]).roof, sample_views[name].canvas_to_image,
                    shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) for name, rgb in sample.items()}
    fallback, _, _ = estimate_roof_parallax(sample_views, sample_roofs, matched_pairs(sample_views))
    quality = np.stack([view.quality for view in sample_views.values()])
    owner = quality.argmax(axis=0)
    yy, xx = np.indices(shape)
    history = originals[:4]
    mask_model = history_rgb = history_colour = history_objects = None
    direct_archive = WORK / 'whole-vehicle-fusion'
    known_bays = {row['scene']: {bay['bay'] for bay in row['bays'] if bay['source'] is not None}
                  for row in json.loads((direct_archive / 'metrics.json').read_text('utf-8'))['scenes']}
    results = []

    for level, scene_id in args.scenes:
        dest = args.out / level / scene_id / 'bev.png'
        record_file = dest.with_name('verification.json')
        if not args.check_original and dest.is_file() and record_file.is_file():
            record = json.loads(record_file.read_text(encoding='utf-8'))
            if digest(dest) == record['sha256']:
                results.append(record)
                print(f'{level}/{scene_id}: verified saved output', flush=True)
                continue
        n = ORIGINAL_IDS.get((level, scene_id))
        frame = originals[n - 1] if n else read_frame(args.dataset / level / scene_id, geometry, camera_shape)
        cv2.setRNGSeed(26)
        views = {name: make_view(rgb, cams[name], feature_model, shape) for name, rgb in frame.items()}
        pairs = matched_pairs(views)
        _, early, early_stats = homography_sena(views, bays, pairs)
        cameras = {name: make_camera(rgb, empty[name], cams[name], shape) for name, rgb in frame.items()}
        row_fused, row_locked = make_rows(early, cameras, empty, plan_all, appearance)
        priority, _ = make_rows(early, cameras, empty, plan_priority, appearance)
        ground_stats = None
        if n:
            direct = geometry.read_rgb(direct_archive / 'single-camera' / f'scene{n}.png')
            observed = known_bays[n]
        else:
            semantic = {name: segment(rgb, paint[name]) for name, rgb in frame.items()}
            if mask_model is None:
                mask_model = make_mask_rcnn()
                historical_colour = [{name: cv2.dilate(segment(rgb, paint[name]).vehicle,
                                      np.ones((5, 5), np.uint8)) for name, rgb in past.items()} for past in history]
                history_rgb, history_colour = rectify_all(history, historical_colour, views)
                historical_objects = vehicle_masks(history, segment_images, segment, fixed_white_paint,
                                                   model_device=mask_model, paint=paint)
                _, history_objects = rectify_all(history, historical_objects, views)
            blocked = {name: cv2.dilate(label.vehicle, np.ones((5, 5), np.uint8)) for name, label in semantic.items()}
            rgb, occluded_colour = rectify_all([frame], [blocked], views)
            object_masks = vehicle_masks([frame], segment_images, segment, fixed_white_paint,
                                         model_device=mask_model, paint=paint)
            _, occluded_objects = rectify_all([frame], object_masks, views)
            base = rgb[owner, 0, yy, xx].copy()
            base[quality.max(axis=0) <= 0] = 0
            ground, ground_stats = make_verified_ground(base, views, pairs, semantic, bays,
                np.concatenate((rgb, history_rgb), axis=1), np.concatenate((occluded_colour, history_colour), axis=1),
                np.concatenate((occluded_objects, history_objects), axis=1), quality, allowed, corridors, fallback)
            direct, _, patches = whole_vehicle(ground, views, semantic, pairs, bays, allowed & ~corridors,
                                              roof_parallax_fallback=fallback, apply_sena=False)
            observed = {i + 1 for i in patches}
        proposals = {'early': early, 'direct_camera': direct, 'priority_row': priority}
        result, corner_patches, changed = repair(row_fused, proposals, observed,
                                                 bays, cameras, empty, appearance)
        if result.shape != (*shape, 3) or not np.any(result):
            raise ValueError(f'{level}/{scene_id}: invalid BEV')

        if n:
            final = ORIGINAL / 'corner/scene1-5' / f'scene{n}.png'
            checks = {'early': (early, ORIGINAL / 'early' / final.name),
                      'all_rows': (row_fused, ORIGINAL / 'row-fusion/scene1-5' / final.name),
                      'priority': (priority, ORIGINAL / 'priority/scene1-5' / final.name),
                      '04': (result, final)}
            diff = {key: int(np.any(image != geometry.read_rgb(path), axis=2).sum())
                    for key, (image, path) in checks.items()}
            print(f'{level}/{scene_id}: original pixel differences {diff}', flush=True)
            if any(diff.values()):
                raise ValueError(f'{level}/{scene_id}: failed to reproduce the published 04 output')
            if args.check_original:
                continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name('bev.tmp.png')
        if n:
            shutil.copyfile(final, temp)
        else:
            geometry.write_png(temp, result)
        temp.replace(dest)
        row = {'level': level, 'scene': scene_id, 'image': str(dest.relative_to(args.out).as_posix()),
               'sha256': digest(dest), 'width': shape[1], 'height': shape[0],
               'origin': 'archived_04' if n else 'batch_04', 'camera_pairs': len(pairs),
               'early_corrected_bays': early_stats['corrected_bays'], 'row_protected_paint_pixels': row_locked,
               'direct_vehicle_bays': len(observed), 'corner_pixels_changed': changed,
               'protected_pixels_changed': 0, 'corners': corner_patches}
        if n:
            row['reproduction_pixel_differences'] = diff
        else:
            row['ground'] = ground_stats
        save_json(record_file, row)
        results.append(row)
        print(f'{level}/{scene_id}: saved 04, {len(observed)} observed bays, {changed} corner pixels', flush=True)

    if not args.check_original:
        save_json(args.out / 'manifest.json', {'method': '04-homography-sena-corner-repair',
                  'scene_count': len(results), 'roof_parallax_fallback': fallback, 'scenes': results})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--rig', type=Path, required=True, help='Existing calibrated Scene 1–5 experiment')
    parser.add_argument('--dataset', type=Path, required=True, help='Directory containing L1 through L5')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check-original', action='store_true', help='Compare original Scene 1–5 without writing')
    args = parser.parse_args()
    args.scenes = ORIGINAL_IDS if args.check_original else [*ORIGINAL_IDS, *(s for s in SCENES if s not in ORIGINAL_IDS)]
    run(args)
