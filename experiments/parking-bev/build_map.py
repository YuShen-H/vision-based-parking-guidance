import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def project(points, matrix):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def read_views(folder, camera_names):
    images = {}
    for name in camera_names:
        prefix = f'Parking_Cam_{name}'
        candidates = [*folder.glob(f'{prefix}_0.png'),
                      *folder.glob(f'{prefix}.[0-9][0-9][0-9]_0.png')]
        if len(candidates) != 1:
            raise ValueError(f'Expected one {name} PNG in {folder}, got {len(candidates)}')
        images[name] = read_image(candidates[0])
    return images


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Could not decode {path}')
    return image


def save_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f'Could not encode {path}')
    encoded.tofile(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def resize_gray(image, max_side):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    size = (max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return gray, np.array([w / size[0], h / size[1]], dtype=np.float32)


class LoftrMatcher:
    def __init__(self, checkpoint):
        import torch
        from kornia.feature import LoFTR

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu':
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = LoFTR(pretrained=None)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state['state_dict'])
        self.model = self.model.to(self.device).eval()

    def __call__(self, first, second):
        torch = self.torch
        tensors = [torch.from_numpy(image).to(self.device).float()[None, None] / 255
                   for image in (first, second)]
        with torch.inference_mode():
            result = self.model({'image0': tensors[0], 'image1': tensors[1]})
        keep = result['confidence'] >= 0.3
        return tuple(result[key][keep].cpu().numpy() for key in ('keypoints0', 'keypoints1'))


def in_mask(points, mask):
    rounded = np.rint(points).astype(int)
    height, width = mask.shape
    x = rounded[:, 0].clip(0, width - 1)
    y = rounded[:, 1].clip(0, height - 1)
    return (rounded[:, 0] == x) & (rounded[:, 1] == y) & (mask[y, x] != 0)


def fit_matches(matcher, first, second, max_side, road_masks):
    start = perf_counter()
    a, scale_a = resize_gray(first, max_side)
    b, scale_b = resize_gray(second, max_side)
    pts_a, pts_b = matcher(a, b)
    pts_a, pts_b = pts_a * scale_a, pts_b * scale_b
    proposed = len(pts_a)
    keep = in_mask(pts_a, road_masks[0]) & in_mask(pts_b, road_masks[1])
    # A rough ground-plane alignment already exists. Reject matches to other parking rows.
    keep &= np.linalg.norm(pts_b - pts_a, axis=1) <= 30
    pts_a, pts_b = pts_a[keep], pts_b[keep]

    matrix, inliers = None, 0
    if len(pts_a) >= 4:
        affine, mask = cv2.estimateAffinePartial2D(pts_a, pts_b, ransacReprojThreshold=3)
        if affine is not None:
            matrix = np.vstack([affine, [0, 0, 1]])
            height, width = first.shape[:2]
            corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            if np.linalg.norm(project(corners, matrix) - corners, axis=1).max() > 30:
                matrix = None
        if mask is not None:
            inliers = int(mask.sum())
        if inliers < 8 or matrix is None or not np.isfinite(matrix).all():
            matrix = None
    stats = {'proposed': proposed, 'eligible': len(pts_a), 'inliers': inliers,
             'seconds': round(perf_counter() - start, 3)}
    return matrix, stats


def polygon_mask(size, polygons):
    mask = np.zeros(size[::-1], dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    return mask


def camera_prior_corners(prior, camera):
    position = np.asarray(camera['position'], dtype=float)
    forward = np.asarray(camera['target']) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    xmin, xmax, ymin, ymax, height = prior['ground']
    corners = np.array([[xmin, ymax, height], [xmax, ymax, height],
                        [xmax, ymin, height], [xmin, ymin, height]]) - position
    width, image_height = prior['resolution']
    focal_px = width * prior['lens_mm'] / prior['sensor_width_mm']
    principal = (np.array([width, image_height]) - 1) / 2
    offsets = np.column_stack([corners @ right, -corners @ up])
    return np.float32(principal + focal_px * offsets / (corners @ forward)[:, None])


def calibrated_views(config, images, corrections=None):
    size = tuple(config['canvas'])
    transforms, rectified, coverage = {}, {}, {}
    target = np.float32(config['map_corners'])
    for name, image in images.items():
        camera = config['cameras'][name]
        if 'camera_prior' in config:
            prior = config['camera_prior']
            if tuple(prior['resolution']) != image.shape[1::-1]:
                raise ValueError(f'{name} image size differs from its camera calibration')
            corners = camera_prior_corners(prior, camera)
        else:
            corners = np.float32(camera['image_corners'])
        matrix = cv2.getPerspectiveTransform(corners, target)
        if corrections and name in corrections:
            matrix = corrections[name] @ matrix
        transforms[name] = matrix
        rectified[name] = cv2.warpPerspective(image, matrix, size)
        image_mask = polygon_mask(image.shape[1::-1], [camera.get('image_footprint', corners)])
        coverage[name] = cv2.warpPerspective(image_mask, matrix, size,
                                             flags=cv2.INTER_NEAREST)
    return transforms, rectified, coverage


def landmark_points(config, first, second):
    sources = config['cameras'][first]['check_points']
    targets = config['cameras'][second]['check_points']
    ids = sorted(sources.keys() & targets.keys())
    a = [sources[key] for key in ids]
    b = [targets[key] for key in ids]
    return a, b


def landmark_metrics(first_map, second_map, first_points, second_points):
    if first_map is None or not len(first_points):
        return {'check_points': len(first_points), 'median_map_px': None, 'max_map_px': None}
    distances = np.linalg.norm(project(first_points, first_map)
                               - project(second_points, second_map), axis=1)
    return {'check_points': len(distances), 'median_map_px': round(float(np.median(distances)), 2),
            'max_map_px': round(float(distances.max()), 2)}


def road_masks(config, coverage):
    road = polygon_mask(tuple(config['canvas']), config['alignment_road_polygons'])
    return {name: cv2.bitwise_and(road, mask) for name, mask in coverage.items()}


def refine_cameras(config, views, matcher):
    transforms, rectified, coverage = views
    masks = road_masks(config, coverage)
    reference = next(iter(transforms))
    pairs = config.get('refinement_pairs', [(name, reference) for name in list(transforms)[1:]])
    corrections, report = {}, {}
    for name, reference in pairs:
        correction, stats = fit_matches(matcher, rectified[name], rectified[reference], 640,
                                        (masks[name], masks[reference]))
        points = landmark_points(config, name, reference)
        before = landmark_metrics(transforms[name], transforms[reference], *points)
        candidate = correction @ transforms[name] if correction is not None else None
        after = landmark_metrics(candidate, transforms[reference], *points)
        accepted = (after['max_map_px'] is not None and before['max_map_px'] is not None
                    and after['max_map_px'] < before['max_map_px'])
        if accepted:
            corrections[name] = correction
        report[name] = {'reference': reference, 'accepted': accepted,
                        'before': before, 'after': after, **stats}
    return corrections, report


def track_overlap(matcher, reduced, gray, masks, first, second):
    image_a, scale_a = reduced[first]
    image_b, scale_b = reduced[second]
    points_a, points_b = matcher(image_a, image_b)
    points_a = (points_a + 0.5) * scale_a - 0.5
    points_b = (points_b + 0.5) * scale_b - 0.5
    nearby = np.linalg.norm(points_b - points_a, axis=1) <= 25
    nearby &= in_mask(points_a, masks[first]) & in_mask(points_b, masks[second])
    a, b = points_a[nearby], points_b[nearby]
    if not len(a):
        return a, b

    tracking = {'winSize': (15, 15), 'maxLevel': 1, 'flags': cv2.OPTFLOW_USE_INITIAL_FLOW}
    tracked, forward, patch_error = cv2.calcOpticalFlowPyrLK(
        gray[first], gray[second], a.reshape(-1, 1, 2), b.copy().reshape(-1, 1, 2), **tracking)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
        gray[second], gray[first], tracked, a.copy().reshape(-1, 1, 2), **tracking)
    b = tracked.reshape(-1, 2)
    good = forward.ravel().astype(bool) & reverse.ravel().astype(bool)
    good &= np.linalg.norm(back.reshape(-1, 2) - a, axis=1) <= 0.8
    good &= np.linalg.norm(b - a, axis=1) <= 25
    good &= (patch_error.ravel() < 12) & in_mask(b, masks[second])
    return a[good], b[good]


def cell_displacements(first, second):
    # Give each image region one vote. Reserve entire cells for validation.
    cells = np.floor((first + second) / 96).astype(int)
    displacements = second - first
    fit, validation = [], []
    for x, y in np.unique(cells, axis=0):
        values = displacements[(cells[:, 0] == x) & (cells[:, 1] == y)]
        target = validation if (x + 2 * y) % 4 == 0 else fit
        target.append(np.median(values, axis=0))
    return np.asarray(fit).reshape(-1, 2), np.asarray(validation).reshape(-1, 2)


def error_summary(values):
    return {'count': len(values), 'median_map_px': round(float(np.median(values)), 3),
            'p90_map_px': round(float(np.percentile(values, 90)), 3)} if len(values) else {'count': 0}


def register_from_images(views, matcher, preview=None):
    _, rectified, coverage = views
    names = list(rectified)
    gray = {name: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for name, image in rectified.items()}
    reduced = {name: resize_gray(image, 640) for name, image in rectified.items()}
    masks = {name: cv2.erode(mask, np.ones((17, 17), dtype=np.uint8))
             for name, mask in coverage.items()}
    rows, deltas, evaluation, pairs = [], [], [], []
    pair_count = len(names) * (len(names) - 1) // 2
    for number, (i, j) in enumerate(combinations(range(len(names)), 2), start=1):
        first, second = names[i], names[j]
        if preview is not None:
            print(f'Pair {number}/{pair_count}: {first} + {second}', flush=True)
        a, b = track_overlap(matcher, reduced, gray, masks, first, second)
        if preview is not None:
            preview.show_pair(number, pair_count, first, second, rectified, a, b)
        fit, held_out = cell_displacements(a, b)
        if len(fit) < 6:
            continue
        center = np.median(fit, axis=0)
        consistent = fit[np.linalg.norm(fit - center, axis=1) <= 3]
        if len(consistent) < max(6, len(fit) * 0.5):
            continue
        row = np.zeros(len(names))
        row[i], row[j] = 1, -1
        rows.append(row * np.sqrt(len(consistent)))
        deltas.append(np.median(consistent, axis=0) * np.sqrt(len(consistent)))
        evaluation.append((i, j, held_out))
        pairs.append({'cameras': [first, second], 'tracked_matches': len(a),
                      'fit_cells': len(consistent), 'held_out_cells': len(held_out)})

    # Weak priors keep the solution in the existing map coordinate system.
    count = len(names)
    system = np.vstack([np.eye(count), *rows])
    targets = np.vstack([np.zeros((count, 2)), *deltas])
    shifts = np.linalg.lstsq(system, targets, rcond=None)[0]
    before = np.concatenate([np.linalg.norm(points, axis=1) for _, _, points in evaluation]) if evaluation else []
    after = np.concatenate([np.linalg.norm(points - shifts[i] + shifts[j], axis=1)
                            for i, j, points in evaluation]) if evaluation else []
    connected = bool(rows) and bool(np.linalg.matrix_rank(rows) == count - 1)
    accepted = (connected and len(before) >= 12 and np.median(after) < np.median(before)
                and np.percentile(after, 90) <= np.percentile(before, 90) + 0.1
                and np.linalg.norm(shifts, axis=1).max() <= 25)
    corrections = {}
    if accepted:
        for name, (dx, dy) in zip(names, shifts):
            corrections[name] = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])
    return corrections, {'accepted': bool(accepted), 'connected': connected, 'pairs': pairs,
                         'before': error_summary(before), 'candidate': error_summary(after),
                         'candidate_shifts_map_px': dict(zip(names, shifts.round(3).tolist()))}


def manual_landmark_alignment(config, before, after):
    errors = [[], []]
    for first, second in combinations(before, 2):
        a, b = landmark_points(config, first, second)
        if a:
            for transforms, measurements in zip((before, after), errors):
                measurements.extend(np.linalg.norm(project(a, transforms[first])
                                                   - project(b, transforms[second]), axis=1))
    return {'before': error_summary(errors[0]), 'after': error_summary(errors[1])}


def make_mosaic(config, images, transforms, rectified, coverage):
    width, height = config['canvas']
    ys, xs = np.indices((height, width), dtype=np.float32)
    grid = np.stack([xs, ys], axis=-1).reshape(-1, 2)
    mosaic = np.full((height, width, 3), 35, dtype=np.uint8)
    best_quality = np.zeros((height, width), dtype=np.float32)
    footprint = config.get('map_footprint', config['map_corners'])
    lot_mask = polygon_mask((width, height), [footprint]) != 0
    view_count = np.zeros_like(best_quality, dtype=np.uint8)
    labels = np.full(best_quality.shape, -1, dtype=np.int16)
    for index, (camera, transform) in enumerate(transforms.items()):
        image_coords = project(grid, np.linalg.inv(transform)).reshape(height, width, 2)
        dx = np.gradient(image_coords, axis=1)
        dy = np.gradient(image_coords, axis=0)
        area = np.abs(dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0])
        ix, iy = image_coords[:, :, 0], image_coords[:, :, 1]
        im_height, im_width = images[camera].shape[:2]
        border = np.minimum.reduce([ix, iy, im_width - 1 - ix, im_height - 1 - iy])
        quality = area * np.clip(border / 20, 0.05, 1)
        visible = (coverage[camera] != 0) & lot_mask
        view_count += visible
        better = visible & (quality > best_quality)
        best_quality[better] = quality[better]
        mosaic[better] = rectified[camera][better]
        labels[better] = index
    mosaic[lot_mask & (view_count == 0)] = (70, 70, 70)
    return mosaic, lot_mask, view_count, labels


def build_lot(dataset, lot, output, matcher, optimize_seams=False, preview=None):
    config = json.loads((HERE / f'lot-{lot}.json').read_text(encoding='utf-8'))
    images = read_views(dataset / lot, config['cameras'])
    return stitch_lot(lot, config, images, output, matcher, optimize_seams, preview)


def stitch_lot(lot, config, images, output, matcher=None, optimize_seams=False, preview=None):
    views = calibrated_views(config, images)
    if preview is not None:
        first = next(iter(images))
        preview.show('1 / 4  Ground projection', f'Lot {lot}  •  {len(images)} camera images loaded',
                     [(f'{first} camera', images[first]), ('Initial ground projection', views[1][first])])
        print(f'Lot {lot}: loaded {len(images)} cameras and projected them onto the ground', flush=True)
    refinement = {}
    registration = {}
    if 'camera_prior' in config:
        if matcher is None:
            raise ValueError('Lot 1 requires LoFTR weights for image-based registration')
        initial_transforms = views[0]
        corrections, report = register_from_images(views, matcher, preview)
        if not report['accepted']:
            raise RuntimeError(f'Lot {lot}: RGB registration failed overlap validation: '
                               f'{report["before"]} -> {report["candidate"]}')
        views = calibrated_views(config, images, corrections)
        registration = {'image_registration': report,
                        'manual_landmark_alignment': manual_landmark_alignment(config, initial_transforms, views[0]),
                        'prior_camera_to_map': {k: v.tolist() for k, v in initial_transforms.items()}}
        print(f'Lot {lot}: RGB registration used {len(report["pairs"])} overlaps; '
              f'correction accepted: {report["accepted"]}', flush=True)
    elif matcher is not None:
        corrections, refinement = refine_cameras(config, views, matcher)
        if corrections:
            views = calibrated_views(config, images, corrections)

    transforms, rectified, coverage = views
    mosaic, lot_mask, view_count, labels = make_mosaic(config, images, transforms, rectified, coverage)
    prefix = f'lot-{lot}'
    seam_report = {}
    if optimize_seams:
        from seams import choose_seams, measure_seams, overlay_seams

        baseline = mosaic.copy()
        if preview is not None:
            preview.show('3 / 4  Finding new seams', 'Graph Cut searches the RGB overlap around the old seams.',
                         [('Original mosaic', baseline), ('Original camera boundaries', overlay_seams(baseline, labels))])
        print(f'Lot {lot}: searching for seams in the RGB overlap', flush=True)
        selected = choose_seams(rectified, coverage, labels)
        for index, image in enumerate(rectified.values()):
            changed = (selected == index) & (labels != index)
            mosaic[changed] = image[changed]
        seam_report = {'algorithm': 'graph_cut_rgb',
                       'before': measure_seams(labels, rectified, coverage),
                       'after': measure_seams(selected, rectified, coverage)}
        seam_overlay = overlay_seams(mosaic, selected)
        save_image(output / f'{prefix}-original-mosaic.png', baseline)
        save_image(output / f'{prefix}-seam-overlay.png', seam_overlay)
    histogram = {str(n): int(np.count_nonzero(view_count[lot_mask] == n))
                 for n in range(len(images) + 1)}
    # Use 255 to distinguish pixels outside the annotated lot from zero-coverage pixels inside it.
    view_count[~lot_mask] = 255
    save_image(output / f'{prefix}-mosaic.png', mosaic)
    save_image(output / f'{prefix}-coverage.png', view_count)
    map_data = {
        'canvas': config['canvas'],
        'ground_footprint': config.get('map_footprint', config['map_corners']),
        'camera_to_map': {k: v.tolist() for k, v in transforms.items()},
        'map_to_camera': {k: np.linalg.inv(v).tolist() for k, v in transforms.items()},
        'ground_pixels_by_camera_count': histogram,
        'refinement': refinement,
        **registration,
        **({'seam_optimization': seam_report} if seam_report else {}),
    }
    write_json(output / f'{prefix}-map.json', map_data)
    print(f'Lot {lot}: coverage {1 - histogram["0"] / sum(histogram.values()):.2%}', flush=True)
    if preview is not None:
        before = seam_report['before']['edges_over_25_rgb']
        after = seam_report['after']['edges_over_25_rgb']
        preview.show('4 / 4  Fusion complete', f'High-disagreement seam edges: {before:,} → {after:,}  •  Images saved',
                     [('Original', baseline), ('Optimized seam overlay', seam_overlay), ('Optimized mosaic', mosaic)])
        print(f'Lot {lot}: high-disagreement seam edges {before} -> {after}', flush=True)
        print(f'Outputs saved to {output}', flush=True)
    return mosaic, view_count, map_data


def main():
    parser = argparse.ArgumentParser(description='Fuse fixed-camera images into one top-down ground map per lot.')
    parser.add_argument('dataset', type=Path, help='Directory containing the parking lot folders')
    parser.add_argument('--lots', nargs='+', choices=('1', '2', '3', '4'), default=['1', '2', '3', '4'])
    parser.add_argument('--checkpoint', type=Path, help='Optional LoFTR weights for alignment refinement')
    parser.add_argument('--output', type=Path, default=HERE / 'outputs')
    parser.add_argument('--seams', action='store_true', help='Optimize the RGB seams and save the baseline and overlay')
    parser.add_argument('--visualize', action='store_true', help='Show the progress and comparison for the lot 1 seam test')
    args = parser.parse_args()
    if '1' in args.lots and args.checkpoint is None:
        bundled = HERE / 'weights' / 'loftr_outdoor.ckpt'
        if not bundled.is_file():
            parser.error('Lot 1 needs --checkpoint with LoFTR outdoor weights')
        args.checkpoint = bundled
    if args.visualize and (args.lots != ['1'] or not args.seams):
        parser.error('--visualize requires --lots 1 --seams')
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    preview = None
    if args.visualize:
        from run_preview import RunPreview

        preview = RunPreview()
        preview.show('Opening the fusion pipeline', 'Loading the LoFTR model…')
    matcher = LoftrMatcher(args.checkpoint) if args.checkpoint else None
    for lot in args.lots:
        build_lot(args.dataset, lot, args.output, matcher, args.seams, preview)
    if preview is not None:
        preview.wait()


if __name__ == '__main__':
    main()
