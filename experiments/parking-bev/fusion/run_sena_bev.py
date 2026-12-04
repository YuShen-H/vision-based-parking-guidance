"""Eight-camera BEV experiment using homographies and SENA-inspired local warps."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch


@dataclass(frozen=True)
class View:
    image: np.ndarray
    canvas_to_image: np.ndarray
    center: np.ndarray
    warped: np.ndarray
    quality: np.ndarray
    points: np.ndarray
    descriptors: torch.Tensor


@dataclass(frozen=True)
class Match:
    names: tuple
    points: np.ndarray
    anchors: np.ndarray
    elevated: np.ndarray
    similarity: np.ndarray


def project(points, matrix):
    homog = np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]
    return homog[..., :2] / homog[..., 2:3]


def make_view(image, camera, model, shape):
    h, w = shape
    grid_y, grid_x = np.indices(shape, dtype=np.float32)
    pixels = np.stack((grid_x, grid_y), axis=-1)
    center = (np.array([w, h])-1)/2
    scale = 100.
    ground = np.array([[1/scale, 0., -center[0]/scale],
                       [0., -1/scale, center[1]/scale], [0., 0., 1.]])
    canvas_to_image = camera.matrix @ np.column_stack((camera.rotation[:, :2], camera.offset)) @ ground
    source = project(pixels, canvas_to_image)
    warped = cv2.remap(image, source.astype(np.float32), None, cv2.INTER_LINEAR)
    ih, iw = image.shape[:2]
    x, y = np.moveaxis(source, -1, 0)
    inset = np.minimum.reduce((x, y, iw-1-x, ih-1-y))
    denominator = pixels @ canvas_to_image[2, :2] + canvas_to_image[2, 2]
    area = abs(np.linalg.det(canvas_to_image))/np.maximum(denominator, .01)**3
    quality = (area * np.clip(inset/22, 0, 1) * (denominator > 0)).astype(np.float32)
    coverage = (quality > 0).astype(np.uint8)
    coverage = cv2.erode(coverage, np.ones((21, 21), np.uint8))
    rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    tensor = torch.as_tensor(rgb, device=model.dev).permute(2, 0, 1)[None].float()/255
    result = model.detectAndCompute(tensor, top_k=3500)[0]
    xy = result["keypoints"].cpu().numpy()
    ij = np.rint(xy).astype(int).clip([0, 0], [w-1, h-1])
    keep = coverage[ij[:, 1], ij[:, 0]] > 0
    camera_center = camera.center[:2]*[scale, -scale]+center
    return View(image, canvas_to_image, camera_center,
                warped, quality, xy[keep], result["descriptors"][keep])


def bilinear(image, xy):
    xy = np.asarray(xy, dtype=np.float32)
    return cv2.remap(image, xy.reshape(1, -1, 2), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[0]


def pair_matches(names, views):
    first, second = (views[n] for n in names)
    device = first.descriptors.device
    if min(len(first.points), len(second.points)) < 12:
        return None
    direction = first.center-second.center
    length = np.linalg.norm(direction)
    along = torch.tensor(direction/length, device=device, dtype=torch.float32)
    across = torch.stack((-along[1], along[0]))
    a, b = (torch.as_tensor(v.points, dtype=torch.float32, device=device) for v in (first, second))
    parallel = (b@along)[None] - (a@along)[:, None]
    perpendicular = (b@across)[None] - (a@across)[:, None]
    plausible = ((parallel >= -6) & (parallel <= min(120., length*.12)) &
                 (perpendicular.abs() < 4.5 + parallel.clamp(min=0)*.085))
    similarity = first.descriptors @ second.descriptors.T
    ranking = (similarity-parallel.abs()*.00075).masked_fill(~plausible, -2.)
    nearest, cols = ranking.topk(2, dim=1)
    rows = torch.arange(len(a), device=device)
    good = ((ranking.argmax(dim=0)[cols[:, 0]] == rows) &
            (similarity[rows, cols[:, 0]] > .78) &
            ((nearest[:, 0]-nearest[:, 1] > .018) | (parallel[rows, cols[:, 0]].abs() < 6)))
    sel_a, sel_b = rows[good], cols[good, 0]
    confidence = similarity[sel_a, sel_b].cpu().numpy()
    left, right = first.points[sel_a.cpu().numpy()], second.points[sel_b.cpu().numpy()]
    if len(left) < 12:
        return None
    delta = right-left
    lengths = np.linalg.norm(delta, axis=1)
    near = lengths < 10
    if near.sum() < 8:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(left[near], right[near],
        method=cv2.RANSAC, ransacReprojThreshold=3.4, maxIters=2000, confidence=.995)
    if affine is None or inliers.sum() < 8:
        return None
    predicted = left @ affine[:, :2].T + affine[:, 2]
    offset = predicted-left
    # Small RANSAC ground corrections absorb camera calibration and feature noise.
    residual = right-predicted
    along_residual = residual @ (direction/length)
    perpendicular_residual = abs(residual @ np.array([-direction[1], direction[0]])/length)
    rgb_a = bilinear(cv2.blur(first.warped, (5, 5)), left).astype(np.float32)
    rgb_b = bilinear(cv2.blur(second.warped, (5, 5)), right).astype(np.float32)
    photometric = np.mean(np.abs(rgb_a-rgb_b), axis=1)
    stable = (np.linalg.norm(residual, axis=1) < 3.5) & (lengths < 10) & (photometric < 27)
    lifted = ((along_residual > max(9., length*.020)) & (along_residual < length*.12) &
              (perpendicular_residual < 4.5 + along_residual*.065) &
              (np.linalg.norm(offset, axis=1) < 6) & (photometric < 29))
    take = stable | lifted
    if take.sum() < 8:
        return None
    fraction = np.where(lifted, along_residual/length, 0)
    middle = (left+right)/2
    camera_middle = (first.center+second.center)/2
    # Use the common BEV position implied by the 2D parallax and the two
    # calibrated camera centers. The fixed rig is approximately level.
    anchors = middle + (camera_middle-middle)*(fraction/(1+fraction))[:, None]
    return Match(names, np.stack((left[take], right[take]), axis=1),
                 anchors[take], lifted[take], confidence[take])


def bay_for_points(points, bays):
    indices = np.full(len(points), -1, dtype=int)
    for i, (left, top, right, bottom) in enumerate(bays):
        contains = ((points[:, 0] >= left+2) & (points[:, 0] <= right-2) &
                    (points[:, 1] >= top+2) & (points[:, 1] <= bottom-2))
        indices[contains] = i
    return indices


def holdout(points):
    bins = np.floor(points/19).astype(int)
    return (bins[:, 0]*17 + bins[:, 1]*13) % 5 == 0


def organize_matches(matches, bays):
    samples, withheld, road_points = defaultdict(list), defaultdict(list), defaultdict(list)
    for match in matches:
        bay = bay_for_points(match.anchors, bays)
        tested = holdout(match.anchors)
        for index, name in enumerate(match.names):
            ground = ~match.elevated & ~tested
            road_points[name].extend(match.anchors[ground])
            for i in np.flatnonzero(match.elevated & (bay >= 0)):
                entry = (match.anchors[i], match.points[i, index]-match.anchors[i], match.similarity[i],
                         match.names[1-index])
                destination = withheld if tested[i] else samples
                destination[name, bay[i]].append(entry)
    return samples, withheld, road_points


@dataclass(frozen=True)
class Deformation:
    grid: np.ndarray
    count: int
    pairs: int
    median_offset: float


def local_deformation(entries, bounds, *, minimum_offset=4.):
    if len(entries) < 3:
        return None
    anchor = np.asarray([e[0] for e in entries])
    offset = np.asarray([e[1] for e in entries])
    confidence = np.asarray([e[2] for e in entries])
    if len(set(e[3] for e in entries)) < 2 and len(entries) < 5:
        return None
    typical = np.median(offset, axis=0)
    residual = np.linalg.norm(offset-typical, axis=1)
    inliers = residual < max(7, min(24., np.median(residual)*2.5 + 3))
    if inliers.sum() < 3 or np.linalg.norm(typical) < minimum_offset:
        return None
    anchor, offset, confidence = anchor[inliers], offset[inliers], confidence[inliers]
    selected_pairs = len(set(e[3] for i, e in enumerate(entries) if inliers[i]))
    if selected_pairs < 2 and len(anchor) < 5:
        return None
    left, top, right, bottom = bounds
    width, height = right-left, bottom-top
    origin = np.array([left, top])
    size = np.array([width, height])
    grid_x, grid_y = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 22))
    lattice = np.stack((grid_x, grid_y), axis=-1)
    field = np.zeros(lattice.shape)
    total = np.zeros(lattice.shape[:2])
    anchor = (anchor-origin)/size
    for center in ((.25, .25), (.75, .25), (.25, .75), (.75, .75)):
        cell_features = np.column_stack((np.ones(len(anchor)), anchor-center))
        weights = np.exp(-np.sum((anchor-center)**2, axis=1)/.38)
        weights *= np.clip((confidence-.65)*3.2, .25, 1)
        ridge = np.diag([.10, 2.6, 2.6])
        rhs = cell_features.T @ (offset*weights[:, None]) + ridge @ np.vstack((typical, np.zeros((2, 2))))
        affine = np.linalg.solve(cell_features.T @ (cell_features*weights[:, None])+ridge, rhs)
        relative = lattice-center
        local = affine[0] + relative @ affine[1:]
        spatial_weight = np.exp(-np.sum(relative**2, axis=-1)/.20)*max(.20, weights.sum())
        field += local*spatial_weight[..., None]
        total += spatial_weight
    field /= total[..., None]
    # Bound derivative rather than shrinking a well-supported translation.
    if np.max(np.abs(field-typical)) > 7:
        field = typical+(field-typical)*7/np.max(np.abs(field-typical))
    displacement = cv2.resize(field.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    displacement = cv2.GaussianBlur(displacement, (0, 0), 2.0)
    return Deformation(displacement, len(anchor), selected_pairs, float(np.linalg.norm(typical)))


def stable_zone(points):
    if len(points) < 3:
        return None
    points = np.asarray(points)
    tree = cKDTree(points)
    support = tree.query_ball_point(points, 27, return_length=True)
    dense = points[support >= 4]
    return cKDTree(dense) if len(dense) else None


def assess(heldout, deformation, bounds, errors):
    if not heldout:
        return
    left, top, _, _ = bounds
    anchor = np.asarray([e[0] for e in heldout])
    offset = np.asarray([e[1] for e in heldout])
    predicted = bilinear(deformation.grid, anchor-[left, top])
    errors[0].extend(np.linalg.norm(offset, axis=1))
    errors[1].extend(np.linalg.norm(offset-predicted, axis=1))


def minimum_cost_rail(cost):
    """Choose one inset for each pixel along a bay edge."""
    length, choices = cost.shape
    slots = np.arange(choices)
    offsets = np.array([-1, 0, 1])
    candidates = (slots[:, None]+offsets).clip(0, choices-1)
    back = np.empty((length, choices), dtype=np.int32)
    energy = cost[0].copy()
    for row in range(1, length):
        penalties = energy[candidates]+3*np.abs(offsets)
        back[row] = candidates[slots, penalties.argmin(axis=1)]
        energy = cost[row]+penalties.min(axis=1)
    path = np.empty(length, dtype=np.int32)
    path[-1] = np.argmin(energy)
    for row in range(length-1, 0, -1):
        path[row-1] = back[row, path[row]]
    return path+3


def seam_opacity(mismatch, grid, distance, zone):
    h, w = mismatch.shape
    risk = cv2.GaussianBlur(mismatch, (0, 0), .9)
    gradient = cv2.magnitude(cv2.Sobel(risk, cv2.CV_32F, 1, 0),
                            cv2.Sobel(risk, cv2.CV_32F, 0, 1))
    strip = (distance >= 3) & (distance < 10)
    anchored = np.zeros((h, w), dtype=bool)
    if zone is not None:
        anchored[strip] = zone.query(grid[strip], workers=1)[0] < 27
    cost = risk+.12*gradient+1.6*np.maximum(0,distance-3)-3*anchored
    left = minimum_cost_rail(cost[:, 3:8])
    right = minimum_cost_rail(cost[:, ::-1][:, 3:8])
    top = minimum_cost_rail(cost.T[:, 3:8])
    bottom = minimum_cost_rail(cost.T[:, ::-1][:, 3:8])
    y, x = np.indices((h, w))
    from_seam = np.minimum.reduce((x-left[:, None], w-1-x-right[:, None],
                                   y-top[None, :], h-1-y-bottom[None, :]))
    opacity = (from_seam >= 0).astype(np.float32)
    feather = (from_seam >= 0) & (from_seam < 3) & anchored & (mismatch < 18)
    opacity[feather] = (from_seam[feather]+1)/3.
    return opacity, mismatch[distance == 3], mismatch[from_seam == 0]


def reconstruct(views, bays, matches):
    colors = np.stack([v.warped for v in views.values()])
    qualities = np.stack([v.quality for v in views.values()])
    owner = np.argmax(qualities, axis=0)
    yy, xx = np.indices(owner.shape)
    baseline = colors[owner, yy, xx].copy()
    baseline[np.max(qualities, axis=0) <= 0] = 0
    result = baseline.copy()
    samples, heldout, road = organize_matches(matches, bays)
    stable = {name: stable_zone(road[name]) for name in views}
    corrected_bays = 0
    errors = [[], []]
    max_gradient = 0.
    seam_colors = [[], []]
    for index, bounds in enumerate(bays):
        left, top, right, bottom = bounds
        cell = np.s_[top:bottom, left:right]
        grid = np.stack((xx[cell], yy[cell]), axis=-1).astype(np.float32)
        dx, dy = np.moveaxis(grid-[left, top], -1, 0)
        distance = np.minimum.reduce([dx, dy, right-left-1-dx, bottom-top-1-dy])
        protected = distance < 3
        rim = (distance >= 3) & (distance < 8)
        base = baseline[cell]
        proposals = []
        for name, view in views.items():
            deformation = local_deformation(samples[name, index], bounds)
            if deformation is None:
                continue
            yi, xi = np.gradient(deformation.grid, axis=(0, 1))
            determinant = (1+xi[..., 0])*(1+yi[..., 1])-xi[..., 1]*yi[..., 0]
            if float(determinant.min()) < .30:
                continue
            max_gradient = max(max_gradient, float(np.abs(determinant-1).max()))
            displaced = grid+deformation.grid
            source = project(displaced, view.canvas_to_image).astype(np.float32)
            color = cv2.remap(view.image, source, None, cv2.INTER_LINEAR)
            quality = cv2.remap(view.quality, displaced, None, cv2.INTER_LINEAR)
            if np.mean(quality[~protected] > 0) < .985:
                continue
            mismatch = np.mean(np.abs(color.astype(np.float32)-base), axis=2)
            zone = stable[name]
            if zone is not None:
                nearest = zone.query(grid[rim], workers=1)[0]
                anchored = float(np.mean(nearest < 28))
            else:
                anchored = 0.
            score = (np.log1p(deformation.count)*.55 + min(3, deformation.pairs)*.18
                     + np.log1p(np.median(quality[~protected]))*.39
                     + anchored*.25 - np.median(mismatch[rim])*.015)
            proposals.append((score, color, name, deformation, mismatch, zone))
            assess(heldout[name, index], deformation, bounds, errors)
        if not proposals:
            continue
        _, photo, _, _, mismatch, zone = max(proposals, key=lambda proposal: proposal[0])
        # Follow low-disagreement anchors inside the painted bay margins.
        # Whole bays retain a single corrected source view.
        opacity, straight_edge, chosen_edge = seam_opacity(mismatch, grid, distance, zone)
        seam_colors[0].extend(straight_edge)
        seam_colors[1].extend(chosen_edge)
        final = np.rint(photo*opacity[..., None]+base*(1-opacity[..., None])).astype(np.uint8)
        result[cell] = final
        corrected_bays += 1
    editable = np.zeros(owner.shape, bool)
    for left, top, right, bottom in bays:
        editable[top+3:bottom-3, left+3:right-3] = True
    changed = np.any(result != baseline, axis=-1)
    if np.count_nonzero(changed & ~editable):
        raise ValueError("Protected ground pixels changed")
    stats = {
        "corrected_bays": corrected_bays,
        "same_homography_baseline_changed_pixels": int(changed.sum()),
        "protected_road_changed_pixels": int(np.count_nonzero(changed & ~editable)),
        "maximum_abs_area_scaling_minus_one": max_gradient,
        "mean_rgb_difference_at_fixed_bay_inset": float(np.mean(seam_colors[0])) if seam_colors[0] else None,
        "mean_rgb_difference_at_selected_seams": float(np.mean(seam_colors[1])) if seam_colors[1] else None,
        "held_out_observations": len(errors[0]),
        "held_out_before_mean_px": float(np.mean(errors[0])) if errors[0] else None,
        "held_out_after_mean_px": float(np.mean(errors[1])) if errors[1] else None,
    }
    return baseline, result, stats


def quality_metrics(geometry, experiment, source, pairs):
    from evaluate import aligned_reference
    from segmentation import fixed_white_paint, segment

    metadata = json.loads((source/"results/geometry.json").read_text(encoding="utf-8"))
    ground = geometry.Ground(**metadata["ground"])
    size = tuple(metadata["canvas"])
    raw = [geometry.read_rgb(source/f"reference/scene{i}-top.png") for i in range(1, 6)]
    cameras = [json.loads((source/f"reference/scene{i}-top-camera.json").read_text(encoding="utf-8"))
               for i in range(1, 6)]
    reference = [aligned_reference(image, camera, ground, size) for image, camera in zip(raw, cameras)]
    paint = fixed_white_paint(reference)
    valid = np.zeros(size[::-1], dtype=bool)
    valid[5:-5, 5:-5] = True
    for i, ((control, adapted, stats), top) in enumerate(zip(pairs, reference), 1):
        cv2.setRNGSeed(30)
        truth = segment(top, paint)
        car = cv2.dilate(truth.vehicle, np.ones((9, 9), np.uint8)) > 0
        roof = truth.roof > 0
        previous = geometry.read_rgb(source/f"results/scene{i}/fused.png")
        prior_rgb = geometry.read_rgb(experiment.parent/"rgb-vehicle-fusion-work"/"results"/f"scene{i}.png")
        stats["overhead_rgb_metrics"] = {}
        for name, rgb in (("homography", control), ("homography_sena", adapted),
                          ("previous_synthetic_segmentation", previous), ("previous_rgb_3d_fit", prior_rgb)):
            error = np.mean(np.abs(rgb.astype(np.float32)-top), axis=2)
            predicted = segment(rgb, paint)
            predicted_roof = predicted.roof > 0
            union = np.count_nonzero((roof | predicted_roof) & valid)
            stats["overhead_rgb_metrics"][name] = {
                "whole_image_rgb_mae": float(error[valid].mean()),
                "vehicle_rgb_mae": float(error[valid & car].mean()),
                "nonvehicle_rgb_mae": float(error[valid & ~car].mean()),
                "roof_iou": float(np.count_nonzero(roof & predicted_roof & valid)/max(1, union)),
            }


def run(args):
    experiment = Path(__file__).resolve().parent
    sys.path[:0] = [str(args.source), str(experiment.parent/"rgb-vehicle-fusion-work"), str(args.xfeat)]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays

    torch.set_num_threads(3)
    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    model = XFeat(weights=str(args.xfeat/"weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    frames = [{name: geometry.read_rgb(args.source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    map_image = geometry.read_rgb(args.source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, map_image)
    bays = parking_bays()
    args.out.mkdir(parents=True, exist_ok=True)
    output = []
    for i, scene in enumerate(frames, 1):
        views = {name: make_view(image, cameras[name], model, map_image.shape[:2])
                 for name, image in scene.items()}
        matches = []
        for a, b in combinations(views, 2):
            if np.linalg.norm(views[a].center-views[b].center) > 1150:
                continue
            matched = pair_matches((a, b), views)
            if matched is not None:
                matches.append(matched)
        baseline, variant, stats = reconstruct(views, bays, matches)
        stats.update(scene=i, camera_pairs=len(matches),
                     xfeat_keypoints={name: len(view.points) for name, view in views.items()},
                     ransac_and_geometry_matches=sum(len(match.anchors) for match in matches),
                     elevated_matches=sum(int(match.elevated.sum()) for match in matches))
        geometry.write_png(args.out/f"scene{i}.png", variant)
        output.append((baseline, variant, stats))
        print(i, stats, flush=True)
    quality_metrics(geometry, experiment, args.source, output)
    rows = [row for _, _, row in output]
    methods = rows[0]["overhead_rgb_metrics"]
    aggregate = {
        method: {key: float(np.mean([r["overhead_rgb_metrics"][method][key] for r in rows]))
                 for key in methods[method]}
        for method in methods
    }
    report = {
        "method": "RGB fixed rig; same calibrated homographies for control and variant; XFeat, ground RANSAC, calibrated parallax direction, per-bay 2x2 local affine fields, feature-supported seams, protected paint",
        "paper": "https://doi.org/10.3390/technologies14030186",
        "xfeat_snapshot": "e92685f57f8318b18725c5c8c0bd28c7fe188d9a",
        "evaluation": "Overhead renders and their camera metadata are used only after the outputs have been built. Vehicle and roof masks come from color-based estimates. Held-out feature observations are selected by spatial buckets before FFD fitting; statistics only cover candidate warps with adequate training support.",
        "mean_overhead_rgb_metrics": aggregate,
        "scenes": rows,
    }
    (args.out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--xfeat", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.source = arguments.source.resolve()
    arguments.xfeat = arguments.xfeat.resolve()
    run(arguments)

