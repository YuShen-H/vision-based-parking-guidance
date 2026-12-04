"""Run globally placed BEV views with SENA-style local FFD over the full canvas."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch

from run_scene1_ghost_cleanup import white_pixels
from run_scene3_markings_roofs import marking_corridors
from run_sena_bev import bilinear, holdout, make_view, pair_matches, project


def observations(pairs, shape):
    training, testing = defaultdict(list), defaultdict(list)
    h, w = shape
    for pair in pairs:
        inside = ((pair.anchors >= 0) & (pair.anchors < [w, h])).all(axis=1)
        held = holdout(pair.anchors)
        for i, name in enumerate(pair.names):
            offset = pair.points[:, i]-pair.anchors
            sane = inside & (np.linalg.norm(offset, axis=1) < 118)
            data = np.column_stack((pair.anchors, offset, pair.elevated, pair.similarity))
            training[name].append(data[sane & ~held])
            testing[name].append(data[sane & held])
    return ({k: np.concatenate(v) for k, v in training.items()},
            {k: np.concatenate(v) for k, v in testing.items()})


def affine_lattice(points, canvas, density, spacing):
    h, w = canvas
    x = np.linspace(0, w-1, int(np.ceil((w-1)/spacing))+1)
    y = np.linspace(0, h-1, int(np.ceil((h-1)/spacing))+1)
    xx, yy = np.meshgrid(x, y)
    nodes = np.column_stack((xx.ravel(), yy.ravel()))
    if not len(points):
        return np.zeros((*xx.shape, 2), np.float32), np.zeros(xx.shape, np.float32)
    tree = cKDTree(points[:, :2])
    distance, index = tree.query(nodes, k=min(52, len(points)), distance_upper_bound=56)
    distance = distance.reshape(len(nodes), -1)
    index = index.reshape(len(nodes), -1)
    missing = ~np.isfinite(distance)
    index[missing] = 0
    samples = points[index]
    delta = (samples[..., :2]-nodes[:, None, :])/32
    dv = samples[..., 2:4].copy()
    lifted = samples[..., 4] > 0
    weights = np.exp(-(distance/21.)**2/2)*np.clip((samples[..., 5]-.65)*3.5, .2, 1.)
    weights *= np.where(lifted, 1.6, 1.)
    weights /= np.sqrt(np.maximum(density[index], 1))
    weights[missing] = 0
    delta[missing] = 0
    matrix = np.concatenate((np.ones((*delta.shape[:2], 1)), delta), axis=-1)
    ridge = np.diag([.48, 1.7, 1.7])
    equation = np.einsum("nki,nkj,nk->nij", matrix, matrix, weights)+ridge
    target = np.einsum("nki,nkj,nk->nij", matrix, dv, weights)
    estimate = np.linalg.solve(equation, target)
    prediction = matrix @ estimate
    residual = np.linalg.norm(dv-prediction, axis=-1)
    # Preserve a distinct depth cue when it has support, with a tighter
    # rejection threshold for noisy ground correspondences.
    weights *= np.minimum(1., np.where(lifted, 14., 6.)/np.maximum(residual, .001))
    equation = np.einsum("nki,nkj,nk->nij", matrix, matrix, weights)+ridge
    target = np.einsum("nki,nkj,nk->nij", matrix, dv, weights)
    estimate = np.linalg.solve(equation, target)[:, 0]
    confidence = np.clip(weights.sum(axis=1)/3., 0, 1)
    estimate *= np.minimum(1., confidence*1.3)[:, None]
    estimate *= np.minimum(1., 77/np.maximum(np.linalg.norm(estimate, axis=1), .01))[:, None]
    return estimate.reshape(*xx.shape, 2).astype(np.float32), confidence.reshape(xx.shape).astype(np.float32)


def bounded_field(lattice, shape):
    # Smooth the full canvas mesh and suppress local folds instead of
    # cutting the field at parking lines or object masks.
    step_y = (shape[0]-1)/(lattice.shape[0]-1)
    step_x = (shape[1]-1)/(lattice.shape[1]-1)
    grid = cv2.GaussianBlur(lattice, (0, 0), .48)
    for _ in range(6):
        dy, dx = np.gradient(grid, step_y, step_x, axis=(0, 1))
        derivative = np.sqrt(np.sum(dx*dx+dy*dy, axis=-1))
        bad = np.clip((derivative-.64)/.55, 0, .80)
        if not np.any(bad):
            break
        gate = cv2.dilate(bad, np.ones((3, 3), np.uint8))
        smooth = cv2.GaussianBlur(grid, (0, 0), 1.01)
        grid = grid*(1-gate[..., None])+smooth*gate[..., None]
    full = cv2.resize(grid, shape[::-1], interpolation=cv2.INTER_LINEAR)
    dy, dx = np.gradient(full, axis=(0, 1))
    derivative = float(np.sqrt(np.sum(dx*dx+dy*dy, axis=-1)).max())
    full *= max(.04, min(1., .88/max(derivative, .001)))
    dy, dx = np.gradient(full, axis=(0, 1))
    determinant = (1+dx[..., 0])*(1+dy[..., 1])-dx[..., 1]*dy[..., 0]
    minimum = float(determinant.min())
    if minimum <= 0:
        raise ValueError("The deformation mesh folded")
    return full.astype(np.float32), minimum


def warp_view(view, entries, shape, grid):
    if len(entries):
        density = cKDTree(entries[:, :2]).query_ball_point(entries[:, :2], 6, return_length=True)
    else:
        density = np.empty(0)
    nodes, confidence = affine_lattice(entries, shape, density, 23)
    field, determinant = bounded_field(nodes, shape)
    shifted = grid+field
    source = project(shifted, view.canvas_to_image).astype(np.float32)
    image = cv2.remap(view.image, source, None, cv2.INTER_LINEAR)
    q = cv2.remap(view.quality, shifted, None, cv2.INTER_LINEAR)
    # Keep original coverage at the outer edge where a shifted sample
    # would leave the input, including thin slivers at camera boundaries.
    outside = (q <= 0) & (view.quality > 0)
    image[outside] = view.warped[outside]
    q[outside] = view.quality[outside]
    field[outside] = 0
    support = cv2.resize(confidence, shape[::-1], interpolation=cv2.INTER_LINEAR)
    d = np.linalg.norm(field, axis=-1)
    merit = q*(.87+.13*support)
    return image, merit, field, d, determinant


def blend_selected(images, masks, labels):
    colors = np.asarray(list(images.values()))
    names = tuple(images)
    yy, xx = np.indices(labels.shape)
    primary = colors[labels.clip(0), yy, xx]
    result = primary.astype(np.float32)
    weights = np.ones(labels.shape, dtype=np.float32)
    for i, name in enumerate(names):
        seed = (labels == i).astype(np.float32)
        near = cv2.GaussianBlur(seed, (7, 7), 1.45)*.65
        difference = np.mean(np.abs(colors[i].astype(np.float32)-primary), axis=-1)
        near *= ((labels != i) & (labels >= 0) & (masks[name] > 0) & (difference < 13))
        result += colors[i]*near[..., None]
        weights += near
    result = np.rint(result/weights[..., None]).clip(0, 255).astype(np.uint8)
    result[labels < 0] = 0
    return result


def feature_errors(held, field, errors):
    if not len(held):
        return
    predicted = bilinear(field, held[:, :2])
    a = np.linalg.norm(held[:, 2:4], axis=1)
    b = np.linalg.norm(held[:, 2:4]-predicted, axis=1)
    for key, select in (("ground", held[:, 4] == 0), ("elevated", held[:, 4] > 0)):
        errors[key][0].extend(a[select])
        errors[key][1].extend(b[select])


def reconstruct(views, pairs, bays, choose_seams, measure_seams):
    shape = next(iter(views.values())).quality.shape
    yy, xx = np.indices(shape, dtype=np.int32)
    grid = np.stack((xx, yy), axis=-1).astype(np.float32)
    pristine = {name: view.warped for name, view in views.items()}
    original_quality = np.asarray([v.quality for v in views.values()])
    original_masks = {name: (view.quality > 0).astype(np.uint8)*255 for name, view in views.items()}
    original_owner = original_quality.argmax(axis=0).astype(np.int16)
    original_owner[original_quality.max(axis=0) <= 0] = -1
    baseline = np.asarray(list(pristine.values()))[original_owner.clip(0), yy, xx]
    baseline[original_owner < 0] = 0
    training, testing = observations(pairs, shape)
    new_images, coverage, merit, distances, determinants = {}, {}, [], [], []
    errors = {"ground": ([], []), "elevated": ([], [])}
    for name, view in views.items():
        image, quality, field, distance, determinant = warp_view(
            view, training.get(name, np.empty((0, 6))), shape, grid)
        new_images[name] = image
        coverage[name] = (quality > 0).astype(np.uint8)*255
        merit.append(quality)
        distances.append(distance)
        determinants.append(determinant)
        feature_errors(testing.get(name, np.empty((0, 6))), field, errors)
    merit = np.asarray(merit)
    first_owner = merit.argmax(axis=0).astype(np.int16)
    first_owner[merit.max(axis=0) <= 0] = -1
    chosen = choose_seams(new_images, coverage, first_owner, band=78, scale=.32)
    fused = blend_selected(new_images, coverage, chosen)
    d = np.asarray(distances)[chosen.clip(0), yy, xx]
    d[chosen < 0] = 0
    protected_previous = np.ones(shape, dtype=bool)
    for left, top, right, bottom in bays:
        protected_previous[top+3:bottom-3, left+3:right-3] = False
    changed_outside = np.any(fused != baseline, axis=2) & protected_previous
    summary = {
        "minimum_warp_jacobian": min(determinants),
        "output_pixels_moved_over_05px": int(np.count_nonzero(d > .5)),
        "outside_bay_output_pixels_moved_over_05px": int(np.count_nonzero((d > .5) & protected_previous)),
        "outside_bay_pixels_changed_vs_homography": int(changed_outside.sum()),
        "owned_pixels": int(np.count_nonzero(chosen >= 0)),
        "seam_rgb_homography": measure_seams(original_owner, pristine, original_masks),
        "seam_rgb_after_mesh_at_resolution_seams": measure_seams(first_owner, new_images, coverage),
        "seam_rgb_full_sena": measure_seams(chosen, new_images, coverage),
        "heldout_features": {key: {
            "count": len(a), "before_px": float(np.mean(a)) if len(a) else None,
            "after_px": float(np.mean(b)) if len(b) else None,
        } for key, (a,b) in errors.items()},
    }
    return baseline, fused, summary


def evaluate(source, geometry, rows, bays):
    from evaluate import aligned_reference
    from segmentation import appearance, fixed_white_paint, segment

    m = json.loads((source/"results/geometry.json").read_text("utf-8"))
    size = tuple(m["canvas"])
    ground = geometry.Ground(**m["ground"])
    refs = []
    for i in range(1, 6):
        metadata = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        refs.append(aligned_reference(geometry.read_rgb(source/f"reference/scene{i}-top.png"),
                                      metadata, ground, size))
    corridor = marking_corridors(size[::-1], bays)
    valid = np.zeros(size[::-1], bool)
    valid[5:-5, 5:-5] = True
    paint = fixed_white_paint(refs)
    kernel = np.ones((5, 5), dtype=np.uint8)
    for (scene, variants, row), top in zip(rows, refs):
        cv2.setRNGSeed(30)
        truth = segment(top, paint)
        car = (cv2.dilate(truth.vehicle, np.ones((9, 9), np.uint8)) > 0) & valid
        roof = (truth.roof > 0) & valid
        safe = valid & ~car
        ground_line = white_pixels(top) & safe & corridor
        line_near = cv2.dilate(ground_line.astype(np.uint8), kernel) > 0
        row["reference_metrics"] = {}
        for name, image in variants.items():
            error = np.mean(np.abs(image.astype(np.float32)-top), axis=2)
            predicted = appearance(image)[0] & valid
            white = white_pixels(image)
            near_white = cv2.dilate(white.astype(np.uint8), kernel) > 0
            claimed = white & safe & corridor
            row["reference_metrics"][name] = {
                "mean_vehicle_rgb_error": float(error[car].mean()),
                "mean_background_rgb_error": float(error[safe].mean()),
                "whole_image_rgb_error": float(error[valid].mean()),
                "estimated_roof_iou": float(np.count_nonzero(roof & predicted) /
                                            max(1, np.count_nonzero(roof | predicted))),
                "parking_marking_recall_2px": float(near_white[ground_line].mean()),
                "parking_marking_precision_2px": float(line_near[claimed].mean()),
            }


def comparison(path, rows):
    panel_w, panel_h = 285, 365
    canvas = Image.new("RGB", (1090, 1155), "#eef2f6")
    draw = ImageDraw.Draw(canvas)
    font_path = "C:/Windows/Fonts/msjhbd.ttc"
    title = ImageFont.truetype(font_path, 29)
    label = ImageFont.truetype(font_path, 21)
    draw.text((24, 19), "Scene 3　全圖 SENA 矯正對照", font=title, fill="#182c3e")
    _, variants, _ = rows[2]
    content = (("原 Homography", variants["homography"]),
               ("只做車格局部矯正", variants["sena_bays"]),
               ("全圖局部矯正＋接縫", variants["sena_full"]))
    for i, (name, rgb) in enumerate(content):
        x = 25+i*352
        draw.text((x, 67), name, font=label, fill="#182c3e")
        image = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        view = image.copy()
        view.thumbnail((340, 620), Image.Resampling.LANCZOS)
        canvas.paste(view, (x, 108))
        for y, bounds in ((602, (50, 0, 445, 194)), (803, (505, 1050, 900, 1186))):
            crop = image.crop(bounds)
            crop.thumbnail((330, 172), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x, y))
    canvas = canvas.crop((0, 0, 1090, 960))
    canvas.save(path)


def run(source, target):
    exp = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(exp.parent/"rgb-vehicle-fusion-work"), str(exp/"xfeat"),
                    str(source.parent/"parking-bev")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from seams import choose_seams, measure_seams

    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    cv2.setRNGSeed(26)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    canvas = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, canvas)
    bays = parking_bays()
    model = XFeat(weights=str(exp/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, frame in enumerate(frames, 1):
        views = {name: make_view(image, cameras[name], model, canvas.shape[:2]) for name, image in frame.items()}
        pairs = []
        for a, b in combinations(views, 2):
            if np.linalg.norm(views[a].center-views[b].center) <= 1150:
                result = pair_matches((a,b), views)
                if result is not None:
                    pairs.append(result)
        if not pairs:
            raise ValueError(f"Scene {scene} has no supported overlap pairs")
        baseline, fused, stats = reconstruct(views, pairs, bays, choose_seams, measure_seams)
        previous = geometry.read_rgb(exp/"results"/f"scene{scene}.png")
        if not np.any(fused != baseline):
            raise ValueError(f"Scene {scene} did not apply any scene-wide correction")
        geometry.write_png(target/f"scene{scene}.png", fused)
        stats["scene"] = scene
        stats["matched_pairs"] = len(pairs)
        rows.append((scene, {"homography": baseline, "sena_bays": previous, "sena_full": fused}, stats))
        print(f"Scene {scene} done", json.dumps(stats), flush=True)
    evaluate(source, geometry, rows, bays)
    comparison(target/"scene3-comparison.png", rows)
    metrics = rows[0][2]["reference_metrics"]
    aggregate = {variant: {key: float(np.mean([row["reference_metrics"][variant][key]
                                               for _, _, row in rows])) for key in values}
                 for variant, values in metrics.items()}
    report = {"experiment": "Homography plus full-canvas SENA-inspired FFD",
              "source": "https://doi.org/10.3390/technologies14030186",
              "implementation": "RGB only, XFeat + RANSAC, robust local affine fits on a continuous mesh, scene-wide low-disagreement Graph Cut seams. Feature-poor regions fall back toward the global warp. No parking-bay gates are applied during correction. This is an eight-camera adaptation of SENA.",
              "evaluation": "Held-out matched features use spatial buckets. Overhead RGB is used after generation to estimate vehicle and marking metrics. Detection was not run.",
              "mean": aggregate, "scenes": [row for _, _, row in rows]}
    (target/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

