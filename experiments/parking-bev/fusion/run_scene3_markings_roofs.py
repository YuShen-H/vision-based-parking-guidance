"""Create Scene 3 RGB inputs with recovered parking markings and observed roofs."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from run_scene1_ghost_cleanup import choose_donors, rectify_all, vehicle_masks, white_pixels
from run_sena_bev import local_deformation, make_view, organize_matches, pair_matches, project


def remap(image, coordinates, interpolation):
    return cv2.remap(image, np.asarray(coordinates, dtype=np.float32), None, interpolation)


def repair_ground(views, frames, masks, corridors):
    colors, occlusion = rectify_all(frames, masks, views)
    quality = np.stack([view.quality for view in views.values()])
    owners = quality.argmax(axis=0)
    yy, xx = np.indices(owners.shape)
    baseline = colors[owners, 0, yy, xx].copy()
    available = quality.max(axis=0) > 0
    baseline[~available] = 0

    margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    projected = np.stack([cv2.dilate(mask[0].astype(np.uint8), margin) > 0 for mask in occlusion])
    target = projected[owners, yy, xx] & available
    fringe = cv2.dilate(target.astype(np.uint8), np.ones((23, 23), np.uint8)) > 0
    outside_paint = fringe & ~corridors & available & ~white_pixels(baseline)
    y, x = np.where(outside_paint)
    observations = colors[:, :, y, x]
    clear = ~occlusion[:, :, y, x] & (quality[:, y, x][:, None] > .018)
    enough = clear.reshape(-1, len(x)).sum(axis=0) >= 4
    median = np.zeros((len(x), 3), dtype=np.float32)
    samples = observations[:, :, enough].reshape(-1, int(enough.sum()), 3).astype(np.float32)
    samples[~clear[:, :, enough].reshape(-1, int(enough.sum()))] = np.nan
    median[enough] = np.nanmedian(samples, axis=0)
    difference = np.mean(np.abs(observations-median), axis=-1)
    agrees = (difference <= 8.) & clear
    corroborations = agrees.any(axis=1).sum(axis=0)
    # Replace dark or colored fragments using an actual observed RGB from
    # an independently corroborated background cluster.
    rank = (np.log1p(quality[:, y, x][:, None])*.60-difference*.22
            +.18*(np.arange(colors.shape[1])[None, :, None] == 0))
    rank[~agrees] = -np.inf
    candidate_order = rank.reshape(-1, len(x)).argmax(axis=0)
    camera_id, frame_id = np.unravel_index(candidate_order, rank.shape[:2])
    old_difference = np.mean(np.abs(baseline[y, x]-median), axis=-1)
    repair = enough & (corroborations >= 2) & (old_difference >= 12.)
    ground = baseline.copy()
    ground[y[repair], x[repair]] = observations[camera_id[repair], frame_id[repair], np.flatnonzero(repair)]
    verified = np.zeros(target.shape, dtype=bool)
    verified[y[repair], x[repair]] = True

    # Use the original donor selector for line corridors, and for pixels
    # without robust temporal consensus.
    target &= ~verified
    y, x = np.where(target)
    smooth = np.asarray([[cv2.GaussianBlur(image, (0, 0), .75)[y, x] for image in camera]
                         for camera in colors])
    clear = ~occlusion[:, :, y, x] & (quality[:, y, x][:, None] > .018)
    chosen, current, history = choose_donors(colors[:, :, y, x], smooth, clear, quality[:, y, x], owners[y, x])
    supported = current | history
    ground[y[supported], x[supported]] = chosen[supported]
    verified[y[supported], x[supported]] = True
    same_scene_consensus = int(np.count_nonzero(repair & (frame_id == 0)))
    temporal_consensus = int(repair.sum())-same_scene_consensus
    donor_stats = {"same_scene": int(current.sum())+same_scene_consensus,
                   "same_rig_other_scenes": int(history.sum())+temporal_consensus,
                   "consensus_repairs_near_projected_foreground": int(repair.sum()),
                   "suspected_pixels_without_donor": int(np.count_nonzero(~supported))}
    return baseline, ground, verified, donor_stats


def marking_corridors(shape, bays):
    mask = np.zeros(shape, dtype=np.uint8)
    for left, top, right, bottom in bays:
        cv2.rectangle(mask, (left, top), (right, bottom), 1, thickness=7)
    return mask > 0


def at_pixels(mask, points):
    h, w = mask.shape
    xy = np.rint(points).astype(int)
    inside = ((xy >= 0) & (xy < (w, h))).all(axis=1)
    x, y = xy.clip(0, (w-1, h-1)).T
    return inside & (mask[y, x] > 0)


def estimate_roof_parallax(views, roof_masks, matches, *, fallback=None):
    fractions, screened = [], []
    for match in matches:
        a, b = match.names
        on_roofs = (match.elevated & at_pixels(roof_masks[a], match.points[:, 0])
                    & at_pixels(roof_masks[b], match.points[:, 1]))
        separation = views[a].center-views[b].center
        delta = match.points[:, 1]-match.points[:, 0]
        ratio = delta @ separation/(separation @ separation)
        good = on_roofs & (ratio >= .026) & (ratio <= .105)
        fractions.extend(ratio[good])
        screened.append(type(match)(match.names, match.points[good], match.anchors[good],
                                    match.elevated[good], match.similarity[good]))
    if len(fractions) < 15:
        if fallback is not None:
            return fallback, screened, len(fractions)
        raise ValueError("Insufficient roof feature matches to estimate alignment")
    histogram, edges = np.histogram(fractions, bins=np.linspace(.026, .105, 33))
    winner = int(np.argmax(np.convolve(histogram, [1, 2, 1], mode="same")))
    mode = (edges[winner]+edges[winner+1])/2
    stable = np.asarray(fractions)
    stable = stable[np.abs(stable-mode) < .010]
    return float(np.median(stable)), screened, len(fractions)


def roof_component(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    h, w = mask.shape
    middle = np.array([(w-1)/2, (h-1)/2])
    best_score, component = -np.inf, None
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if not (110 <= area <= 2500 and cw >= 9 and ch >= 15):
            continue
        relative = (centers[i]-middle)/[w, h]
        if np.max(np.abs(relative)) > .34:
            continue
        score = np.log(area)-3.5*np.linalg.norm(relative)
        if score > best_score:
            best_score, component = score, labels == i
    return component


def project_roofs(ground, views, source_roofs, matches, bays, markings, *, use_sena=True,
                  plane_refiner=None, roof_parallax_fallback=None):
    names = tuple(views)
    bevs = {name: cv2.warpPerspective(source_roofs[name], view.canvas_to_image,
                (ground.shape[1], ground.shape[0]), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
            for name, view in views.items()}
    fraction, roof_matches, match_count = estimate_roof_parallax(
        views, bevs, matches, fallback=roof_parallax_fallback)
    samples, _, _ = organize_matches(roof_matches, bays)
    roof_image = ground.copy()
    roof_coverage = np.zeros(ground.shape[:2], dtype=bool)
    layers, local_count, single_count = [], 0, 0
    for index, bounds in enumerate(bays):
        left, top, right, bottom = bounds
        yy, xx = np.mgrid[top:bottom, left:right]
        grid = np.stack((xx, yy), axis=-1).astype(np.float32)
        region = np.s_[top:bottom, left:right]
        clear = ~markings[region]
        proposals = {}
        coarse = []
        for name in names:
            view = views[name]
            nominal = grid+(grid-view.center)*fraction
            candidates = [(nominal, False)]
            if use_sena:
                if plane_refiner is None:
                    field = local_deformation(samples[name, index], bounds)
                    adjusted = None if field is None else grid+field.grid
                else:
                    field = plane_refiner(name, index, bounds, fraction, 0)
                    adjusted = None if field is None else nominal+field
                if adjusted is not None and np.median(np.linalg.norm(adjusted-nominal, axis=-1)) < 17:
                    candidates.append((adjusted, True))
            for observed, refined in candidates:
                source = project(observed, view.canvas_to_image)
                mask = remap(source_roofs[name], source, cv2.INTER_NEAREST)
                component = roof_component(mask)
                if component is None:
                    continue
                component &= clear
                if component.sum() < 100:
                    continue
                q = remap(view.quality, observed, cv2.INTER_LINEAR)
                proposals.setdefault(name, []).append((component, source, q, refined))
                if not refined:
                    coarse.append((name, component))
        best = None
        for name, variants in proposals.items():
            others = [mask for camera, mask in coarse if camera != name]
            for component, coordinates, quality, refined in variants:
                ious = sorted((np.count_nonzero(component & other)/np.count_nonzero(component | other)
                               for other in others), reverse=True)
                if not ious or ious[0] < .34:
                    continue
                agreement = np.mean(ious[:3])
                score = agreement+.055*np.log1p(np.median(quality[component]))-.015*refined
                if best is None or score > best[0]:
                    best = (score, name, component, coordinates, refined)
        single_view = False
        if best is None:
            for name, component in coarse:
                py, px = np.where(component)
                center = np.array([(left+right-1)/2, (top+bottom-1)/2])
                center_error = np.abs(np.array([left+px.mean(), top+py.mean()])-center)
                if not (220 <= len(px) <= 1600 and 15 <= np.ptp(px) <= 36
                        and 24 <= np.ptp(py) <= 66 and np.all(center_error < [8, 15])):
                    continue
                component, coordinates, quality, refined = proposals[name][0]
                q = float(np.median(quality[component]))
                if q >= .12 and (best is None or q > best[0]):
                    best = (q, name, component, coordinates, refined)
                    single_view = True
        if best is None:
            continue
        _, name, body, coordinates, refined = best
        # Keep the roof texture from one source and blend its one-pixel edge.
        # The footprint is the observed mask, with no synthetic rectangle.
        layer = remap(views[name].image, coordinates, cv2.INTER_LINEAR)
        edge = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
        alpha = np.clip(edge/1.25, 0, 1)[..., None]
        roof_image[region] = np.rint(layer*alpha+ground[region]*(1-alpha)).astype(np.uint8)
        roof_coverage[region] |= body
        layers.append({"bay_bounds_xyxy": bounds, "source_camera": name, "used_local_affine": refined,
                       "single_view_fallback": single_view,
                       "roof_texture_pixels": int(body.sum())})
        local_count += int(refined)
        single_count += int(single_view)
    return roof_image, roof_coverage, layers, {
        "roof_feature_matches": match_count, "estimated_parallax_fraction": fraction,
        "roof_patches": len(layers), "roof_patches_with_local_affine": local_count,
        "roof_patches_with_single_view_fallback": single_count,
    }


def score_outputs(geometry, source, outputs, corridor, bays, roof_coverage):
    from evaluate import aligned_reference
    from segmentation import appearance, fixed_white_paint, segment

    m = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**m["ground"])
    size = tuple(m["canvas"])
    refs = []
    for i in range(1, 6):
        metadata = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        refs.append(aligned_reference(geometry.read_rgb(source/f"reference/scene{i}-top.png"),
                                      metadata, ground, size))
    reference = refs[2]
    labels = segment(reference, fixed_white_paint(refs))
    true_roof = labels.roof > 0
    safe = cv2.dilate(labels.vehicle.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    ref_paint = white_pixels(reference) & safe & corridor
    near = np.ones((5, 5), dtype=np.uint8)
    results = {}
    for name, image in outputs.items():
        detected = white_pixels(image)
        true_positive = cv2.dilate(detected.astype(np.uint8), near) > 0
        score_zone = detected & safe & corridor
        near_truth = cv2.dilate(ref_paint.astype(np.uint8), near) > 0
        measured_roof = appearance(image)[0]
        results[name] = {
            "parking_line_recall_within_2px": float(true_positive[ref_paint].mean()),
            "parking_line_precision_within_2px": float(near_truth[score_zone].mean()),
            "estimated_roof_iou": float(np.count_nonzero(measured_roof & true_roof) /
                                        np.count_nonzero(measured_roof | true_roof))
        }
    by_bay = []
    for left, top, right, bottom in bays:
        cell = np.s_[top:bottom, left:right]
        by_bay.append((int(true_roof[cell].sum()) >= 100, int(roof_coverage[cell].sum()) >= 100))
    results["reference"] = {
        "parking_line_pixels": int(ref_paint.sum()),
        "bays_with_reference_roof": sum(a for a, b in by_bay),
        "bays_with_roof_patch": sum(b for a, b in by_bay),
        "matched_bays": sum(a and b for a, b in by_bay),
        "extra_roof_patch_bays": sum(b and not a for a, b in by_bay),
    }
    return results


def run(source, out):
    work = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(work.parent/"rgb-vehicle-fusion-work"), str(work/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays, segment_images
    from segmentation import appearance, fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    canvas = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, canvas)
    scene = frames[2]
    model = XFeat(weights=str(work/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    views = {name: make_view(image, cameras[name], model, canvas.shape[:2]) for name, image in scene.items()}
    del model
    matches = []
    for a, b in combinations(views, 2):
        if np.linalg.norm(views[a].center-views[b].center) <= 1150:
            pair = pair_matches((a, b), views)
            if pair is not None:
                matches.append(pair)
    ordered = [frames[i] for i in (2, 0, 1, 3, 4)]
    masks = vehicle_masks(ordered, segment_images, segment, fixed_white_paint)
    bays = parking_bays()
    corridors = marking_corridors(canvas.shape[:2], bays)
    baseline, ground, donor, donor_stats = repair_ground(views, ordered, masks, corridors)
    markings_only = baseline.copy()
    recovered = donor & corridors
    markings_only[recovered] = ground[recovered]
    source_roofs = {
        name: cv2.morphologyEx(appearance(image)[0].astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        for name, image in scene.items()
    }
    # Keep the painted line footprints clear of roof overlays.
    paint = white_pixels(ground) & corridors
    line_pixels = cv2.dilate(paint.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    final, roofs, layers, roof_stats = project_roofs(ground, views, source_roofs, matches, bays, line_pixels)
    assert not np.any(roofs & line_pixels)
    assert not np.any(np.any(markings_only != baseline, axis=2) & ~corridors)
    if not layers:
        raise ValueError("No roof patches passed multiview validation")
    outputs = {"01-homography": baseline, "02-markings": markings_only, "03-markings-and-roofs": final}
    results = score_outputs(geometry, source, outputs, corridors, bays, roofs)
    out.mkdir(parents=True, exist_ok=True)
    for name, image in outputs.items():
        geometry.write_png(out/f"{name}.png", image)
    report = {
        "scene": 3,
        "inputs": "Rebuilt from the existing eight RGB views of Scene 3; other fixed-camera scenes provide alternate clear ground. The supplied annotated image is visual context. Blender Top is evaluation only.",
        "limits": "Synthetic RGB roof color cues were used. Parking line and roof metrics are color-based estimates, not downstream detector scores. No lines, roof shapes, or detector annotations were drawn into the output.",
        "ground_donors": donor_stats,
        "roof_alignment": roof_stats,
        "metrics": results,
        "roof_layers": layers,
    }
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"ground_donors": donor_stats, "roof_alignment": roof_stats, "metrics": results}, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

