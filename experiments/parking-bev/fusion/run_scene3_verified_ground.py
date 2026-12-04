"""Test verified ground repair and per-car source selection on Scene 3."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch

from run_multiplane_sena import BODY_COLORS, asphalt_like, lot_interior
from run_scene1_ghost_cleanup import rectify_all, vehicle_masks, white_pixels
from run_scene3_cars_only import body_surface
from run_scene3_markings_roofs import at_pixels, marking_corridors, project_roofs, remap, score_outputs
from run_sena_bev import make_view, pair_matches, project


SCENE = 2


def visible_roofs_outside_bays(views, pairs, masks, allowed):
    h, w = allowed.shape
    rectified = {name: cv2.warpPerspective(masks[name], view.canvas_to_image, (w, h),
                 flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) for name, view in views.items()}
    points, pair_ids = [], []
    for i, match in enumerate(pairs):
        a, b = match.names
        good = (match.elevated & at_pixels(rectified[a], match.points[:, 0])
                & at_pixels(rectified[b], match.points[:, 1]))
        points.extend(match.anchors[good])
        pair_ids.extend([i]*int(good.sum()))
    protected = np.zeros(allowed.shape, dtype=np.uint8)
    if points:
        points = np.asarray(points)
        pairs_here = np.asarray(pair_ids)
        tree = cKDTree(points)
        for i, neighbors in enumerate(tree.query_ball_point(points, 13)):
            x, y = np.rint(points[i]).astype(int)
            if 0 <= x < w and 0 <= y < h and not allowed[y, x]:
                if len(np.unique(pairs_here[neighbors])) >= 2 and len(neighbors) >= 5:
                    cv2.circle(protected, (x, y), 12, 1, thickness=-1)
    return protected > 0


def majority_history(colors, clear, quality, allow_paint, scene_index=SCENE):
    """Use actual donor pixels verified against a static, leave-one-scene-out plate."""
    history_indices = tuple(index for index in range(colors.shape[1]) if index != scene_index)
    by_group = [asphalt_like(colors), (colors.min(axis=-1) >= 148) &
                (np.ptp(colors, axis=-1) <= 24) & allow_paint[None, None]]
    n = colors.shape[2]
    available = np.zeros((2, n), bool)
    candidates = np.zeros((2, n, 3), np.uint8)
    vehicles_now = np.zeros((2, n), bool)
    is_current = np.zeros((2, n), bool)
    for class_id, group in enumerate(by_group):
        usable = group & clear
        history = usable[:, history_indices]
        # Independent views and alternate snapshots must each see this surface.
        supported = ((history.any(axis=1).sum(axis=0) >= 2) &
                     (history.any(axis=0).sum(axis=0) >= 2) &
                     (history.sum(axis=(0, 1)) >= 3))
        if not np.any(supported):
            continue
        ids = np.flatnonzero(supported)
        visible = usable[:, :, ids]
        historic = visible[:, history_indices]
        direct = colors[:, :, ids]
        sample = direct[:, history_indices].astype(np.float32)
        sample[~historic] = np.nan
        median = np.nanmedian(sample.reshape(-1, len(ids), 3), axis=0)
        differences = np.mean(np.abs(direct-median), axis=-1)
        matches = visible & (differences <= (11 if class_id == 0 else 17))
        hist_votes = matches[:, history_indices].any(axis=1).sum(axis=0)
        accepted = hist_votes >= 2
        visible_now = matches[:, scene_index].sum(axis=0)
        allow_now = visible_now >= 2
        score = -differences*.29+np.log1p(quality[:, ids])[:, None]*.43
        score[~matches] = -np.inf
        score[:, scene_index] = np.where(allow_now, score[:, scene_index]+60, -np.inf)
        index = score.reshape(-1, len(ids)).argmax(axis=0)
        camera, frame = np.unravel_index(index, score.shape[:2])
        saved = ids[accepted]
        candidates[class_id, saved] = direct[camera[accepted], frame[accepted], np.flatnonzero(accepted)]
        available[class_id, saved] = True
        is_current[class_id, saved] = frame[accepted] == scene_index
        vehicles_now[class_id, saved] = visible_now[accepted] >= 1
    chosen = available[1].astype(int)
    order = np.arange(n)
    return (candidates[chosen, order], available[chosen, order], is_current[chosen, order],
            available[1], vehicles_now[1])


def clean_plate(baseline, archive, occlusion, quality, allowed, foreground, external_object, corridors, bays,
                *, scene_index=SCENE):
    owner = quality.argmax(axis=0)
    yy, xx = np.indices(owner.shape)
    original_mask = occlusion[owner, scene_index, yy, xx]
    candidate = original_mask & (quality.max(axis=0) > 0)
    candidate = cv2.dilate(candidate.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # A dilated foreground footprint protects the true vehicle layer, while
    # a fence around each row avoids modifying unrelated pavement farther away.
    near_foreground = cv2.dilate(foreground.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    row_region = np.zeros_like(allowed)
    height, width = baseline.shape[:2]
    for l, t, r, b in bays:
        row_region[max(1, t-43):min(height-1, b+46), max(1, l-72):min(width-1, r+72)] = True
    candidate &= row_region & ~near_foreground & ~external_object
    candidate[[0, -1]] = False
    candidate[:, [0, -1]] = False
    current_white = white_pixels(baseline)
    visible_lines = corridors & current_white & ~original_mask
    # Existing white/yellow lane markings can also be kept in observed travel aisles.
    lane_section = ((xx < 106) | ((xx > 422) & (xx < 499)) | (xx > 810) |
                    ((yy >= 112) & (yy <= 204)) |
                    ((yy >= 546) & (yy <= 640)) |
                    ((yy >= 984) & (yy <= 1077)))
    b, g, r = np.moveaxis(baseline.astype(np.int16), -1, 0)
    yellow = (r >= 145) & (g >= 119) & (r-b >= 24) & (g-b >= 11)
    visible_lines |= lane_section & ~original_mask & (current_white | yellow)
    candidate &= ~visible_lines
    obs_y, obs_x = np.where(candidate)
    result = baseline.copy()
    donor_support = np.zeros_like(candidate)
    replaced = np.zeros_like(candidate)
    stats = {"candidates": int(candidate.sum()), "same_scene_rgb": 0,
             "other_snapshot_rgb": 0, "recovered_paint_pixels": 0}
    for start in range(0, len(obs_y), 12000):
        y, x = obs_y[start:start+12000], obs_x[start:start+12000]
        q = quality[:, y, x]
        colors = archive[:, :, y, x]
        clear = ~occlusion[:, :, y, x] & (q[:, None] > .028)
        allow_paint = corridors[y, x] | lane_section[y, x]
        proposed, support, is_current, historical_paint, paint_now = majority_history(
            colors, clear, q, allow_paint, scene_index)
        # Confirmed original markings keep their exact pixels even when
        # part of a broad projected-foreground mask covers the footprint.
        old = baseline[y, x]
        keep_paint = historical_paint & current_white[y, x] & (
            paint_now | (np.mean(np.abs(old.astype(np.float32)-proposed), axis=-1) <= 16))
        visible_lines[y[keep_paint], x[keep_paint]] = True
        changed = (support & ~keep_paint &
                   (np.mean(np.abs(old.astype(np.float32)-proposed), axis=-1) >= 4))
        donor_support[y[support], x[support]] = True
        result[y[changed], x[changed]] = proposed[changed]
        replaced[y[changed], x[changed]] = True
        stats["same_scene_rgb"] += int(np.count_nonzero(changed & is_current))
        stats["other_snapshot_rgb"] += int(np.count_nonzero(changed & ~is_current))
        stats["recovered_paint_pixels"] += int(np.count_nonzero(changed & historical_paint))
    if np.any(replaced & (visible_lines | foreground | ~donor_support)):
        raise ValueError("A protected pixel changed or a donor was unverified")
    stats.update({"pixels_changed": int(replaced.sum()),
                  "pixels_changed_outside_bays": int(np.count_nonzero(replaced & ~allowed)),
                  "candidate_pixels_without_donor": int(np.count_nonzero(candidate & ~donor_support)),
                  "protected_paint_pixels": int(visible_lines.sum())})
    return result, candidate, replaced, visible_lines, stats


def projected_surfaces(views, tags, bounds, roof, body, roof_fraction, body_meta):
    left, top, right, bottom = bounds
    yy, xx = np.mgrid[top:bottom, left:right]
    grid = np.stack((xx, yy), axis=-1).astype(np.float32)
    options = []
    for name, view in views.items():
        elevated = grid+(grid-view.center)*roof_fraction
        roof_coords = project(elevated, view.canvas_to_image)
        visible_roof = roof & (remap(tags[name].roof, roof_coords, cv2.INTER_NEAREST) > 0)
        visible_body = np.zeros(roof.shape, bool)
        body_coords = None
        if body_meta is not None and body.any():
            body_color = BODY_COLORS.index(body_meta["body_color"])
            elevated_body = grid+(grid-view.center)*body_meta["body_parallax_fraction"]
            body_coords = project(elevated_body, view.canvas_to_image)
            parts = remap(tags[name].parts[..., body_color], body_coords, cv2.INTER_NEAREST)
            visible_body = body & (parts > 0)
        coverage_roof = np.count_nonzero(visible_roof)/max(1, np.count_nonzero(roof))
        coverage_body = np.count_nonzero(visible_body)/max(1, np.count_nonzero(body))
        if coverage_roof < .55:
            continue
        q = remap(view.quality, elevated, cv2.INTER_LINEAR)
        benefit = .61*coverage_roof+.39*coverage_body+.056*np.log1p(np.median(q[visible_roof]))
        options.append((benefit, name, visible_roof, visible_body, roof_coords, body_coords,
                        coverage_roof, coverage_body))
    return max(options, key=lambda e: e[0], default=None)


def texture_one_camera(base, models, views, semantic, fraction, protected_pixels):
    textured = base.copy()
    changed_allowed = np.zeros(base.shape[:2], bool)
    records = []
    for entry, roof, body, body_meta in models:
        left, top, right, bottom = bounds = tuple(entry["bay_bounds_xyxy"])
        region = np.s_[top:bottom, left:right]
        selected = projected_surfaces(views, semantic, bounds, roof, body, fraction, body_meta)
        if selected is None:
            continue
        _, name, rmask, bmask, rmap, bmap, roof_ratio, body_ratio = selected
        rmask &= ~protected_pixels[region]
        bmask &= ~protected_pixels[region] & ~rmask
        roof_img = remap(views[name].image, rmap, cv2.INTER_LINEAR)
        canvas = textured[region]
        alpha = np.clip(cv2.distanceTransform(roof.astype(np.uint8), cv2.DIST_L2, 5)/1.25, 0, 1)
        canvas[rmask] = np.rint(roof_img[rmask]*alpha[rmask, None] +
                              canvas[rmask]*(1-alpha[rmask, None])).astype(np.uint8)
        if bmap is not None and bmask.any():
            body_img = remap(views[name].image, bmap, cv2.INTER_LINEAR)
            canvas[bmask] = body_img[bmask]
        changed_allowed[region] |= rmask | bmask
        records.append({"bounds": list(bounds), "primary_camera": name,
                        "roof_pixels_visible_to_primary": roof_ratio,
                        "body_pixels_visible_to_primary": body_ratio})
    changed = np.any(textured != base, axis=2)
    if np.any(changed & (~changed_allowed | protected_pixels)):
        raise ValueError("Vehicle source selection changed ground or markings")
    return textured, records


def edge_evaluation(source, geometry, variants, candidate, occupied_inside, *, scene_index=SCENE):
    from evaluate import aligned_reference
    from segmentation import fixed_white_paint, segment

    m = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**m["ground"])
    tops = []
    for i in range(1, 6):
        metadata = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        rgb = geometry.read_rgb(source/f"reference/scene{i}-top.png")
        tops.append(aligned_reference(rgb, metadata, ground, tuple(m["canvas"])))
    top = tops[scene_index]
    labels = segment(top, fixed_white_paint(tops))
    exclude = cv2.dilate(labels.vehicle, np.ones((11, 11), np.uint8)) > 0
    area = candidate & ~exclude & ~occupied_inside
    area[:5] = area[-5:] = False
    area[:, :5] = area[:, -5:] = False
    metrics = {}
    for key, image in variants.items():
        error = np.mean(np.abs(image.astype(np.float32)-top), axis=2)
        metrics[key] = {"evaluation_ground_pixels": int(area.sum()),
                        "ground_rgb_mae": float(error[area].mean()),
                        "ground_pixels_with_rgb_mae_over_25": int(np.count_nonzero(area & (error > 25)))}
    return metrics


def comparison(path, variants):
    canvas = Image.new("RGB", (1098, 895), "#edf2f6")
    draw = ImageDraw.Draw(canvas)
    path_to_font = "C:/Windows/Fonts/msjhbd.ttc"
    title = ImageFont.truetype(path_to_font, 27)
    label = ImageFont.truetype(path_to_font, 20)
    draw.text((18, 18), "Scene 3　車格保留與車輛融合", font=title, fill="#263747")
    labels = ("原多平面＋SENA", "核對底圖後修補殘影", "再加上每車主視角")
    for i, (name, rgb) in enumerate(zip(labels, variants.values())):
        image = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        x = 18+i*360
        draw.text((x, 64), name, font=label, fill="#263747")
        scaled = image.copy()
        scaled.thumbnail((340, 480), Image.Resampling.LANCZOS)
        canvas.paste(scaled, (x, 99))
        for y, box in ((573, (55, 0, 422, 146)), (744, (505, 1042, 872, 1188))):
            patch = image.crop(box)
            patch.thumbnail((340, 130), Image.Resampling.LANCZOS)
            canvas.paste(patch, (x, y))
    canvas.save(path)


def plan_vehicle_surfaces(baseline, views, pairs, semantic, bays, allowed, *, roof_parallax_fallback=None):
    roof_masks = {name: value.roof for name, value in semantic.items()}
    _, roof_coverage, roof_records, info = project_roofs(
        np.zeros_like(baseline), views, roof_masks, pairs, bays, ~allowed, use_sena=False,
        roof_parallax_fallback=roof_parallax_fallback)
    if not roof_records and roof_parallax_fallback is None:
        raise ValueError("No foreground surfaces to protect")
    aligned_objects = np.zeros(allowed.shape, bool)
    models = []
    for entry in roof_records:
        left, top, right, bottom = bounds = tuple(entry["bay_bounds_xyxy"])
        patch = np.s_[top:bottom, left:right]
        roof = roof_coverage[patch].copy()
        _, body, body_meta = body_surface(bounds, roof, views, semantic, info["estimated_parallax_fraction"])
        body &= allowed[patch]
        aligned_objects[patch] |= roof | body
        models.append((entry, roof, body, body_meta))
    external_objects = visible_roofs_outside_bays(views, pairs, roof_masks, allowed)
    return aligned_objects, external_objects, roof_coverage, models, info


def run(source, out):
    work = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(work.parent/"rgb-vehicle-fusion-work"), str(work/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays, segment_images
    from segmentation import fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    scene = frames[SCENE]
    reference_map = geometry.read_rgb(source/"results/scene1/ground.png")
    shape = reference_map.shape[:2]
    cameras = calibrate(geometry, frames, reference_map)
    baselines = work/"multiplane-test"/"multiplane-sena"/"scene3.png"
    baseline = geometry.read_rgb(baselines)
    plane_only = geometry.read_rgb(work/"multiplane-test"/"multiplane"/"scene3.png")
    preserved_sena = np.any(baseline != plane_only, axis=2)
    bays = parking_bays()
    allowed = lot_interior(shape, bays)
    if np.any(preserved_sena & ~allowed):
        raise ValueError("The saved SENA correction crossed the permitted bay boundary")
    corridors = marking_corridors(shape, bays)
    model = XFeat(weights=str(work/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    views = {name: make_view(image, cameras[name], model, shape) for name, image in scene.items()}
    pairs = []
    for a, b in combinations(views, 2):
        if np.linalg.norm(views[a].center-views[b].center) <= 1150:
            matched = pair_matches((a, b), views)
            if matched is not None:
                pairs.append(matched)
    del model
    paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in geometry.VIEWS}
    semantic = {name: segment(image, paint[name]) for name, image in scene.items()}
    aligned_objects, external_objects, roof_coverage, models, info = plan_vehicle_surfaces(
        baseline, views, pairs, semantic, bays, allowed)
    occlusion_masks = vehicle_masks(frames, segment_images, segment, fixed_white_paint)
    archive, occlusion = rectify_all(frames, occlusion_masks, views)
    quality = np.stack([v.quality for v in views.values()])
    repaired, ghost_regions, repairs, visible_lines, stats = clean_plate(
        baseline, archive, occlusion, quality, allowed, aligned_objects | preserved_sena,
        external_objects, corridors, bays)
    final, chosen = texture_one_camera(repaired, models, views, semantic,
                                     info["estimated_parallax_fraction"], visible_lines | preserved_sena)
    if not np.array_equal(final[visible_lines], baseline[visible_lines]):
        raise ValueError("Observed existing parking paint changed")
    if not np.array_equal(final[~allowed], repaired[~allowed]):
        raise ValueError("Primary vehicle source changed pixels outside the bays")
    if not np.array_equal(final[preserved_sena], baseline[preserved_sena]):
        raise ValueError("The saved SENA corrections were changed")
    variants = {"01-multiplane": baseline, "02-verified-ground": repaired, "03-primary-camera": final}
    report = {
        "scene": 3,
        "ground": stats,
        "foreground": {"confirmed_surface_bays": len(models), "bays_with_primary_camera": len(chosen),
                       "changed_pixels_after_primary_source": int(np.count_nonzero(np.any(final != repaired, axis=2))),
                       "protected_foreground_pixels": int(aligned_objects.sum()),
                       "preserved_sena_correction_pixels": int(preserved_sena.sum()),
                       "protected_pixel_differences": int(np.count_nonzero(np.any(final[visible_lines] != baseline[visible_lines], axis=1))),
                       "primary_views": chosen},
        "outside_bay_ghost_proxy": edge_evaluation(source, geometry, variants, ghost_regions, allowed),
        "image_metrics": score_outputs(geometry, source, variants, corridors, bays, roof_coverage),
        "notes": "The saved Multi-plane plus SENA image is the baseline. Its SENA-corrected pixels are protected in both new variants. Background reference uses Scenes 1, 2, 4 and 5; every repaired pixel is copied from a verified source RGB image. The foreground uses Scene 3 only. Multi-plane geometry for each vehicle is held fixed during source selection. Foreground masks use synthetic RGB cues plus a pretrained RGB segmentation model for ground occlusion handling. Output contains no detector annotations. Blender Top serves only as an image comparison target.",
    }
    out.mkdir(parents=True, exist_ok=True)
    for key, rgb in variants.items():
        geometry.write_png(out/f"{key}.png", rgb)
    comparison(out/"comparison.png", variants)
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "foreground"}, indent=2), flush=True)
    print("Vehicle camera selection", len(chosen), report["foreground"]["changed_pixels_after_primary_source"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

