"""Recover a clean Scene 3 road layer before compositing observed roof textures."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

from run_scene3_markings_roofs import marking_corridors, project_roofs, remap, score_outputs
from run_sena_bev import make_view, pair_matches, project


def row_regions(shape, bays):
    area = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in bays:
        area[max(1, top-29):min(shape[0]-1, bottom+31),
             max(1, left-62):min(shape[1]-1, right+62)] = True
    return area


def road_like(pixels):
    b, g, r = np.moveaxis(pixels.astype(np.int16), -1, 0)
    return (r >= 114) & (r <= 149) & (b-g >= 6) & (b-g <= 17) & (g-r >= 6) & (g-r <= 19)


def yellow_pixels(pixels):
    b, g, r = np.moveaxis(pixels.astype(np.int16), -1, 0)
    return (r >= 140) & (g >= 125) & (r-b >= 24) & (g-b >= 11)


def white_pixels(pixels):
    return (pixels.min(axis=-1) >= 145) & (np.ptp(pixels, axis=-1) < 24)


def paint_footprint(marking_source, corridors, bays):
    white = white_pixels(marking_source) & corridors
    horizontal = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 13), np.uint8)) > 0
    vertical = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((13, 1), np.uint8)) > 0
    narrow = np.zeros_like(white)
    for left, top, right, bottom in bays:
        for x in (left, right):
            strip = vertical[top:bottom+1, x-4:x+5]
            strength = strip.sum(axis=0)
            if strength.max() >= 12:
                center = x-4+int(strength.argmax())
                narrow[top:bottom+1, center-1:center+2] |= vertical[top:bottom+1, center-1:center+2]
        for y in (top, bottom):
            strip = horizontal[y-4:y+5, left:right+1]
            strength = strip.sum(axis=1)
            if strength.max() >= 11:
                center = y-4+int(strength.argmax())
                narrow[center-1:center+2, left:right+1] |= horizontal[center-1:center+2, left:right+1]
    antialias = cv2.dilate(narrow.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (narrow | (antialias & road_like(marking_source))) & corridors


def observed_road(views, frames, baseline, markings_only, bays):
    height, width = baseline.shape[:2]
    roi = row_regions((height, width), bays)
    rows, cols = np.where(roi)
    grid = np.stack((cols, rows), axis=-1)
    coords = []
    for view in views.values():
        coords.append(project(grid, view.canvas_to_image).astype(np.float32))
    quality_all = np.stack([view.quality[rows, cols] for view in views.values()])
    out = baseline.copy()
    editable_corridor = marking_corridors((height, width), bays)
    verified_paint = paint_footprint(markings_only, editable_corridor, bays)
    parking_surface = np.zeros_like(roi)
    for left, top, right, bottom in bays:
        parking_surface[max(0, top-24):min(height, bottom+28),
                        max(0, left-31):min(width, right+31)] = True
    # Side and center traffic aisles have ground-level arrows and crossings.
    # Protect observed paint there even where the foreground search overlaps.
    circulation = np.zeros_like(roi)
    circulation[:, :104] = True
    circulation[:, 423:498] = True
    circulation[:, 811:] = True
    for start, stop in ((112, 204), (546, 641), (984, 1077)):
        circulation[start:stop] = True
    out[verified_paint] = markings_only[verified_paint]
    road_replaced = np.zeros((height, width), bool)
    observed = np.zeros((height, width), bool)
    observed_rgb = np.zeros_like(out)
    lane_marks = np.zeros((height, width), bool)
    preserved_lane_paint = 0
    for start in range(0, len(rows), 24000):
        sl = slice(start, start+24000)
        y, x = rows[sl], cols[sl]
        colors = np.asarray([
            [remap(frame[name], maps[sl].reshape(1, -1, 2), cv2.INTER_LINEAR)[0]
             for frame in frames] for name, maps in zip(views, coords)
        ])
        quality = quality_all[:, sl]
        covered = quality[:, None] > .02
        asphalt = road_like(colors) & covered
        support = asphalt.any(axis=1).sum(axis=0)
        valid = support >= 2
        all_original = baseline[y, x]
        bright_support = ((white_pixels(colors) & covered).sum(axis=1) >= 2).sum(axis=0)
        gold_support = ((yellow_pixels(colors) & covered).sum(axis=1) >= 2).sum(axis=0)
        lanes = ((~parking_surface[y, x] | circulation[y, x]) & ~editable_corridor[y, x]
                 & ((white_pixels(all_original) & (bright_support >= 2))
                    | (yellow_pixels(all_original) & (gold_support >= 2))))
        lane_marks[y[lanes], x[lanes]] = True
        if not valid.any():
            continue
        local = colors[:, :, valid].astype(np.float32)
        local[~asphalt[:, :, valid]] = np.nan
        median = np.nanmedian(local.reshape(-1, int(valid.sum()), 3), axis=0)
        dist = np.mean(np.abs(colors[:, :, valid].astype(np.float32)-median), axis=-1)
        q = np.log1p(quality[:, valid])[:, None]
        scores = -.72*dist + .30*q + .10*(np.arange(len(frames))[None, :, None] == 0)
        scores[~asphalt[:, :, valid]] = -np.inf
        camera_id, time_id = np.unravel_index(scores.reshape(-1, int(valid.sum())).argmax(axis=0), scores.shape[:2])
        direct_rgb = colors[camera_id, time_id, np.flatnonzero(valid)]
        original = all_original[valid]
        protected_lane = lanes[valid]
        protected_parking = verified_paint[y[valid], x[valid]]
        preserve = protected_lane | protected_parking
        observed[y[valid], x[valid]] = True
        observed_rgb[y[valid], x[valid]] = direct_rgb
        original_good = road_like(original) & (np.mean(np.abs(original-median), axis=1) <= 4)
        change = ~preserve & ~original_good
        out[y[valid][change], x[valid][change]] = direct_rgb[change]
        road_replaced[y[valid][change], x[valid][change]] = True
        preserved_lane_paint += int(protected_lane.sum())
    # Where all cameras lost the asphalt behind an object, the nearest
    # confirmed pavement pixel fills the plain surface without tracing paint.
    needs_fill = roi & ~observed & ~verified_paint & ~lane_marks & ~road_like(out)
    distance, indices = distance_transform_edt(~observed, return_indices=True)
    supported_fill = needs_fill & (distance <= 28)
    out[supported_fill] = observed_rgb[indices[0, supported_fill], indices[1, supported_fill]]
    if np.any(np.any(out != baseline, axis=-1) & ~(roi | verified_paint)):
        raise ValueError("Ground reconstruction changed pixels outside the parking-row region")
    return out, verified_paint, roi, {
        "observed_asphalt_replacements": int(road_replaced.sum()),
        "protected_parking_paint_pixels": int(verified_paint.sum()),
        "supported_lane_paint_pixels": preserved_lane_paint,
        "locally_filled_pavement_pixels": int(supported_fill.sum()),
        "unfilled_pavement_pixels": int(np.count_nonzero(needs_fill & ~supported_fill)),
    }


def compare_ground(geometry, source, previous, current, roi):
    from evaluate import aligned_reference
    from segmentation import fixed_white_paint, segment

    metadata = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**metadata["ground"])
    size = tuple(metadata["canvas"])
    refs = []
    for i in range(1, 6):
        camera = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        refs.append(aligned_reference(geometry.read_rgb(source/f"reference/scene{i}-top.png"),
                                      camera, ground, size))
    top = refs[2]
    expected = segment(top, fixed_white_paint(refs)).vehicle
    eligible = roi & (cv2.dilate(expected, np.ones((13, 13), np.uint8)) == 0)
    eligible[:5] = False
    eligible[-5:] = False
    errors = {}
    for name, rgb in (("previous", previous), ("new", current)):
        err = np.mean(np.abs(rgb.astype(np.float32)-top), axis=2)
        errors[name] = {"ground_mae": float(err[eligible].mean()),
                        "ground_pixels_error_over_25": int(np.count_nonzero(eligible & (err > 25)))}
    return errors


def preview(out, before, after):
    width = 1240
    canvas = Image.new("RGB", (width, 1110), "#eff2f5")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 27)
    for i, (name, image) in enumerate(zip(("上一版融合", "重建乾淨底圖＋原始車頂"), (before, after))):
        x = 26+i*610
        draw.text((x, 20), name, font=font, fill="#1c2d3c")
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        scaled = rgb.copy()
        scaled.thumbnail((580, 750), Image.Resampling.LANCZOS)
        canvas.paste(scaled, (x+(580-scaled.width)//2, 60))
        for y, bounds in ((840, (0, 0, 920, 164)), (985, (0, 1046, 920, 1189))):
            crop = rgb.crop(bounds)
            crop.thumbnail((580, 115), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x+(580-crop.width)//2, y))
    canvas.save(out)


def run(source, target):
    base = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(base.parent/"rgb-vehicle-fusion-work"), str(base/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    source_map = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, source_map)
    scene = frames[2]
    model = XFeat(weights=str(base/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    views = {name: make_view(image, cameras[name], model, source_map.shape[:2]) for name, image in scene.items()}
    matches = []
    for a, b in combinations(views, 2):
        if np.linalg.norm(views[a].center-views[b].center) <= 1150:
            match = pair_matches((a, b), views)
            if match is not None:
                matches.append(match)
    bays = parking_bays()
    before = base/"scene3-markings-roofs"
    baseline = geometry.read_rgb(before/"01-homography.png")
    marking_source = geometry.read_rgb(before/"02-markings.png")
    previous = geometry.read_rgb(before/"03-markings-and-roofs.png")
    atlas, paint, roi, ground_stats = observed_road(views, [scene]+[f for i, f in enumerate(frames) if i != 2],
                                                   baseline, marking_source, bays)
    roof_masks = {
        name: cv2.morphologyEx(appearance(img)[0].astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        for name, img in scene.items()
    }
    final, coverage, layers, roof_stats = project_roofs(atlas, views, roof_masks, matches, bays, paint)
    assert not np.any(coverage & paint)
    corridor = marking_corridors(source_map.shape[:2], bays)
    metrics = score_outputs(geometry, source, {"previous": previous, "new": final}, corridor, bays, coverage)
    ground_metrics = compare_ground(geometry, source, previous, final, roi)
    target.mkdir(parents=True, exist_ok=True)
    geometry.write_png(target/"scene3-fused.png", final)
    preview(target/"scene3-comparison.png", previous, final)
    report = {"scene": 3, "ground_recovery": ground_stats, "roof_alignment": roof_stats,
              "rgb_metrics": metrics, "ground_rgb_metrics": ground_metrics,
              "notes": "Raw Scene 3 RGB supplies roof texture. The same fixed rig supplies directly observed ground-colored pixels. Short holes in flat asphalt use the nearest confirmed pavement sample. Parking-line pixels come from the prior line-only version and are filtered around the observed center of each stripe. Material and roof segmentation are specific to the synthetic RGB domain. Overhead renders are used only for evaluating the completed RGB images."}
    (target/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

