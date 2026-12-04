"""Fuse visible Scene 3 vehicle top surfaces into a transparent BEV layer."""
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

from run_scene3_markings_roofs import project_roofs, remap
from run_sena_bev import make_view, pair_matches, project


def body_surface(bounds, roof, views, semantics, roof_fraction, *, plane=None, plane_refiner=None):
    left, top, right, bottom = bounds
    yy, xx = np.mgrid[top:bottom, left:right]
    grid = np.stack((xx, yy), axis=-1).astype(np.float32)
    py, px = np.where(roof)
    cx = np.clip(np.median(px), (right-left)*.33, (right-left)*.67)
    cy = np.clip(np.median(py), (bottom-top)*.40, (bottom-top)*.60)
    wide = (right-left)*.48
    long = (bottom-top)*.47
    vicinity = ((abs(xx-left-cx)/wide)**6 + (abs(yy-top-cy)/long)**6 <= 1)
    vicinity[:2] = False
    vicinity[:, :2] = False
    vicinity[-2:] = False
    vicinity[:, -2:] = False
    best = None
    fractions = np.linspace(roof_fraction*.22, roof_fraction*.85, 13) if plane is None else [plane[0]]
    for fraction in fractions:
        cursors = [grid+(grid-v.center)*fraction for v in views.values()]
        if plane_refiner is not None and plane is not None:
            for i, name in enumerate(views):
                field = plane_refiner(name, float(fraction), plane[1])
                if field is not None:
                    cursors[i] += field
        coords = [project(g, v.canvas_to_image) for g, v in zip(cursors, views.values())]
        parts = np.asarray([remap(semantics[n].parts, c, cv2.INTER_NEAREST)
                            for n, c in zip(views, coords)], dtype=bool)
        votes = parts.sum(axis=0, dtype=np.int16)
        support = votes*(votes-1)
        scores = support[vicinity].sum(axis=0)
        color = int(scores.argmax()) if plane is None else plane[1]
        score = int(scores[color])
        if best is None or score > best[0]:
            best = score, color, float(fraction), cursors, coords, parts[..., color], votes[..., color]
    score, color, fraction, cursors, coords, masks, counts = best
    if score < 90:
        return np.zeros((*roof.shape, 3), np.uint8), np.zeros(roof.shape, bool), None

    confident = (counts >= 2) & vicinity
    connected = cv2.morphologyEx((confident | roof).astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((5, 5), np.uint8))
    _, ids, _, _ = cv2.connectedComponentsWithStats(connected)
    close_to_roof = cv2.dilate(roof.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    touching = np.unique(ids[close_to_roof & (ids > 0)])
    connected = np.isin(ids, touching)
    # One-view pixels only extend a surface already supported by two views.
    halo = cv2.dilate(confident.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    support = ((counts >= 2) | ((counts == 1) & halo)) & connected & vicinity
    observed = support & ~roof
    if not np.any(observed):
        return np.zeros((*roof.shape, 3), np.uint8), np.zeros(roof.shape, bool), None
    images = np.asarray([remap(v.image, c, cv2.INTER_LINEAR) for v, c in zip(views.values(), coords)])
    quality = np.asarray([remap(v.quality, g, cv2.INTER_LINEAR) for v, g in zip(views.values(), cursors)])
    rank = np.log1p(quality)
    mass = np.sum(rank*masks*support, axis=(1, 2))
    preferred = int(mass.argmax())
    rank[preferred] += 1.25
    rank[~masks] = -1e6
    index = rank.argmax(axis=0)
    dy, dx = np.indices(index.shape)
    rgb = images[index, dy, dx]
    # Remove isolated silhouette pixels and bridge short gaps between
    # observed body surfaces and the roof using nearby source texture.
    silhouette = (observed | roof).astype(np.uint8)
    rounded = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, rounded) > 0
    bridge = cv2.morphologyEx((silhouette | roof).astype(np.uint8),
                              cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    distance, nearest = distance_transform_edt(~observed, return_indices=True)
    cleaned = bridge & ~roof & vicinity & (distance <= 2.5)
    fill = cleaned & ~observed
    rgb[fill] = rgb[nearest[0, fill], nearest[1, fill]]
    support = cleaned
    return rgb, support, {
        "body_color": ("red", "blue", "white")[color],
        "body_parallax_fraction": fraction,
        "body_top_pixels": int((support & ~roof).sum()),
        "preferred_body_camera": tuple(views)[preferred],
        "body_agreement": score,
    }


def transparent_cars(views, masks, roof_masks, matches, shape, bays):
    plane = np.zeros((*shape, 3), dtype=np.uint8)
    roofs, coverage, records, stats = project_roofs(
        plane, views, roof_masks, matches, bays, np.zeros(shape, dtype=bool))
    cars = np.zeros((*shape, 4), dtype=np.uint8)
    detail = []
    for entry in records:
        left, top, right, bottom = entry["bay_bounds_xyxy"]
        region = np.s_[top:bottom, left:right]
        roof = coverage[region]
        body_rgb, body, body_details = body_surface(entry["bay_bounds_xyxy"], roof, views, masks,
                                                    stats["estimated_parallax_fraction"])
        roof_alpha = np.clip(cv2.distanceTransform(roof.astype(np.uint8), cv2.DIST_L2, 5)/1.25, 0, 1)
        roof_rgb = roofs[region].astype(np.float32)
        roof_rgb[roof] /= roof_alpha[roof, None]
        patch = cars[region]
        patch[body, :3] = body_rgb[body]
        patch[roof, :3] = np.rint(roof_rgb[roof]).clip(0, 255).astype(np.uint8)
        patch[..., 3] = (body | roof).astype(np.uint8)*255
        detail.append({**entry, "visible_body_surface": body_details})
    return cars, detail, stats


def compare_reference(source, geometry, cars, detail):
    from evaluate import aligned_reference
    from segmentation import fixed_white_paint, segment

    geometry_record = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**geometry_record["ground"])
    refs = []
    for i in range(1, 6):
        metadata = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        refs.append(aligned_reference(geometry.read_rgb(source/f"reference/scene{i}-top.png"),
                                      metadata, ground, tuple(geometry_record["canvas"])))
    truth = segment(refs[2], fixed_white_paint(refs)).vehicle > 0
    silhouette = cars[..., 3] > 0
    return {"reference_vehicle_mask_iou": float(np.count_nonzero(truth & silhouette) /
                                                np.count_nonzero(truth | silhouette)),
            "vehicle_patches": len(detail),
            "vehicle_patches_with_visible_body": sum(
                bool(entry["visible_body_surface"] and
                     entry["visible_body_surface"]["body_top_pixels"] > 20) for entry in detail)}


def make_preview(path, cars, detail):
    font = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 26)
    label = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 19)
    canvas = Image.new("RGB", (1050, 875), "#e9edf0")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 16), "Scene 3　俯視車輛圖層", font=font, fill="#24313b")
    draw.text((24, 59), "車輛原位置", font=label, fill="#24313b")
    draw.text((656, 59), "車輛局部放大", font=label, fill="#24313b")
    raw = Image.fromarray(cv2.cvtColor(cars, cv2.COLOR_BGRA2RGBA))
    full = raw.copy()
    full.thumbnail((565, 742), Image.Resampling.LANCZOS)
    canvas.paste(full, (20, 100), full)
    examples = sorted(detail, key=lambda e: (e["visible_body_surface"] or {}).get("body_top_pixels", 0),
                      reverse=True)
    shown = []
    for color in ("red", "blue", "white"):
        matching = [e for e in examples if (e["visible_body_surface"] or {}).get("body_color") == color]
        shown.extend(matching[:2])
    for i, entry in enumerate(shown):
        x = 655+(i%2)*187
        y = 112+(i//2)*229
        vehicle = raw.crop(tuple(entry["bay_bounds_xyxy"]))
        bounds = vehicle.getbbox()
        if bounds is None:
            continue
        vehicle = vehicle.crop(bounds)
        vehicle = vehicle.resize((vehicle.width*2, vehicle.height*2), Image.Resampling.LANCZOS)
        draw.rounded_rectangle((x, y, x+168, y+205), radius=10, fill="#d9dfe5")
        canvas.paste(vehicle, (x+(168-vehicle.width)//2, y+(205-vehicle.height)//2), vehicle)
    canvas.save(path)


def run(source, target):
    experiment = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(experiment.parent/"rgb-vehicle-fusion-work"), str(experiment/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    scene = frames[2]
    canvas = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, canvas)
    model = XFeat(weights=str(experiment/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    views = {name: make_view(image, cameras[name], model, canvas.shape[:2]) for name, image in scene.items()}
    matches = []
    for a, b in combinations(views, 2):
        if np.linalg.norm(views[a].center-views[b].center) <= 1150:
            pair = pair_matches((a, b), views)
            if pair is not None:
                matches.append(pair)
    semantics = {name: segment(image, fixed_white_paint([f[name] for f in frames]))
                 for name, image in scene.items()}
    roofs = {name: value.roof for name, value in semantics.items()}
    cars, details, alignment = transparent_cars(views, semantics, roofs, matches,
                                                 canvas.shape[:2], parking_bays())
    if not details or not np.count_nonzero(cars[..., 3]):
        raise ValueError("No vehicles were projected")
    target.mkdir(parents=True, exist_ok=True)
    geometry.write_png(target/"scene3-cars.png", cars)
    make_preview(target/"scene3-cars-preview.png", cars, details)
    metrics = compare_reference(source, geometry, cars, details)
    report = {"scene": 3,
              "method": "RGB two-plane projection. The body plane and roof plane are aligned separately. Body texels use consistent evidence from multiple cameras, with short silhouette gaps filled from nearby observed body texture. Roof texels use a selected view. Synthetic color cues supply body and roof masks. Blender Top is evaluation only.",
              "roof_alignment": alignment, "reference_check": metrics, "vehicles": details}
    (target/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

