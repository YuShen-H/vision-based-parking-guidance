"""Compare parking-bay Multi-plane Homography with and without SENA residuals."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_full_canvas_sena import evaluate
from run_scene1_ghost_cleanup import rectify_all
from run_scene3_cars_only import body_surface
from run_scene3_markings_roofs import project_roofs
from run_sena_bev import bay_for_points, bilinear, holdout, local_deformation, make_view, pair_matches


BODY_COLORS = ("red", "blue", "white")


def plane_match_samples(pairs, views, semantic, bays, shape):
    width, height = shape[::-1]
    plane_masks = {}
    for name, view in views.items():
        layers = np.dstack((semantic[name].roof, semantic[name].parts))
        plane_masks[name] = cv2.warpPerspective(
            layers, view.canvas_to_image, (width, height),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
        ).astype(bool)
    grouped = defaultdict(list)
    for p in pairs:
        first, second = p.names
        ia, ib = (np.rint(p.points[:, i]).astype(int).clip([0, 0], [width-1, height-1])
                  for i in range(2))
        classes = plane_masks[first][ia[:, 1], ia[:, 0]] & plane_masks[second][ib[:, 1], ib[:, 0]]
        baseline = views[first].center-views[second].center
        disparity = (p.points[:, 1]-p.points[:, 0]) @ baseline / (baseline @ baseline)
        bay = bay_for_points(p.anchors, bays)
        for i in np.flatnonzero(p.elevated & (bay >= 0)):
            active = np.flatnonzero(classes[i])
            for category in active:
                for side, name in enumerate(p.names):
                    grouped[name, int(bay[i]), int(category)].append((
                        p.anchors[i], p.points[i, side], float(p.similarity[i]), p.names[1-side], disparity[i]))
    return grouped


def build_refiner(samples, views):
    stats = {"fields": {"roof": 0, "body": 0},
             "heldout": {"roof": [[], []], "body": [[], []]}}

    @lru_cache(maxsize=None)
    def refine(name, bay, bounds, fraction, category):
        family = "roof" if category == 0 else "body"
        entries = [obs for obs in samples.get((name, bay, category), ())
                   if abs(obs[4]-fraction) < (.017 if category == 0 else .019)]
        if len(entries) < 4:
            return None
        anchor = np.asarray([e[0] for e in entries])
        actual = np.asarray([e[1] for e in entries])
        nominal = anchor+(anchor-views[name].center)*fraction
        residual = actual-nominal
        test = holdout(anchor)
        train = [(e[0], r, e[2], e[3]) for e, r, skip in zip(entries, residual, test)
                 if not skip and np.linalg.norm(r) <= 13]
        field = local_deformation(train, bounds, minimum_offset=.8)
        if field is None:
            return None
        grid = field.grid.copy()
        length = np.linalg.norm(grid, axis=-1)
        grid *= np.minimum(1., 8/np.maximum(length, 1e-4))[..., None]
        dy, dx = np.gradient(grid, axis=(0, 1))
        determinant = (1+dx[..., 0])*(1+dy[..., 1])-dx[..., 1]*dy[..., 0]
        if float(determinant.min()) < .50:
            return None
        stats["fields"][family] += 1
        if np.any(test):
            differences = residual[test]
            predictions = bilinear(grid, anchor[test]-bounds[:2])
            a, b = stats["heldout"][family]
            a.extend(np.linalg.norm(differences, axis=1))
            b.extend(np.linalg.norm(differences-predictions, axis=1))
        return grid

    return refine, stats


def lot_interior(shape, bays):
    mask = np.zeros(shape, dtype=bool)
    for left, top, right, bottom in bays:
        mask[top+3:bottom-3, left+3:right-3] = True
    return mask


def asphalt_like(pixels):
    b, g, r = np.moveaxis(pixels.astype(np.int16), -1, 0)
    return ((r >= 114) & (r <= 151) & (b-g >= 6) & (b-g <= 18) &
            (g-r >= 6) & (g-r <= 19))


def restore_ground(base, active, rectified, occlusion, quality, scene):
    """Copy ground RGB from views that agree at the original ground plane."""
    bottom = base.copy()
    current, historical, missing = 0, 0, 0
    ys, xs = np.where(active)
    for start in range(0, len(ys), 16000):
        y, x = ys[start:start+16000], xs[start:start+16000]
        observations = rectified[:, :, y, x]
        q = quality[:, y, x]
        clean = asphalt_like(observations) & (q[:, None] > .020) & ~occlusion[:, :, y, x]
        safe = clean.any(axis=1).sum(axis=0) >= 2
        missing += int((~safe).sum())
        if not safe.any():
            continue
        colors = observations[:, :, safe]
        valid = clean[:, :, safe]
        accepted = colors.astype(np.float32)
        accepted[~valid] = np.nan
        center = np.nanmedian(accepted.reshape(-1, safe.sum(), 3), axis=0)
        distances = np.mean(np.abs(colors-center), axis=-1)
        q = q[:, safe]
        cost = -distances*.45 + np.log1p(q[:, None])*.45
        cost[:, scene] += .4
        cost[~valid] = -np.inf
        flat = cost.reshape(-1, int(safe.sum())).argmax(axis=0)
        cameras, times = np.unravel_index(flat, cost.shape[:2])
        replacement = colors[cameras, times, np.arange(len(times))]
        gy, gx = y[safe], x[safe]
        old = base[gy, gx]
        protect_paint = deliberate_white(old) & (np.mean(np.abs(old-center), axis=1) < 24)
        override = (~protect_paint & (~asphalt_like(old) |
                    (np.mean(np.abs(old-center), axis=1) > 5)))
        bottom[gy[override], gx[override]] = replacement[override]
        current += int(np.count_nonzero(override & (times == scene)))
        historical += int(np.count_nonzero(override & (times != scene)))
    return bottom, {"ground_samples_same_scene": current, "ground_samples_other_snapshots": historical,
                    "ground_candidates_without_two_clear_views": missing}


def deliberate_white(rgb):
    return (rgb.min(axis=-1) >= 143) & (np.ptp(rgb, axis=-1) <= 21)


def composite_surfaces(base, roofs, masks, roof_records, bounds_to_index, views, semantic, fraction,
                       refinement=None, fixed_planes=None):
    result = base.copy()
    body_planes, selected_fields = {}, 0
    for e in roof_records:
        bounds = tuple(e["bay_bounds_xyxy"])
        left, top, right, bottom = bounds
        crop = np.s_[top:bottom, left:right]
        rmask = masks[crop]
        simple, simple_mask, simple_meta = body_surface(bounds, rmask, views, semantic, fraction,
                 plane=None if fixed_planes is None else fixed_planes.get(bounds))
        if simple_meta is not None:
            plane = (simple_meta["body_parallax_fraction"], BODY_COLORS.index(simple_meta["body_color"]))
            body_planes[bounds] = plane
            if refinement is not None:
                offsets = {name: refinement(name, bounds_to_index[bounds], bounds, *plane[:1], plane[1]+1)
                           for name in views}
                if any(v is not None for v in offsets.values()):
                    styled, styled_mask, styled_meta = body_surface(
                        bounds, rmask, views, semantic, fraction, plane=plane,
                        plane_refiner=lambda name, f, color: offsets[name])
                    if (styled_meta is not None and
                        styled_meta["body_agreement"] >= simple_meta["body_agreement"]*.98 and
                        styled_mask.sum() >= simple_mask.sum()*.87):
                        simple, simple_mask = styled, styled_mask
                        selected_fields += 1
            result[crop][simple_mask] = simple[simple_mask]
        else:
            body_planes[bounds] = None
        roof_alpha = np.clip(cv2.distanceTransform(rmask.astype(np.uint8), cv2.DIST_L2, 5)/1.25, 0, 1)
        original = result[crop][rmask].astype(np.float32)
        rgba = roofs[crop][rmask] + original*(1-roof_alpha[rmask, None])
        result[crop][rmask] = np.rint(rgba).clip(0, 255).astype(np.uint8)
    return result, body_planes, selected_fields


def make_comparison(path, row):
    panel = Image.new("RGB", (1110, 1020), "#eef1f4")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 26)
    small = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 19)
    draw.text((23,23), "Scene 3　車格內多平面投影", font=font, fill="#203448")
    variants = (("原版車格內 SENA", "sena_bays"),
                ("多平面 Homography", "multiplane"),
                ("多平面 Homography＋SENA", "multiplane_sena"))
    for i, (label, key) in enumerate(variants):
        x = 22+i*365
        rgb = Image.fromarray(cv2.cvtColor(row[key], cv2.COLOR_BGR2RGB))
        draw.text((x,72), label, font=small, fill="#203448")
        full = rgb.copy()
        full.thumbnail((344,520), Image.Resampling.LANCZOS)
        panel.paste(full, (x,109))
        for y, box in ((590, (104, 186, 435, 328)), (786, (497, 426, 828, 572))):
            panel.paste(rgb.crop(box), (x,y))
    draw.text((22,556), "左上排局部", font=small, fill="#203448")
    draw.text((22,751), "右側停車排局部", font=small, fill="#203448")
    panel.crop((0,0,1110,962)).save(path)


def run(source, out):
    work = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(work.parent/"rgb-vehicle-fusion-work"), str(work/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    canvas = geometry.read_rgb(source/"results/scene1/ground.png")
    cams = calibrate(geometry, frames, canvas)
    bays = parking_bays()
    allowed = lot_interior(canvas.shape[:2], bays)
    bounds_to_index = {tuple(bounds): i for i, bounds in enumerate(bays)}
    model = XFeat(weights=str(work/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in geometry.VIEWS}
    semantic = [{name: segment(image, paint[name]) for name, image in frame.items()} for frame in frames]
    blocked = [{name: cv2.dilate(value.vehicle, np.ones((5, 5), np.uint8)) for name, value in labels.items()}
               for labels in semantic]
    dirs = {key: out/key for key in ("multiplane", "multiplane-sena")}
    for destination in dirs.values():
        destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, frame in enumerate(frames):
        views = {name: make_view(image, cams[name], model, canvas.shape[:2]) for name, image in frame.items()}
        if index == 0:
            archive, occlusions = rectify_all(frames, blocked, views)
            quality = np.asarray([v.quality for v in views.values()])
            owner = quality.argmax(axis=0)
            yy, xx = np.indices(owner.shape)
        base = archive[owner, index, yy, xx].copy()
        base[quality.max(axis=0) <= 0] = 0
        pairs = []
        for a, b in combinations(views, 2):
            if np.linalg.norm(views[a].center-views[b].center) <= 1150:
                matched = pair_matches((a, b), views)
                if matched is not None:
                    pairs.append(matched)
        labels = semantic[index]
        roof_masks = {name: data.roof for name, data in labels.items()}
        refiner, diagnostics = build_refiner(plane_match_samples(pairs, views, labels, bays, allowed.shape), views)
        clear = np.zeros_like(base)
        plain_roofs, plain_mask, plain_records, pm = project_roofs(
            clear, views, roof_masks, pairs, bays, ~allowed, use_sena=False)
        local_roofs, local_mask, local_records, lm = project_roofs(
            clear, views, roof_masks, pairs, bays, ~allowed, plane_refiner=refiner)
        active = np.zeros_like(allowed)
        for record in plain_records+local_records:
            left, top, right, bottom = record["bay_bounds_xyxy"]
            active[top:bottom, left:right] = True
        ground, ground_stats = restore_ground(base, active & allowed, archive, occlusions, quality, index)
        plain, planes, _ = composite_surfaces(ground, plain_roofs, plain_mask, plain_records,
                                bounds_to_index, views, labels, pm["estimated_parallax_fraction"])
        local, _, body_updates = composite_surfaces(ground, local_roofs, local_mask, local_records,
                                bounds_to_index, views, labels, lm["estimated_parallax_fraction"],
                                refinement=refiner, fixed_planes=planes)
        # Leave the same three-pixel frame around each bay and retain the
        # pure ground homography everywhere outside the accepted interiors.
        for image in (plain, local):
            image[~allowed] = base[~allowed]
        old = geometry.read_rgb(work/"results"/f"scene{index+1}.png")
        if np.any(old[~allowed] != base[~allowed]):
            raise ValueError("Parking-bay protection differs from the previous SENA experiment")
        diff = np.any(plain != local, axis=2)
        if np.any(diff & ~allowed):
            raise ValueError("SENA produced changes outside of a parking bay")
        stats = {"scene": index+1, "camera_pairs": len(pairs),
                 "multiplane_roof_patches": len(plain_records), "sena_roof_patches": len(local_records),
                 "sena_selected_roof_refinements": lm["roof_patches_with_local_affine"],
                 "sena_selected_body_refinements": body_updates,
                 "fitted_fields_by_plane": diagnostics["fields"],
                 "sena_changed_pixels_vs_multiplane": int(diff.sum()),
                 "changed_pixels_outside_bay_interiors": int(np.count_nonzero(
                     np.any(local != base, axis=2) & ~allowed)),
                 "ground": ground_stats,
                 "heldout_residuals": {category: {"count": len(a),
                       "plane_only_px": float(np.mean(a)) if a else None,
                       "plane_sena_px": float(np.mean(b)) if b else None}
                     for category, (a,b) in diagnostics["heldout"].items()}}
        for key, image in (("multiplane", plain), ("multiplane-sena", local)):
            geometry.write_png(dirs[key]/f"scene{index+1}.png", image)
        rows.append((index+1, {"homography": base, "sena_bays": old, "multiplane": plain,
                             "multiplane_sena": local}, stats))
        print("Scene", index+1, json.dumps(stats), flush=True)
    evaluate(source, geometry, rows, bays)
    make_comparison(out/"scene3-comparison.png", rows[2][1])
    definition = rows[0][2]["reference_metrics"]
    aggregate = {variant: {key: float(np.mean([row["reference_metrics"][variant][key]
                                               for _, _, row in rows]))
                           for key in values} for variant, values in definition.items()}
    report = {
        "method": "Fixed ground, roof and body planar homographies inferred from RGB. Optional SENA local affine/FFD residual on the body and roof planes. Geometry outside bay interiors is bit-identical to the ground-homography control.",
        "ablation": "Both versions share the same restored ground and initial homologous plate/body plane. Texture is copied from the input cameras in the current scene. Ground donors can come from another snapshot of the same rig. The test uses synthetic RGB color cues for vehicle surfaces.",
        "evaluation": "The top camera is used only after reconstruction. IoU uses an estimated roof color mask. No downstream detector was run.",
        "mean": aggregate, "scenes": [row for _, _, row in rows],
    }
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

