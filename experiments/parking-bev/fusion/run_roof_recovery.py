"""Recover visible roof patches from corroborating camera images after ground repair."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_full_canvas_sena import evaluate
from run_multiplane_sena import lot_interior
from run_scene1_ghost_cleanup import white_pixels
from run_scene3_markings_roofs import marking_corridors, project_roofs, remap
from run_sena_bev import make_view, pair_matches, project


def crop_candidates(grid, views, masks, fraction, allowed):
    rasters, coordinates, quality = [], [], []
    for name, view in views.items():
        flat = grid+(grid-view.center)*fraction
        source = project(flat, view.canvas_to_image)
        support = (remap(masks[name], source, cv2.INTER_NEAREST) > 0) & allowed
        rasters.append(support)
        coordinates.append(source)
        quality.append(remap(view.quality, flat, cv2.INTER_LINEAR))
    return np.asarray(rasters), coordinates, np.asarray(quality)


def find_component(support, anchor, *, partial=False):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(support.astype(np.uint8))
    h, w = support.shape
    if anchor.any():
        py, px = np.where(anchor)
        center = np.array([np.median(px), np.median(py)])
    else:
        center = (np.array([w, h])-1)/2
    best = None
    for i in range(1, count):
        _, _, pw, ph, area = stats[i]
        if not ((95 if partial else 190) <= area <= 1650
                and (8 if partial else 11) <= pw <= w-5
                and (10 if partial else 21) <= ph <= h-8):
            continue
        distance = np.abs(centers[i]-center)
        if np.any(distance > [12, 18]):
            continue
        patch = labels == i
        coherence = area/(pw*ph)
        if coherence < (.33 if partial else .40):
            continue
        prior_overlap = (patch & anchor).sum()/max(1, int(np.count_nonzero(patch | anchor)))
        if anchor.any() and prior_overlap < .18:
            continue
        merit = area**.55*(.72+coherence*.28)*(1+.80*prior_overlap) - np.linalg.norm(distance)*.55
        if best is None or merit > best[0]:
            best = (merit, patch)
    return best


def fused_roof_patch(grid, views, source_masks, anchor, safe, fraction, *, edge_fallback=False):
    chosen = None
    for ratio in (-.007, -.0035, 0., .0035, .007):
        result = crop_candidates(grid, views, source_masks, fraction+ratio, safe)
        masks, coordinates, quality = result
        votes = masks.sum(axis=0)
        support = votes >= 2
        if edge_fallback:
            bridged = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        else:
            bridged = support
        found = find_component(bridged, anchor, partial=edge_fallback)
        if found is None:
            continue
        merit, component = found
        component &= support
        if not component.any():
            continue
        agreement = np.asarray([np.count_nonzero(m & component) / np.count_nonzero(m | component) for m in masks])
        if not anchor.any():
            if edge_fallback:
                # Clipped views seldom agree on the whole roof. Require
                # a shared three-view core and only extend around that core.
                core = component & (votes >= 3)
                agreeing_views = np.count_nonzero((masks & component).sum(axis=(1, 2)) >= 24)
                if np.count_nonzero(core) < 22 or agreeing_views < 3:
                    continue
            elif np.count_nonzero(agreement >= .28) < 3:
                continue
        score = merit + 3*np.mean(votes[component])-abs(ratio)*460
        if edge_fallback:
            score += .22*np.count_nonzero(component & (votes >= 3))
        if chosen is None or score > chosen[0]:
            chosen = (score, component, masks, quality, coordinates, votes, fraction+ratio)
    if chosen is None:
        return None
    _, component, masks, quality, coordinates, votes, selected_fraction = chosen
    visible = masks & component
    weights = np.log1p(quality)
    coverage = np.sum(visible, axis=(1, 2))
    score = np.sum(weights*visible, axis=(1, 2))+.5*coverage
    best_camera = score.argmax()
    weights[best_camera] += 1.5
    weights[~visible] = -1e4
    take = weights.argmax(axis=0)
    yy, xx = np.indices(take.shape)
    pixels = np.asarray([remap(view.image, source, cv2.INTER_LINEAR)
                         for view, source in zip(views.values(), coordinates)])
    rgb = pixels[take, yy, xx]
    return component, rgb, votes, tuple(views)[best_camera], selected_fraction


def restore_roofs(current, before, plane_only, bays, allowed, corridors, views, masks, pairs, appearance,
                  *, learned_masks=False):
    baseline_sena = np.any(before != plane_only, axis=2)
    protect = ~allowed | baseline_sena | (white_pixels(current) & corridors)
    roof_in_current = appearance(current)[0]
    roof_in_before = appearance(before)[0]
    # A region closed horizontally and vertically is a gap in the existing
    # silhouette. Restrict extensions so offsets cannot widen whole roofs.
    crossed = (
        (cv2.morphologyEx(roof_in_current.astype(np.uint8), cv2.MORPH_CLOSE,
                          np.ones((1, 13), np.uint8)) > 0)
        & (cv2.morphologyEx(roof_in_current.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((13, 1), np.uint8)) > 0)
    )
    _, prior_roof, _, stats = project_roofs(
        np.zeros_like(current), views, masks, pairs, bays, ~allowed, use_sena=False)
    edge_masks = masks if learned_masks else {
        name: appearance(v.image)[0].astype(np.uint8) for name, v in views.items()
    }
    rgb = current.copy()
    coverage = np.zeros(allowed.shape, bool)
    rescued = []
    for left, top, right, bottom in bays:
        region = np.s_[top:bottom, left:right]
        yy, xx = np.mgrid[top:bottom, left:right]
        grid = np.stack((xx, yy), axis=-1).astype(np.float32)
        roof = prior_roof[region]
        safe = allowed[region] & ~(white_pixels(current[region]) & corridors[region])
        weak_edge = ((top < 140 or bottom > current.shape[0]-135)
                     and np.count_nonzero(roof_in_current[region] & safe) < 205)
        anchor = np.zeros_like(roof) if weak_edge else roof
        found = fused_roof_patch(grid, views, edge_masks if weak_edge else masks,
                                 anchor, safe, stats["estimated_parallax_fraction"],
                                 edge_fallback=weak_edge)
        if found is None:
            continue
        component, source, votes, camera, fraction = found
        source_is_roof = component if learned_masks else appearance(source)[0]
        if weak_edge:
            core = component & (votes >= 3)
            connected_to_core = cv2.dilate(core.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
            evidenced = connected_to_core & (votes >= 2)
        elif roof.any():
            solid = cv2.erode((votes >= 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            evidenced = solid & crossed[region]
        else:
            continue
        added = (component & source_is_roof & evidenced
                 & ~roof_in_current[region] & ~protect[region])
        if not np.any(added):
            continue
        rgb[region][added] = source[added]
        coverage[region] |= added
        rescued.append({"bounds_xyxy": [left, top, right, bottom],
                        "added_roof_pixels": int(added.sum()),
                        "returned_after_ground_cleanup": int(np.count_nonzero(added & roof_in_before[region])),
                        "minimum_supporting_views": int(votes[added].min()),
                        "best_source_camera": camera, "plane_fraction": float(fraction),
                        "edge_bay_truncated_roof_fallback": bool(weak_edge),
                        "roof_had_previous_surface": bool(roof.any())})
    if np.any(np.any(rgb != current, axis=2) & (protect | ~coverage)):
        raise ValueError("Roof recovery modified unqualified ground or a protected marking")
    return rgb, coverage, rescued


def reference_visibility(source, geometry, outputs):
    from evaluate import aligned_reference
    from segmentation import appearance

    m = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**m["ground"])
    metrics = []
    for scene, images in outputs:
        data = json.loads((source/f"reference/scene{scene}-top-camera.json").read_text("utf-8"))
        raw = geometry.read_rgb(source/f"reference/scene{scene}-top.png")
        top = aligned_reference(raw, data, ground, tuple(m["canvas"]))
        truth = appearance(top)[0]
        count = int(truth.sum())
        original, cleaned, repaired = (appearance(image)[0] for image in images)
        metrics.append({
            "scene": scene,
            "roof_reference_pixels": count,
            "roof_pixels_replaced_by_previous_ground_repair_at_reference_positions":
                int(np.count_nonzero(truth & original & ~cleaned)),
            "visible_roof_fraction_before_ground": float(np.count_nonzero(truth & original)/count),
            "visible_roof_fraction_after_ground": float(np.count_nonzero(truth & cleaned)/count),
            "visible_roof_fraction_after_rescue": float(np.count_nonzero(truth & repaired)/count),
            "added_pixels_on_reference_roof": int(np.count_nonzero((repaired & ~cleaned) & truth)),
            "restored_previously_replaced_roof_pixels":
                int(np.count_nonzero(truth & original & ~cleaned & repaired)),
            "added_pixels_outside_reference_roof": int(np.count_nonzero((repaired & ~cleaned) & ~truth)),
        })
    return metrics


def preview(path, scenes):
    from PIL import ImageOps
    canvas = Image.new("RGB", (1200, 812), "#eef2f6")
    draw = ImageDraw.Draw(canvas)
    font_file = "C:/Windows/Fonts/msjhbd.ttc"
    title = ImageFont.truetype(font_file, 29)
    caption = ImageFont.truetype(font_file, 22)
    draw.text((26, 22), "Scene 3　車頂補回前後", font=title, fill="#173049")
    for x, label, array in zip((25, 618), ("原核對後底圖＋車輛", "多視角補回車頂"),
                               (scenes[2][1][1], scenes[2][1][2])):
        image = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
        draw.text((x, 71), label, font=caption, fill="#173049")
        whole = ImageOps.contain(image, (560, 490), Image.Resampling.LANCZOS)
        canvas.paste(whole, (x+(560-whole.width)//2, 107))
        for offset, bounds in ((624, (115, 0, 395, 144)), (624, (495, 1036, 775, 1180))):
            pos = x+280 if bounds[0] > 400 else x
            panel = image.crop(bounds)
            canvas.paste(panel, (pos, offset))
    canvas.save(path)


def run(source, out, mask_dir=None):
    work = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(work.parent/"rgb-vehicle-fusion-work"), str(work/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance, fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    map_rgb = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, map_rgb)
    bays = parking_bays()
    allowed = lot_interior(map_rgb.shape[:2], bays)
    corridors = marking_corridors(map_rgb.shape[:2], bays)
    model = XFeat(weights=str(work/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    if mask_dir is None:
        paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in geometry.VIEWS}
    outputs, rows, detail = [], [], []
    out.mkdir(parents=True, exist_ok=True)
    for scene, images in enumerate(frames,1):
        target = f"scene{scene}.png"
        prior = geometry.read_rgb(work/"multiplane-sena-verified-ground"/target)
        before = geometry.read_rgb(work/"multiplane-test/multiplane-sena"/target)
        plane_only = geometry.read_rgb(work/"multiplane-test/multiplane"/target)
        views = {name: make_view(image, cameras[name], model, map_rgb.shape[:2]) for name, image in images.items()}
        if mask_dir is None:
            masks = {name: segment(image, paint[name]).roof for name, image in images.items()}
        else:
            masks = {}
            for name, image in images.items():
                path = mask_dir / "L3" / f"scene_{scene:03d}" / f"{name}.png"
                with Image.open(path) as prediction:
                    mask = np.asarray(prediction.convert("L"))
                if mask.shape != image.shape[:2]:
                    raise ValueError(f"Unexpected dimensions for {path}")
                masks[name] = (mask > 0).astype(np.uint8)
        matches = []
        for a, b in combinations(views, 2):
            if np.linalg.norm(views[a].center-views[b].center) <= 1150:
                match = pair_matches((a, b), views)
                if match is not None:
                    matches.append(match)
        result, coverage, added = restore_roofs(prior, before, plane_only, bays, allowed,
                                                corridors, views, masks, matches, appearance,
                                                learned_masks=mask_dir is not None)
        geometry.write_png(out/target, result)
        outputs.append((scene, (before, prior, result)))
        rows.append((scene, {"previous": prior, "roof_recovered": result}, {}))
        detail.append({"scene": scene, "changed_pixels": int(coverage.sum()),
                       "bays_recovered": len(added), "roof_repairs": added})
        print(f'Scene {scene}: {coverage.sum():,} roof pixels in {len(added)} bays', flush=True)
    evaluate(source, geometry, rows, bays)
    visibility = reference_visibility(source, geometry, outputs)
    for record, evaluated, (_, _, image_scores) in zip(detail, visibility, rows):
        record.update(evaluated)
        record.update(image_scores)
    report = {"source_masks": "fine-tuned roof segmentation" if mask_dir else "color rules",
              "method": "RGB roof-plane sweep near the fitted roof height. Fill enclosed roof gaps with eroded three-view support; crop-edge bays with a severely truncated roof can use adjacent corroborated roof pixels around a three-view core. Keep the previous verified ground, parking lines and SENA-changed pixels. Ground-truth overhead views are used only in image quality evaluation.",
              "scenes": detail}
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    preview(out/"scene3-comparison.png", outputs)
    print(json.dumps([v for v in visibility], indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, help="Use a MobileNetV3-U-Net prediction directory")
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve(), args.mask_dir)

