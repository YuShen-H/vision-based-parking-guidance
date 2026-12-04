"""Compare corroborated and single-camera roof patches in the two outer parking rows."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_multiplane_sena import build_refiner, lot_interior, plane_match_samples
from run_roof_recovery import find_component
from run_scene3_markings_roofs import estimate_roof_parallax, marking_corridors, remap
from run_sena_bev import make_view, project
from run_verified_ground_batch import matched_pairs


WORK = Path(__file__).resolve().parent
EXPERIMENT = WORK / 'composition-finetune'
BAND = 140


@dataclass
class Candidate:
    name: str
    score: float
    patch: np.ndarray
    source: np.ndarray
    fraction: float
    refined: bool


def source_points(grid, view, fraction, offset):
    plane = grid + (grid-view.center)*fraction
    if offset is not None:
        plane = plane + offset
    source = project(plane, view.canvas_to_image)
    x, y = np.moveaxis(source, -1, 0)
    h, w = view.image.shape[:2]
    margin = np.minimum.reduce((x, y, w-1-x, h-1-y))
    # At the outer rows, the elevated projection can extend past the ground canvas
    # even though the source camera still contains the whole roof patch.
    matrix = view.canvas_to_image
    divisor = plane @ matrix[2, :2] + matrix[2, 2]
    area = abs(np.linalg.det(matrix)) / np.maximum(divisor, .01)**3
    quality = area * np.clip(margin/22, 0, 1) * (divisor > 0)
    return source, margin, quality


def best_source(grid, bays_index, bounds, safe, anchor, views, masks, fraction, refine):
    best = None
    support = {}
    midpoint = (np.asarray(safe.shape[::-1])-1)/2
    for delta in (-.008, -.004, 0., .004, .008):
        level = fraction + delta
        support[level] = {}
        for name, view in views.items():
            raw_mask = masks[name]
            local = refine(name, bays_index, bounds, level, 0)
            visible = np.zeros(safe.shape, dtype=bool)
            support[level][name] = visible
            for offset in ((None,) if local is None else (None, local)):
                coords, margin, quality = source_points(grid, view, level, offset)
                mask = (remap(raw_mask, coords, cv2.INTER_NEAREST) > 0) & (margin >= 3) & (quality > 0) & safe
                visible |= mask
                found = find_component(mask, anchor, partial=True)
                if found is None:
                    continue
                score, patch = found
                y, x = np.nonzero(patch)
                width, height = np.ptp(x)+1, np.ptp(y)+1
                size, fill = len(x), len(x)/(width*height)
                center = np.abs(np.array([x.mean(), y.mean()])-midpoint)
                inset = float(np.percentile(margin[patch], 15))
                detail = float(np.median(quality[patch]))
                if (size < 150 or not 10 <= width <= 37 or not 17 <= height <= 63
                        or not .95 <= height/width <= 4.8 or fill < .46 or inset < 7 or detail < .04):
                    continue
                if not anchor.any() and (size < 240 or width < 13 or height < 24
                                         or np.any(center > [8, 15]) or fill < .53 or inset < 11):
                    continue
                score += .04*min(inset, 75.) + 6*np.log1p(detail) - 520*abs(delta)
                if offset is not None:
                    score -= .8
                if best is None or score > best.score:
                    best = Candidate(name, float(score), patch, coords, level, offset is not None)
    if best is None:
        return None, None
    # Allow one pixel of projected variation when measuring confirmation from another camera.
    opposite = np.logical_or.reduce([mask for name, mask in support[best.fraction].items()
                                     if name != best.name])
    near = cv2.dilate(opposite.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return best, near & best.patch


def paste_patch(base, result, region, pixels, patch, alpha):
    weight = alpha[patch, None]
    result[region][patch] = np.rint(
        base[region][patch]*(1-weight) + pixels[patch]*weight).astype(np.uint8)


def reconstruct(base, views, labels, pairs, bays, edges, safe, appearance):
    h, w = base.shape[:2]
    masks = {name: data.roof for name, data in labels.items()}
    roof_bevs = {name: cv2.warpPerspective(masks[name], view.canvas_to_image, (w, h),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) for name, view in views.items()}
    fraction, _, _ = estimate_roof_parallax(views, roof_bevs, pairs)
    refine, _ = build_refiner(plane_match_samples(pairs, views, labels, bays, (h, w)), views)
    kernel = np.ones((3, 3), np.uint8)
    source_masks = {name: cv2.morphologyEx(appearance(view.image)[0].astype(np.uint8), cv2.MORPH_OPEN,
                                          kernel) for name, view in views.items()}
    anchor_roof = appearance(base)[0]
    confirmed = base.copy()
    single_view = base.copy()
    chosen = []
    for bay_index, bounds in edges:
        x0, y0, x1, y1 = bounds
        region = np.s_[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        grid = np.stack((gx, gy), axis=-1).astype(np.float32)
        inside = safe[region]
        anchor = anchor_roof[region] & inside
        if np.count_nonzero(anchor) < 110:
            anchor = np.zeros_like(anchor)
        candidate, supported = best_source(grid, bay_index, bounds, inside, anchor, views,
                                           source_masks, fraction, refine)
        if candidate is None:
            continue
        image = remap(views[candidate.name].image, candidate.source, cv2.INTER_LINEAR)
        # Fade only the boundary of the original footprint, identically in the two variants.
        distance = cv2.distanceTransform(candidate.patch.astype(np.uint8), cv2.DIST_L2, 5)
        alpha = np.clip(distance/1.2, 0, 1)
        paste_patch(base, single_view, region, image, candidate.patch, alpha)
        paste_patch(base, confirmed, region, image, supported, alpha)
        chosen.append({'bounds_xyxy': list(bounds), 'camera': candidate.name, 'sena_refined': candidate.refined,
                       'roof_fraction': candidate.fraction, 'eligible_pixels': int(candidate.patch.sum()),
                       'pixels_supported_by_another_view': int(supported.sum())})
    return confirmed, single_view, chosen


def score(base, output, target, edge_rows, safe, appearance, reference_roof):
    ref = reference_roof(target, appearance)
    before = appearance(base)[0]
    after = appearance(output)[0]
    delta = np.any(output != base, axis=2)
    if np.any(delta & ~safe):
        raise ValueError('An edit touched the protected bay border, marking, or road')
    additions = after & ~before & safe
    return {'intersection': int((after & ref & edge_rows).sum()),
            'union': int(((after | ref) & edge_rows).sum()),
            'reference_roof_pixels': int((ref & edge_rows).sum()),
            'recovered_roof_pixels': int((additions & ref).sum()),
            'added_roof_pixels_outside_reference': int((additions & ~ref).sum()),
            'lost_reference_roof_pixels': int((ref & before & ~after & safe).sum()),
            'changed_pixels': int(delta.sum()), 'protected_pixels_changed': int((delta & ~safe).sum())}


def comparison(path, example):
    labels = ('目前融合', '同候選要求另一視角確認', '每格選最佳單視角', 'Blender 俯視參考')
    canvas = Image.new('RGB', (1940, 902), '#eff4f8')
    draw = ImageDraw.Draw(canvas)
    font = 'C:/Windows/Fonts/msjhbd.ttc'
    title = ImageFont.truetype(font, 29)
    label = ImageFont.truetype(font, 21)
    ink = '#172F45'
    draw.text((26, 24), 'Scene 3　上下兩排車格 · 相機來源比較', font=title, fill=ink)
    for col, text in enumerate(('最上方 140 px', '最下方 140 px')):
        draw.text((26+col*956, 80), text, font=label, fill=ink)
    for row, (caption, image) in enumerate(zip(labels, example)):
        top = 120 + row*191
        draw.text((26, top), caption, font=label, fill=ink)
        for col, crop in enumerate((image[:BAND], image[-BAND:])):
            canvas.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), (26+col*956, top+32))
    canvas.save(path, optimize=True)


def run(source, base_dir, out):
    sys.path[:0] = [str(source), str(WORK.parent / 'rgb-vehicle-fusion-work'), str(WORK / 'xfeat'),
                   str(EXPERIMENT)]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance, fixed_white_paint, segment
    from view_supervision import reference_roof

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    scenes = range(1, 6)
    frames = [{name: geometry.read_rgb(source / f'inputs/scene{number}/Parking_Cam_{name}.png')
               for name in geometry.VIEWS} for number in scenes]
    ground = geometry.read_rgb(source / 'results/scene1/ground.png')
    cameras = calibrate(geometry, frames, ground)
    bays = parking_bays()
    h, w = ground.shape[:2]
    edges = [(i, bay) for i, bay in enumerate(bays) if bay[1] < BAND or bay[3] > h-BAND]
    safe = lot_interior((h, w), [bay for _, bay in edges]) & ~marking_corridors((h, w), bays)
    edge_rows = np.zeros((h, w), dtype=bool)
    edge_rows[5:BAND, 5:-5] = True
    edge_rows[-BAND:-5, 5:-5] = True
    model = XFeat(weights=str(WORK / 'xfeat/weights/xfeat.pt'), top_k=3500, detection_threshold=.025)
    paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in geometry.VIEWS}
    method_names = ['current', 'same_donor_with_confirmation', 'best_single_view']
    results = []
    for number, frame in zip(scenes, frames):
        name = f'scene{number}.png'
        base = geometry.read_rgb(base_dir / name)
        views = {tag: make_view(image, cameras[tag], model, base.shape[:2]) for tag, image in frame.items()}
        pairs = matched_pairs(views)
        labels = {tag: segment(image, paint[tag]) for tag, image in frame.items()}
        confirmed, single, cameras_used = reconstruct(base, views, labels, pairs, bays, edges, safe, appearance)
        geometry.write_png(out / 'with-confirmation' / name, confirmed)
        geometry.write_png(out / 'single-view' / name, single)

        # Load the Blender reference only after the output files are generated.
        with np.load(EXPERIMENT / 'data' / f'L3-{number:03d}.npz') as data:
            target = data['target']
        variants = dict(zip(method_names, (base, confirmed, single)))
        stats = {key: score(base, image, target, edge_rows, safe, appearance, reference_roof)
                 for key, image in variants.items()}
        results.append({'scene': number, 'selected_bays': cameras_used, 'metrics': stats})
        print(f'Scene {number}: {len(cameras_used)} bays, '
              f'{stats["best_single_view"]["recovered_roof_pixels"]} correct additions, '
              f'{stats["best_single_view"]["added_roof_pixels_outside_reference"]} outside roof', flush=True)
        if number == 3:
            comparison(out / 'scene3-edge-comparison.png', (base, confirmed, single, target))

    totals = {}
    for key in method_names:
        s = [row['metrics'][key] for row in results]
        totals[key] = {field: sum(row[field] for row in s) for field in s[0]}
        tally = totals[key]
        tally['roof_iou'] = tally['intersection'] / tally['union']
        tally['roof_recall'] = tally['intersection'] / tally['reference_roof_pixels']
    report = {'edge_rows': BAND, 'editable_bays_per_scene': len(edges), 'pooled_metrics': totals, 'scenes': results}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=EXPERIMENT / 'run-05-view-supervision/fine-tuned')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.base.resolve(), args.out.resolve())
