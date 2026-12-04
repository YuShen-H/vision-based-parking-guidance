"""Compare a single RGB vehicle patch per bay, with and without SENA correction."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_edge_view_selection import BAND, EXPERIMENT, WORK, source_points
from run_multiplane_sena import lot_interior
from run_scene3_markings_roofs import estimate_roof_parallax, marking_corridors, remap
from run_sena_bev import bilinear, local_deformation, make_view, organize_matches, project
from run_verified_ground_batch import matched_pairs


@dataclass
class Patch:
    camera: str
    fraction: float
    score: float
    pixels: np.ndarray
    mask: np.ndarray
    ends: tuple


def observe(view, semantic, grid, fraction, safe, offset=None):
    source, margin, quality = source_points(grid, view, fraction, offset)
    valid = (margin >= 1) & (quality > 0)
    roof = (remap(semantic.roof, source, cv2.INTER_NEAREST) > 0) & valid
    body = (remap(semantic.vehicle, source, cv2.INTER_NEAREST) > 0) & valid
    connected = cv2.morphologyEx((roof | body).astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((3, 3), np.uint8)) > 0
    count, components, sizes, _ = cv2.connectedComponentsWithStats(connected.astype(np.uint8))
    middle = (np.asarray(safe.shape[::-1])-1)/2
    best = None
    for label in range(1, count):
        if sizes[label, cv2.CC_STAT_AREA] < 250:
            continue
        outer = components == label
        inside = outer & safe
        cap = roof & inside
        if cap.sum() < 40 or inside.sum() < 250 or inside.sum() < .57*outer.sum():
            continue
        y, x = np.nonzero(cap)
        if abs(x.mean()-middle[0]) > 12 or abs(y.mean()-middle[1]) > 28:
            continue
        yy = np.arange(safe.shape[0])[:, None]
        shell = inside & body & ~roof
        end_top = int((shell & (yy < np.percentile(y, 15))).sum())
        end_bottom = int((shell & (yy > np.percentile(y, 85))).sum())
        # Both ends earn independent credit. Capping the larger end keeps a
        # stretched bonnet from outscoring a source that shows the entire car.
        front, rear = min(end_top, 260), min(end_bottom, 260)
        good_margin = min(float(np.percentile(margin[inside], 15)), 60.)
        q = float(np.median(quality[inside]))
        displacement = abs(x.mean()-middle[0]) + .35*abs(y.mean()-middle[1])
        score = (.027*min(int(cap.sum()), 720) + .060*(front+rear) + .12*min(front,rear)
                 + .026*good_margin + 4*np.log1p(q) - 1.05*displacement
                 - .045*np.count_nonzero(outer & ~safe))
        if best is None or score > best[0]:
            best = score, inside, (end_top, end_bottom)
    if best is None:
        return None
    score, mask, ends = best
    return score, remap(view.image, source, cv2.INTER_LINEAR), mask, ends


def choose_source(views, labels, grid, safe, roof_fraction):
    best = None
    # A single intermediate plane carries the whole observed vehicle texture.
    for amount in (.60, .76, .92, 1.06):
        fraction = roof_fraction*amount
        for name, view in views.items():
            data = observe(view, labels[name], grid, fraction, safe)
            if data is None:
                continue
            score, rgb, mask, ends = data
            score -= 5*abs(amount-.80)
            if best is None or score > best.score:
                best = Patch(name, fraction, score, rgb, mask, ends)
    return best


def residual_entries(items, view, semantic, fraction):
    result = []
    for anchor, delta, confidence, other in items:
        raw = project((anchor+delta)[None], view.canvas_to_image)[0]
        if not np.isfinite(raw).all():
            continue
        x, y = np.rint(raw).astype(int)
        h, w = semantic.vehicle.shape
        residual = delta-(anchor-view.center)*fraction
        if 0 <= x < w and 0 <= y < h and semantic.vehicle[y, x] and np.linalg.norm(residual) <= 16:
            result.append((anchor, residual, confidence, other))
    return result


def refine_source(donor, box, grid, safe, view, semantic, samples, heldout):
    data = residual_entries(samples, view, semantic, donor.fraction)
    field = local_deformation(data, box, minimum_offset=.8)
    if field is None:
        return donor, None
    flow = field.grid
    length = np.linalg.norm(flow, axis=2)
    flow = flow * np.minimum(1., 8/np.maximum(length, 1e-4))[..., None]
    dy, dx = np.gradient(flow, axis=(0, 1))
    if np.min((1+dx[..., 0])*(1+dy[..., 1])-dx[..., 1]*dy[..., 0]) < .60:
        return donor, None
    verification = residual_entries(heldout, view, semantic, donor.fraction)
    validation = None
    if verification:
        anchor = np.asarray([p[0] for p in verification])
        residual = np.asarray([p[1] for p in verification])
        old = float(np.mean(np.linalg.norm(residual, axis=1)))
        moved = bilinear(flow, anchor-np.array(box[:2]))
        new = float(np.mean(np.linalg.norm(residual-moved, axis=1)))
        if new > old-.25:
            return donor, None
        validation = [old, new]
    elif field.pairs < 2 or field.count < 5:
        return donor, None
    observed = observe(view, semantic, grid, donor.fraction, safe, flow)
    if observed is None:
        return donor, None
    value, pixels, mask, ends = observed
    if (mask.sum() < .90*donor.mask.sum() or value < donor.score-6
            or any(b < .80*a-18 for a,b in zip(donor.ends, ends))):
        return donor, None
    picked = Patch(donor.camera, donor.fraction, value, pixels, mask, ends)
    return picked, {'fit_matches': field.count, 'fit_camera_pairs': field.pairs,
                    'median_shift_px': float(np.median(np.linalg.norm(flow[mask], axis=1))),
                    'heldout_residual_px_before_after': validation}


def paste(destination, region, patch):
    area = destination[region]
    distance = cv2.distanceTransform(patch.mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.minimum(distance[patch.mask, None]/1.30, 1.)
    area[patch.mask] = np.rint(patch.pixels[patch.mask]*alpha + area[patch.mask]*(1-alpha)).astype(np.uint8)


def reconstruct(base, views, labels, pairs, bays, permitted, *, roof_parallax_fallback=None,
                apply_sena=True):
    h, w = base.shape[:2]
    roof_on_ground = {name: cv2.warpPerspective(labels[name].roof, view.canvas_to_image, (w, h),
                      flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) for name, view in views.items()}
    fraction, _, _ = estimate_roof_parallax(views, roof_on_ground, pairs, fallback=roof_parallax_fallback)
    samples, withheld, _ = organize_matches(pairs, bays)
    unadjusted, adjusted = base.copy(), base.copy()
    records = {}
    for i, item in enumerate(bays):
        left, top, right, bottom = item
        pad = 7
        box = (left-pad, top-pad, right+pad, bottom+pad)
        x0,y0,x1,y1 = box
        region = np.s_[y0:y1, x0:x1]
        y, x = np.mgrid[y0:y1, x0:x1]
        grid = np.stack((x,y), axis=-1).astype(np.float32)
        safe = (permitted[region] & (x >= left) & (x < right) & (y >= top) & (y < bottom))
        donor = choose_source(views, labels, grid, safe, fraction)
        if donor is None:
            continue
        name = donor.camera
        refined, changes = donor, None
        if apply_sena:
            refined, changes = refine_source(donor, box, grid, safe, views[name], labels[name],
                                             samples[name,i], withheld[name,i])
        paste(unadjusted, region, donor)
        paste(adjusted, region, refined)
        records[i] = {'bay_bounds': list(item), 'camera': name, 'visible_end_pixels': list(donor.ends),
                      'source_footprint_pixels': int(donor.mask.sum()), 'sena': changes}
    for output in (unadjusted, adjusted):
        if np.any(np.any(output != base, axis=2) & ~permitted):
            raise ValueError('An edit modified a protected pixel')
    return unadjusted, adjusted, records


def evaluate(base, variants, truth, bays, permitted, records, appearance):
    masks = {name: appearance(pixels) for name, pixels in variants.items()}
    _, base_parts = appearance(base)
    reference_roof = truth.roof > 0
    reference_shell = (truth.parts > 0) & ~reference_roof[..., None]
    output = []
    for i, (x0,y0,x1,y1) in enumerate(bays):
        region = np.s_[y0:y1,x0:x1]
        roof = reference_roof[region] & permitted[region]
        edge = y0 < BAND or y1 > base.shape[0]-BAND
        visible = roof.sum() >= 140
        data = {'bay': i+1, 'edge_row': edge, 'reference_car': bool(visible),
                'source': records.get(i), 'variants': {}}
        if visible:
            yy = np.arange(y1-y0)[:,None,None]
            ry, _ = np.where(roof)
            shell = reference_shell[region] & permitted[region][...,None]
            head = shell & (yy < np.percentile(ry, 10))
            tail = shell & (yy > np.percentile(ry, 90))
            eligible = head.sum() >= 75 and tail.sum() >= 75
            data['eligible_for_end_pair'] = bool(eligible)
            for name, (seen_roof, seen_parts) in masks.items():
                a, b = int(head.sum()), int(tail.sum())
                ha = int((seen_parts[region] & head).sum())
                ta = int((seen_parts[region] & tail).sum())
                data['variants'][name] = {'first_end': [ha,a], 'second_end': [ta,b],
                    'both_ends_at_least_35_percent': bool(eligible and ha/a >= .35 and ta/b >= .35),
                    'roof': [int((seen_roof[region] & roof).sum()), int(roof.sum())]}
        else:
            data['eligible_for_end_pair'] = False
            for name, (seen_roof, seen_parts) in masks.items():
                new_car_color = ((seen_parts[region] & ~base_parts[region]).any(axis=-1)
                                 | (seen_roof[region] & ~masks['verified_base'][0][region]))
                data['variants'][name] = {'new_vehicle_color_in_empty_bay': int((new_car_color & permitted[region]).sum())}
        output.append(data)
    return output


def summarize(records, names):
    occupied = [entry for entry in records if entry['reference_car']]
    valid = [entry for entry in occupied if entry['eligible_for_end_pair']]
    selected = [entry['source'] for entry in occupied if entry['source'] is not None]
    table = {'reference_car_bays': len(occupied), 'cars_with_reference_at_both_ends': len(valid),
             'reference_car_bays_with_donor': len(selected),
             'donors_with_at_least_60_source_pixels_at_each_end': sum(min(x['visible_end_pixels']) >= 60 for x in selected),
             'reference_car_bays_with_accepted_sena': sum(x['sena'] is not None for x in selected),
             'metrics': {}}
    for name in names:
        scores = [entry['variants'][name] for entry in valid]
        roof = np.sum([entry['variants'][name]['roof'] for entry in occupied], axis=0)
        heads = np.sum([s['first_end'] for s in scores], axis=0)
        tails = np.sum([s['second_end'] for s in scores], axis=0)
        table['metrics'][name] = {'both_end_coverage_count': sum(s['both_ends_at_least_35_percent'] for s in scores),
            'roof_recall': float(roof[0]/roof[1]), 'first_end_recall': float(heads[0]/heads[1]),
            'second_end_recall': float(tails[0]/tails[1]),
            'new_vehicle_color_in_empty_bays': sum(entry['variants'][name]['new_vehicle_color_in_empty_bay']
                                                   for entry in records if not entry['reference_car'])}
    return table


def comparison(path, views):
    out = Image.new('RGB', (1940, 1100), '#f0f5f9')
    draw = ImageDraw.Draw(out)
    font = 'C:/Windows/Fonts/msjhbd.ttc'
    title, label = ImageFont.truetype(font, 30), ImageFont.truetype(font, 20)
    color = '#19344b'
    draw.text((25, 22), 'Scene 3　單一視角保留車頭、車頂與車尾', font=title, fill=color)
    draw.text((25, 80), '最上方 140 px', font=label, fill=color)
    draw.text((981, 80), '最下方 140 px', font=label, fill=color)
    for i, (caption, image) in enumerate(views):
        y = 119+i*190
        draw.text((25, y), caption, font=label, fill=color)
        for j, strip in enumerate((image[:BAND], image[-BAND:])):
            out.paste(Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)), (25+j*956, y+32))
    out.save(path, optimize=True)


def run(source, out):
    sys.path[:0] = [str(source), str(WORK.parent/'rgb-vehicle-fusion-work'), str(WORK/'xfeat')]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance, fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{tag: geometry.read_rgb(source/f'inputs/scene{n}/Parking_Cam_{tag}.png')
               for tag in geometry.VIEWS} for n in range(1,6)]
    layout = geometry.read_rgb(source/'results/scene1/ground.png')
    cameras = calibrate(geometry, frames, layout)
    bays = parking_bays()
    shape = layout.shape[:2]
    safe = lot_interior(shape, bays) & ~marking_corridors(shape, bays)
    paint = {tag: fixed_white_paint([frame[tag] for frame in frames]) for tag in geometry.VIEWS}
    model = XFeat(weights=str(WORK/'xfeat/weights/xfeat.pt'), top_k=3500, detection_threshold=.025)
    built = []
    for n, images in enumerate(frames, 1):
        name = f'scene{n}.png'
        base = geometry.read_rgb(WORK/'multiplane-sena-verified-ground'/name)
        labels = {tag: segment(rgb, paint[tag]) for tag,rgb in images.items()}
        views = {tag: make_view(rgb, cameras[tag], model, shape) for tag,rgb in images.items()}
        alone, sena, records = reconstruct(base, views, labels, matched_pairs(views), bays, safe)
        geometry.write_png(out/'single-camera'/name, alone)
        geometry.write_png(out/'single-camera-sena'/name, sena)
        built.append((base, alone, sena, records))
        print(f'Scene {n}: {len(records)} vehicle patches, {sum(r["sena"] is not None for r in records.values())} SENA corrections', flush=True)

    targets = []
    for n in range(1,6):
        with np.load(EXPERIMENT/'data'/f'L3-{n:03d}.npz') as data:
            targets.append(data['target'])
    ref_paint = fixed_white_paint(targets)
    scenes = []
    for n, ((base, alone, sena, records), target) in enumerate(zip(built, targets),1):
        name = f'scene{n}.png'
        early = geometry.read_rgb(WORK/'results'/name)
        roof_only = geometry.read_rgb(WORK/'edge-view-selection/single-view'/name)
        variants = {'early_results':early, 'roof_focused':roof_only, 'verified_base':base,
                    'single_camera':alone, 'single_camera_sena':sena}
        cv2.setRNGSeed(30)
        stats = evaluate(base, variants, segment(target, ref_paint), bays, safe, records, appearance)
        scenes.append({'scene':n, 'bays':stats,
                       'protected_pixels_changed':{'single_camera':0, 'single_camera_sena':0},
                       'pixels_changed_by_sena':int(np.any(alone != sena, axis=2).sum())})
        if n == 3:
            comparison(out/'scene3-edge-comparison.png', (('早期 results',early), ('原補頂版',roof_only),
                       ('每格單一視角',alone), ('同來源＋SENA',sena), ('Blender 俯視參考',target)))
    rows = [entry for scene in scenes for entry in scene['bays']]
    summary = {'all': summarize(rows, variants), 'edge_rows': summarize([r for r in rows if r['edge_row']], variants)}
    (out/'metrics.json').write_text(json.dumps({'summary':summary, 'scenes':scenes}, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())
