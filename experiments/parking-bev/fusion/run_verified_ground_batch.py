"""Apply the validated Scene 3 ground-repair method to Scene 1 through 5."""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from run_full_canvas_sena import evaluate
from run_multiplane_sena import lot_interior
from run_scene1_ghost_cleanup import rectify_all, vehicle_masks
from run_scene3_markings_roofs import marking_corridors
from run_scene3_verified_ground import SCENE, clean_plate, edge_evaluation, plan_vehicle_surfaces
from run_sena_bev import make_view, pair_matches


def matched_pairs(views):
    pairs = []
    for a, b in combinations(views, 2):
        if np.linalg.norm(views[a].center-views[b].center) <= 1150:
            pair = pair_matches((a, b), views)
            if pair is not None:
                pairs.append(pair)
    if not pairs:
        raise ValueError("No cross-camera matches were found")
    return pairs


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
    map_canvas = geometry.read_rgb(source/"results/scene1/ground.png")
    shape = map_canvas.shape[:2]
    cameras = calibrate(geometry, frames, map_canvas)
    bays = parking_bays()
    allowed = lot_interior(shape, bays)
    corridors = marking_corridors(shape, bays)
    experiment = work/"multiplane-test"
    model = XFeat(weights=str(work/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)

    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    candidates = {}
    # Run the validated scene first to reproduce the original feature and
    # segmentation processing order before using the same rig for other scenes.
    order = (SCENE, *(i for i in range(len(frames)) if i != SCENE))
    for index in order:
        scene = index+1
        filename = f"scene{scene}.png"
        baseline = geometry.read_rgb(experiment/"multiplane-sena"/filename)
        plane_only = geometry.read_rgb(experiment/"multiplane"/filename)
        original_sena = np.any(baseline != plane_only, axis=2)
        if np.any(original_sena & ~allowed):
            raise ValueError(f"Scene {scene} SENA baseline goes outside the permitted bay area")
        views = {name: make_view(image, cameras[name], model, shape)
                 for name, image in frames[index].items()}
        pairs = matched_pairs(views)
        if index == SCENE:
            paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in geometry.VIEWS}
        semantic = {name: segment(image, paint[name]) for name, image in frames[index].items()}
        aligned, exterior, _, surfaces, _ = plan_vehicle_surfaces(
            baseline, views, pairs, semantic, bays, allowed)
        if index == SCENE:
            occlusion_masks = vehicle_masks(frames, segment_images, segment, fixed_white_paint)
            archive, occlusion = rectify_all(frames, occlusion_masks, views)
            quality = np.stack([view.quality for view in views.values()])
        repaired, candidate, _, observed_markings, stats = clean_plate(
            baseline, archive, occlusion, quality, allowed, aligned | original_sena,
            exterior, corridors, bays, scene_index=index)

        changes = np.any(repaired != baseline, axis=2)
        if np.any(changes & (observed_markings | aligned | original_sena)) or not np.any(changes):
            raise ValueError(f"Scene {scene} failed the pixel protection check")
        if index == SCENE:
            reference = geometry.read_rgb(work/"scene3-verified-ground"/"02-verified-ground.png")
            if not np.array_equal(repaired, reference):
                differences = int(np.count_nonzero(np.any(repaired != reference, axis=2)))
                raise ValueError(f"Batch Scene 3 differs from the validated Scene 3 in {differences} pixels")
        geometry.write_png(out/filename, repaired)
        stats.update({"protected_sena_pixels": int(original_sena.sum()),
                      "protected_vehicle_surface_pixels": int(aligned.sum()),
                      "vehicle_surface_bays": len(surfaces),
                      "protected_pixel_changes": 0})
        if index == SCENE:
            stats["reproduced_existing_scene3_pixel_for_pixel"] = True
        variants = {"multiplane_sena": baseline, "verified_ground": repaired}
        rows[index] = (scene, variants, {"scene": scene, "ground_repair": stats})
        candidates[index] = candidate
        print(f"Scene {scene}: {stats['pixels_changed']:,} pixels repaired, "
              f"{stats['pixels_changed_outside_bays']:,} outside bay interiors", flush=True)

    ordered = [rows[i] for i in range(len(frames))]
    evaluate(source, geometry, ordered, bays)
    for index, (_, variants, stat) in enumerate(ordered):
        stat["outside_bay_ghost_proxy"] = edge_evaluation(
            source, geometry, variants, candidates[index], allowed, scene_index=index)
    template = ordered[0][2]["reference_metrics"]
    average = {variant: {key: float(np.mean([row["reference_metrics"][variant][key]
                                           for _, _, row in ordered]))
                        for key in values} for variant, values in template.items()}
    report = {
        "method": "Multi-plane plus existing bay-only SENA, followed by verified ground repair. The scene's three-dimensional-looking surfaces, current SENA pixels and observed markings are protected. Every changed ground pixel uses observed RGB. Ground consensus for each scene is built from the four other snapshots of the same camera rig.",
        "evaluation": "Blender Top is used only after reconstruction. Vehicle and parking-line scores use RGB-derived reference masks. The outside-bay ghost proxy covers flagged ground excluding the reference vehicle region.",
        "mean": average,
        "scenes": [row for _, _, row in ordered],
    }
    (out/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(average, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

