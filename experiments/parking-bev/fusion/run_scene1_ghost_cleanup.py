"""Remove old Scene 1 vehicle projections using observed road pixels."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch


def make_mask_rcnn():
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    checkpoint = Path(torch.hub.get_dir())/"checkpoints"/Path(weights.url).name
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected the cached Mask R-CNN weights at {checkpoint}")
    model = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=.065,
                                    box_detections_per_img=120, min_size=800,
                                    max_size=1350).eval().to(device)
    return model, device


def vehicle_masks(frames, segment_images, segment, fixed_white_paint, *, model_device=None, paint=None):
    names = tuple(frames[0])
    if paint is None:
        paint = {name: fixed_white_paint([frame[name] for frame in frames]) for name in names}
    model, device = make_mask_rcnn() if model_device is None else model_device
    masks = []
    for index, frame in enumerate(frames, 1):
        detections = segment_images(frame, model, device, torch)
        scene_masks = {}
        for name, image in frame.items():
            # Supplement COCO masks on the existing toy-car renders. This
            # branch uses only camera RGB and is specific to these scenes.
            mask = segment(image, paint[name]).vehicle.copy()
            for vehicle in detections[name]:
                if vehicle.score >= .115:
                    x, y, x1, y1 = vehicle.bounds
                    mask[y:y1, x:x1] |= vehicle.mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            scene_masks[name] = cv2.dilate(mask, kernel)
        masks.append(scene_masks)
        print(f"Scene {index}: RGB occlusion masks ready", flush=True)
    return masks


def rectify_all(frames, masks, views):
    from run_sena_bev import project

    height, width = next(iter(views.values())).quality.shape
    y, x = np.indices((height, width), dtype=np.float32)
    grid = np.stack((x, y), axis=-1)
    rgb, occlusion = [], []
    for name, view in views.items():
        source = project(grid, view.canvas_to_image).astype(np.float32)
        rgb.append([cv2.remap(frame[name], source, None, cv2.INTER_LINEAR) for frame in frames])
        occlusion.append([cv2.remap(frame[name], source, None, cv2.INTER_NEAREST) > 0
                          for frame in masks])
    return np.asarray(rgb), np.asarray(occlusion)


def choose_donors(colors, smooth_colors, clean, quality, owners):
    """Select observed RGB using view agreement, with past frames as fallback."""
    cameras, frames, samples = clean.shape
    current = smooth_colors[:, 0].astype(np.int16)
    now = clean[:, 0]
    score = np.full((cameras, samples), -np.inf, dtype=np.float32)
    indices = np.arange(samples)
    for i in range(cameras):
        delta = np.mean(np.abs(current-current[i]), axis=-1)
        agreement = np.sum((delta <= 11.) & now, axis=0)
        eligible = now[i] & (owners != i) & (agreement >= 2)
        reliability = agreement*.88+np.log1p(quality[i])*.40
        score[i] = np.where(eligible, reliability, -np.inf)
    selected_camera = score.argmax(axis=0)
    use_now = np.isfinite(score[selected_camera, indices])
    replacement = colors[selected_camera, 0, indices].copy()

    # Stationary rig. Require at least one validating observation from another
    # camera, or corroboration in two additional snapshots of this camera.
    remaining = np.flatnonzero(~use_now)
    used_history = np.zeros(samples, bool)
    if len(remaining):
        historical_score = np.full(len(remaining), -np.inf, dtype=np.float32)
        past_color = smooth_colors[:, :, remaining].astype(np.int16)
        past_clean = clean[:, :, remaining]
        for i in range(cameras):
            for f in range(1, frames):
                delta = np.mean(np.abs(past_color-past_color[i, f]), axis=-1)
                agrees = (delta <= 10.) & past_clean
                independent = np.sum(np.any(agrees, axis=1), axis=0)-agrees[i].any(axis=0)
                repeats = agrees[i, 1:].sum(axis=0)
                eligible = past_clean[i, f] & ((independent >= 1) | (repeats >= 3))
                value = (1.08*np.minimum(independent, 4)+.38*np.minimum(repeats, 3)
                         +.43*np.log1p(quality[i, remaining])-.008*f)
                select = eligible & (value > historical_score)
                historical_score[select] = value[select]
                replacement[remaining[select]] = colors[i, f, remaining[select]]
        used_history[remaining] = np.isfinite(historical_score)
    return replacement, use_now, used_history


def clean_ghosts(prior, frames, masks, views, bays):
    rgb, occlusion = rectify_all(frames, masks, views)
    quality = np.asarray([view.quality for view in views.values()])
    owners = quality.argmax(axis=0)
    y, x = np.indices(owners.shape)
    homography = rgb[owners, 0, y, x].copy()
    homography[quality.max(axis=0) <= 0] = 0
    protected = np.zeros(owners.shape, bool)
    for left, top, right, bottom in bays:
        protected[top+3:bottom-3, left+3:right-3] = True
    sena_changes = np.any(prior != homography, axis=-1)
    if np.any(sena_changes & ~protected):
        raise ValueError("Saved Scene 1 differs from the reconstructed Homography outside SENA bays")
    protected |= sena_changes

    margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates = np.asarray([cv2.dilate(mask[0].astype(np.uint8), margin) > 0 for mask in occlusion])
    contamination = candidates[owners, y, x] & ~protected & (quality.max(axis=0) > 0)
    # Exclude the outer one-pixel render border, which has no stable road sample.
    contamination[[0, -1], :] = False
    contamination[:, [0, -1]] = False
    yy, xx = np.where(contamination)
    colors = rgb[:, :, yy, xx]
    smooth = np.asarray([[cv2.GaussianBlur(image, (0, 0), .75)[yy, xx] for image in camera]
                         for camera in rgb])
    clean = (~occlusion[:, :, yy, xx]) & (quality[:, yy, xx][:, None] > .018)
    replacement, current, historical = choose_donors(colors, smooth, clean, quality[:, yy, xx], owners[yy, xx])
    before = prior[yy, xx]
    difference = np.mean(np.abs(replacement.astype(np.int16)-before), axis=1)
    selected = (current | historical) & (difference >= 4)
    result = prior.copy()
    result[yy[selected], xx[selected]] = replacement[selected]
    changed = np.any(result != prior, axis=-1)
    if np.any(changed & (~contamination | protected)):
        raise ValueError("Ghost cleanup changed protected SENA or unflagged pixels")
    stats = {
        "old_foreground_candidate_pixels_outside_bay_interiors": int(contamination.sum()),
        "changed_pixels": int(changed.sum()),
        "changed_sena_bay_interior_pixels": int(np.count_nonzero(changed & protected)),
        "changed_outside_projected_foreground": int(np.count_nonzero(changed & ~contamination)),
        "replaced_from_scene1_another_camera": int(np.count_nonzero(selected & current)),
        "replaced_from_other_snapshots": int(np.count_nonzero(selected & historical)),
        "candidate_pixels_without_validated_donor": int(np.count_nonzero(~(current | historical))),
        "candidate_pixels_with_near_identical_donor": int(np.count_nonzero((current | historical) & ~selected)),
    }
    return result, contamination, stats


def white_pixels(image):
    return (image.min(axis=2) >= 145) & (np.ptp(image, axis=2) < 24)


def evaluate(source, geometry, prior, result, contamination):
    from evaluate import aligned_reference
    from segmentation import fixed_white_paint, segment

    metadata = json.loads((source/"results/geometry.json").read_text("utf-8"))
    ground = geometry.Ground(**metadata["ground"])
    size = tuple(metadata["canvas"])
    references = []
    for i in range(1, 6):
        rgb = geometry.read_rgb(source/f"reference/scene{i}-top.png")
        camera = json.loads((source/f"reference/scene{i}-top-camera.json").read_text("utf-8"))
        references.append(aligned_reference(rgb, camera, ground, size))
    top = references[0]
    paint = fixed_white_paint(references)
    expected_vehicle = segment(top, paint).vehicle
    exclusion = cv2.dilate(expected_vehicle, np.ones((13, 13), np.uint8)) > 0
    valid = np.zeros(top.shape[:2], bool)
    valid[5:-5, 5:-5] = True
    verify = contamination & ~exclusion & valid
    if not verify.any():
        raise ValueError("The clean-ground evaluation region is empty")
    neighborhood = cv2.dilate(contamination.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    paint_zone = neighborhood & ~exclusion & valid
    road_paint = white_pixels(top) & paint_zone
    tolerance = np.ones((5, 5), np.uint8)
    y = np.arange(top.shape[0])[:, None]
    regions = {
        "all_flagged_ground": verify,
        "north_and_south_rows": verify & ((y < 140) | (y >= 1045))
    }
    summary = {}
    for name, image in (("sena_before", prior), ("sena_cleaned", result)):
        error = np.mean(np.abs(image.astype(np.float32)-top), axis=-1)
        detected = cv2.dilate(white_pixels(image).astype(np.uint8), tolerance) > 0
        summary[name] = {
            "ground_error": {
                area: {"pixels": int(region.sum()),
                       "rgb_mae": float(error[region].mean()),
                       "pixels_rgb_mae_over_25": int(np.count_nonzero(region & (error > 25)))}
                for area, region in regions.items() if region.any()
            },
            "visible_marking_recall_within_2px": float(np.mean(detected[road_paint])) if road_paint.any() else None
        }
    return top, summary, int(road_paint.sum())


def make_comparison(path, prior, result, top):
    bg = "#f4f6f8"
    canvas = Image.new("RGB", (1560, 1060), bg)
    draw = ImageDraw.Draw(canvas)
    font_file = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"/"msjhbd.ttc"
    title = ImageFont.truetype(str(font_file), 35)
    caption = ImageFont.truetype(str(font_file), 25)
    draw.text((32, 24), "Scene 1　舊車影清理對照", font=title, fill="#1f2c3a")
    for column, (label, array) in enumerate(zip(("原 SENA", "清理舊車影後", "Blender 正上方參考"), (prior, result, top))):
        x = 32+column*510
        draw.text((x, 84), label, font=caption, fill="#273e54")
        image = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
        whole = image.copy()
        whole.thumbnail((480, 575), Image.Resampling.LANCZOS)
        canvas.paste(whole, (x+(480-whole.width)//2, 122))
        for y, crop in ((750, (52, 0, 532, 114)), (904, (52, 1067, 532, 1181))):
            crop_image = image.crop(crop)
            canvas.paste(crop_image, (x, y))
    draw.text((32, 712), "左上車格放大", font=caption, fill="#273e54")
    draw.text((32, 865), "左下車格放大", font=caption, fill="#273e54")
    canvas.save(path)


def run(source, output):
    directory = Path(__file__).resolve().parent
    sys.path[:0] = [str(source), str(directory.parent/"rgb-vehicle-fusion-work"), str(directory/"xfeat")]
    import geometry
    from modules.xfeat import XFeat
    from run_rgb_vehicle_fusion import calibrate, parking_bays, segment_images
    from run_sena_bev import make_view
    from segmentation import fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    torch.set_num_threads(3)
    frames = [{name: geometry.read_rgb(source/f"inputs/scene{i}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for i in range(1, 6)]
    previous_map = geometry.read_rgb(source/"results/scene1/ground.png")
    cameras = calibrate(geometry, frames, previous_map)
    model = XFeat(weights=str(directory/"xfeat/weights/xfeat.pt"), top_k=3500, detection_threshold=.025)
    views = {name: make_view(image, cameras[name], model, previous_map.shape[:2])
             for name, image in frames[0].items()}
    del model
    previous = geometry.read_rgb(directory/"results/scene1.png")
    masks = vehicle_masks(frames, segment_images, segment, fixed_white_paint)
    cleaned, region, report = clean_ghosts(previous, frames, masks, views, parking_bays())
    top, evaluation, marking_pixels = evaluate(source, geometry, previous, cleaned, region)
    report.update({
        "reconstruction_input": "Scene 1 RGB and same fixed-camera RGB from Scenes 2–5; the previous SENA image is held fixed except for projected foreground candidates outside bay interiors.",
        "segmentation": "Mask R-CNN augmented by the existing synthetic RGB vehicle masks.",
        "evaluation_definition": "Blender top RGB is evaluation only. Strong errors are pixels with mean absolute RGB difference greater than 25 on flagged ground outside dilated vehicle references; they are a proxy for ghosts. Marking recall uses color-estimated paint near edited areas.",
        "reference_marking_pixels": marking_pixels,
        "overhead_evaluation": evaluation,
    })
    output.mkdir(parents=True, exist_ok=True)
    geometry.write_png(output/"scene1-cleaned.png", cleaned)
    make_comparison(output/"scene1-comparison.png", previous, cleaned, top)
    (output/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())

