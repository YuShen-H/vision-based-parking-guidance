"""Fit parked vehicles from fixed-camera RGB views and a painted parking map."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


SCENES = range(1, 6)
MAP_PIXELS_PER_UNIT = 100.0
SLOT_X_EDGES = (117, 159, 200, 242, 284, 325, 367, 409,
                509, 551, 593, 635, 677, 719, 760, 802)
SLOT_Y_EDGES = ((25, 112), (206, 294), (457, 544), (642, 729),
                (895, 982), (1079, 1167))


def road_crossing(image, y, radius_x, radius_y):
    x = image.shape[1] // 2
    region = image[y-radius_y:y+radius_y, x-radius_x:x+radius_x]
    paint = ((region.min(axis=2) >= 155) & (np.ptp(region, axis=2) < 24)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paint)
    groups = np.arange(1, count)[stats[1:, cv2.CC_STAT_AREA] >= 22]
    py, px = np.where(np.isin(labels, groups))
    if len(px) < 100:
        raise ValueError("The center crosswalk could not be located")
    return np.array([(px.min() + px.max()) / 2 + x-radius_x,
                     (py.min() + py.max()) / 2 + y-radius_y])


def map_to_world(pixels, size):
    return (np.asarray(pixels, dtype=float) - (np.asarray(size)-1)/2) * (
        np.array([1., -1.]) / MAP_PIXELS_PER_UNIT)


def grass_edges(image):
    b, g, r = np.moveaxis(image.astype(np.int16), -1, 0)
    grass = ((g-r > 9) & (g-b > 9)).astype(np.uint8) * 255
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(grass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return sorted((c for c in contours if cv2.contourArea(c) > 500),
                  key=cv2.contourArea, reverse=True)[:4]


def solve_outline_homography(lines, size, map_crossing, image_crossing, image_size):
    midpoint = (np.asarray(image_size)-1)/2
    scale = image_size[0]/2
    xmax, ymax = np.asarray(size)-1
    sides = dict(x0=((0, 0), (0, ymax)), x1=((xmax, 0), (xmax, ymax)),
                 y0=((0, ymax), (xmax, ymax)), y1=((0, 0), (xmax, 0)))
    equations = []
    for name, samples in lines.items():
        corners = map_to_world(sides[name], size)
        a, b = (samples[[0, -1]]-midpoint)/scale
        line = np.cross(np.r_[a, 1.], np.r_[b, 1.])
        line /= np.linalg.norm(line[:2])
        for corner in corners:
            equations.append(np.kron(line, np.r_[corner, 1.]))
    x, y = (image_crossing-midpoint)/scale
    point = np.r_[map_to_world(map_crossing, size), 1.]
    equations += [np.kron([1., 0., -x], point), np.kron([0., 1., -y], point)]
    homography = np.linalg.svd(equations, full_matrices=True)[2][-1].reshape(3, 3)
    return homography / homography[2, 2]


def estimate_focal(homography, half_width):
    u, v = homography[:, :2].T
    a = np.array([u[:2] @ v[:2], u[:2] @ u[:2] - v[:2] @ v[:2]])
    b = np.array([-u[2]*v[2], v[2]**2-u[2]**2])
    inverse_squared = (a @ b) / max(a @ a, 1e-12)
    return half_width / np.sqrt(inverse_squared) if inverse_squared > 0 else np.nan


@dataclass(frozen=True)
class Camera:
    matrix: np.ndarray
    rotation: np.ndarray
    offset: np.ndarray
    center: np.ndarray
    error: float

    def project(self, xyz):
        projected = (xyz @ self.rotation.T + self.offset) @ self.matrix.T
        return projected[..., :2] / projected[..., 2:3]


def fit_camera(homography, focal, lines, grass, image, size, map_crossing, image_crossing):
    height, width = image.shape[:2]
    center = (np.array([width, height])-1)/2
    matrix = np.array([[focal, 0., center[0]], [0., focal, center[1]], [0., 0., 1.]])
    p = np.diag([width/2/focal, width/2/focal, 1.]) @ homography
    normalization = np.linalg.norm(p[:, :2], axis=0).mean()
    a, b, offset = (p / normalization).T
    u, _, vh = np.linalg.svd(np.column_stack((a, b, np.cross(a, b))))
    rotation = u @ vh
    initial = np.r_[Rotation.from_matrix(rotation).as_rotvec(), offset]
    xmax, ymax = np.asarray(size)-1
    sides = dict(x0=((0, 0), (0, ymax)), x1=((xmax, 0), (xmax, ymax)),
                 y0=((0, ymax), (xmax, ymax)), y1=((0, 0), (xmax, 0)))
    edges = np.array([np.column_stack((map_to_world(sides[side], size), np.zeros(2)))
                      for side in lines])
    cross = np.r_[map_to_world(map_crossing, size), 0.][None, :]
    feature_pixels = np.concatenate([c[::13, 0, :] for c in grass])
    features = np.column_stack((map_to_world(feature_pixels, size), np.zeros(len(feature_pixels))))
    observed = grass_edges(image)
    edge_bitmap = np.full((height, width), 255, dtype=np.uint8)
    cv2.drawContours(edge_bitmap, observed, -1, 0, 1)
    distance = cv2.distanceTransform(edge_bitmap, cv2.DIST_L2, 5)
    predicted = Camera(matrix, rotation, offset, -rotation.T @ offset, 0).project(features)
    inside = ((predicted > 12) & (predicted < np.array([width-13, height-13]))).all(axis=1)
    features = features[inside]

    def residuals(params):
        r = Rotation.from_rotvec(params[:3]).as_matrix()
        current = Camera(matrix, r, params[3:], -r.T @ params[3:], 0)
        differences = []
        for endpoints, pixels in zip(current.project(edges), lines.values()):
            first, last = endpoints
            direction = (last-first) / np.linalg.norm(last-first)
            differences.extend((pixels-first) @ [-direction[1], direction[0]])
        points = current.project(features)
        feature_dist = map_coordinates(distance, points[:, ::-1].T, order=1, mode="nearest")
        return np.r_[differences, (current.project(cross)[0]-image_crossing)*1.5,
                     feature_dist * .55]

    result = least_squares(residuals, initial, loss="soft_l1", f_scale=2.5,
                           diff_step=2e-4, max_nfev=70)
    r = Rotation.from_rotvec(result.x[:3]).as_matrix()
    t = result.x[3:]
    return Camera(matrix, r, t, -r.T @ t, float(np.sqrt(np.mean(result.fun**2))))


def calibrate(geometry, frames, background):
    size = background.shape[1::-1]
    map_crossing = road_crossing(background, 594, 42, 57)
    grass = grass_edges(background)
    if len(grass) != 4:
        raise ValueError(f"Expected four visible traffic islands, found {len(grass)}")
    records = {}
    for name in geometry.VIEWS:
        images = [scene[name] for scene in frames]
        image = images[0]
        y = 318 if name in ("Left", "Right") else 327 if "_" in name else 322
        crossing = road_crossing(image, y, 76, 25)
        lines = geometry.outline_samples(images, name)
        homography = solve_outline_homography(lines, size, map_crossing, crossing, image.shape[1::-1])
        records[name] = (homography, lines, image, crossing)
    estimates = [estimate_focal(h, image.shape[1]/2) for h, _, image, _ in records.values()]
    usable = [f for f in estimates if np.isfinite(f) and 450 <= f <= 1500]
    if not usable:
        raise ValueError("Could not estimate a common focal length from the road geometry")
    focal = float(np.median(usable))
    print("RGB calibration focal estimates:", [round(v, 1) for v in estimates], "using", round(focal, 1), flush=True)
    cameras = {name: fit_camera(h, focal, lines, grass, image, size, map_crossing, crossing)
               for name, (h, lines, image, crossing) in records.items()}
    for name, camera in cameras.items():
        print(name, "calibration residual", round(camera.error, 2),
              "center", camera.center.round(2).tolist(), flush=True)
        if camera.center[2] <= 0 or camera.error > 14:
            raise ValueError(f"Camera {name} failed road geometry validation")
    return cameras


@dataclass(frozen=True)
class Detection:
    x: int
    y: int
    mask: np.ndarray
    score: float

    @property
    def bounds(self):
        h, w = self.mask.shape
        return self.x, self.y, self.x+w, self.y+h


def intersection(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return x0, y0, x1, y1


def overlap(a, b):
    x0, y0, x1, y1 = intersection(a.bounds, b.bounds)
    if x1 <= x0 or y1 <= y0:
        return 0.
    left = a.mask[y0-a.y:y1-a.y, x0-a.x:x1-a.x]
    right = b.mask[y0-b.y:y1-b.y, x0-b.x:x1-b.x]
    shared = np.count_nonzero(left & right)
    return shared / max(1, np.count_nonzero(a.mask)+np.count_nonzero(b.mask)-shared)


def segment_images(images, model, device, torch):
    detections = {}
    for name, image in images.items():
        h, w = image.shape[:2]
        regions = [(0, 0, w, h), (0, 125, 720, 525), (560, 125, w, 525)]
        candidates = []
        for x, y, x1, y1 in regions:
            rgb = cv2.cvtColor(image[y:y1, x:x1], cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device).float().div_(255)
            with torch.inference_mode():
                result = model([tensor])[0]
                selected = torch.isin(result["labels"], torch.tensor([3, 6, 8], device=device))
                indices = selected.nonzero().flatten().tolist()
                scores = result["scores"][indices].cpu().tolist()
                boxes = result["boxes"][indices].cpu().numpy()
                for i, score, box in zip(indices, scores, boxes):
                    xlo, ylo = np.maximum(np.floor(box[:2]).astype(int)-2, 0)
                    xhi, yhi = np.minimum(np.ceil(box[2:]).astype(int)+2, [x1-x, y1-y])
                    if xhi <= xlo or yhi <= ylo:
                        continue
                    mask = result["masks"][i, 0, ylo:yhi, xlo:xhi].cpu().numpy() >= .43
                    if mask.sum() < 24 or ((x > 0 and xlo < 4) or (x1 < w and xhi > x1-x-4)
                                          or (y > 0 and ylo < 4) or (y1 < h and yhi > y1-y-4)):
                        continue
                    candidates.append(Detection(x+xlo, y+ylo, mask, float(score)))
        unique = []
        for candidate in sorted(candidates, key=lambda d: d.score, reverse=True):
            if not any(overlap(candidate, accepted) > .5 for accepted in unique):
                unique.append(candidate)
        detections[name] = unique
    return detections


VEHICLE_CORNERS = np.array([[-.43, -.5], [.43, -.5], [.5, -.43], [.5, .43],
                            [.43, .5], [-.43, .5], [-.5, .43], [-.5, -.43]])


def vehicle_layers(params):
    x, y, width, length, height, angle = params
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    local = VEHICLE_CORNERS * [width, length]
    body_xy = local @ rotation.T + [x, y]
    roof_xy = (local * [.82, .59]) @ rotation.T + [x, y]
    body = np.column_stack((body_xy, np.full(8, height*.56)))
    roof = np.column_stack((roof_xy, np.full(8, height)))
    wheel = np.column_stack((body_xy*.96 + np.array([x, y])*.04, np.full(8, height*.15)))
    return wheel, body, roof


def silhouette(points, size):
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    x, y = np.maximum(np.floor(hull.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(hull.max(axis=0)).astype(int)+1, size)
    if x1 <= x or y1 <= y:
        return None
    mask = np.zeros((y1-y, x1-x), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull-[x, y]).astype(np.int32), 1)
    return Detection(x, y, mask > 0, 1.)


def match_vehicle(params, views, image_size):
    xyz = np.vstack(vehicle_layers(params))
    matches = {}
    for name, (camera, detections) in views.items():
        predicted = silhouette(camera.project(xyz), image_size)
        if predicted is None:
            continue
        best = max(((overlap(predicted, d) * (.66+.34*np.sqrt(d.score)), index, d)
                    for index, d in detections), key=lambda entry: entry[0], default=(0., 0, None))
        if best[0] > .10:
            matches[name] = best
    scores = sorted((q for q, _, d in matches.values()), reverse=True)
    scores = (scores+[0., 0., 0.])[:3]
    return float(np.dot(scores, [.48, .36, .16])), matches


def parking_bays():
    return [(left, top, right, bottom)
            for top, bottom in SLOT_Y_EDGES
            for left, right in zip(SLOT_X_EDGES, SLOT_X_EDGES[1:]) if right-left < 55]


def fit_vehicles(cameras, detections, image_size, size):
    fitted = []
    for slot in parking_bays():
        left, top, right, bottom = slot
        x, y = map_to_world([(left+right)/2, (top+bottom)/2], size)
        nominal = np.array([x, y, .33, .75, .22, 0.])
        xyz = np.vstack(vehicle_layers(nominal))
        views = {}
        for name, camera in cameras.items():
            projected = camera.project(xyz)
            lower = projected.min(axis=0)
            upper = projected.max(axis=0)
            extra = np.maximum((upper-lower)*.45, 5)
            region = np.r_[lower-extra, upper+extra]
            nearby = []
            for index, detection in enumerate(detections[name]):
                a, b, c, d = intersection(region, detection.bounds)
                if c > a and d > b:
                    nearby.append((index, detection))
            if nearby:
                views[name] = (camera, nearby)
        score, support = match_vehicle(nominal, views, image_size)
        if score < .095:
            continue
        best = (score, nominal, support)
        for shift_x in (-.06, 0., .06):
            for shift_y in (-.10, 0., .10):
                for height in (.18, .23):
                    trial = nominal + [shift_x, shift_y, 0., 0., height-nominal[4], 0.]
                    value, matches = match_vehicle(trial, views, image_size)
                    if value > best[0]:
                        best = (value, trial, matches)
        for index, delta in ((0, .028), (1, .045), (2, .045), (3, .085), (4, .028), (5, .10)):
            previous = best[1]
            for direction in (-1, 1):
                trial = previous.copy()
                trial[index] += direction*delta
                value, matches = match_vehicle(trial, views, image_size)
                if value > best[0]:
                    best = (value, trial, matches)
        fitted.append((*best, slot))
    accepted, low_confidence = [], []
    used = set()
    for score, params, matches, slot in sorted(fitted, key=lambda fit: fit[0], reverse=True):
        support = {name: match for name, match in matches.items()
                   if match[0] >= .23 and (name, match[1]) not in used}
        if len(support) < 2 or score < .29:
            if support and score >= .15:
                low_confidence.append({"bay_bounds_xyxy": slot, "supporting_views": list(support)})
            continue
        accepted.append((params, support, slot))
        used.update((name, match[1]) for name, match in support.items())
    return accepted, low_confidence


def composite(image, images, cameras, fits):
    fused = image.copy()
    size = fused.shape[1::-1]
    coverage = np.zeros(fused.shape[:2], dtype=bool)
    map_center = (np.asarray(size)-1)/2
    for params, support, slot in fits:
        _, body, roof = vehicle_layers(params)
        body_map = body[:, :2]*[MAP_PIXELS_PER_UNIT, -MAP_PIXELS_PER_UNIT]+map_center
        roof_map = roof[:, :2]*[MAP_PIXELS_PER_UNIT, -MAP_PIXELS_PER_UNIT]+map_center
        body_mask = silhouette(body_map, size)
        if body_mask is None:
            continue
        x, y, x1, y1 = body_mask.bounds
        roof_mask = np.zeros(body_mask.mask.shape, dtype=np.uint8)
        cv2.fillConvexPoly(roof_mask, np.rint(roof_map-[x, y]).astype(np.int32), 1)
        py, px = np.where(body_mask.mask)
        is_roof = roof_mask[py, px] > 0
        xy = map_to_world(np.column_stack((x+px, y+py)), size)
        z = np.where(is_roof, roof[0, 2], body[0, 2])
        xyz = np.column_stack((xy, z))
        best = np.full(len(xyz), -1.)
        texture = np.zeros((len(xyz), 3), dtype=np.uint8)
        for name, (quality, _, detection) in support.items():
            camera = cameras[name]
            projected = camera.project(xyz)
            u, v = np.rint(projected).astype(int).T
            du, dv = u-detection.x, v-detection.y
            h, w = detection.mask.shape
            inside = (du >= 0) & (du < w) & (dv >= 0) & (dv < h)
            visible = inside & detection.mask[dv.clip(0, h-1), du.clip(0, w-1)]
            incidence = camera.center[2]/np.linalg.norm(camera.center-xyz, axis=1)
            score = quality*.60+incidence*.40
            selected = visible & (score > best)
            texture[selected] = images[name][v[selected], u[selected]]
            best[selected] = score[selected]
        available = best >= 0
        for surface in (is_roof, ~is_roof):
            valid = (best >= 0) & surface
            if valid.any():
                texture[surface & (best < 0)] = np.median(texture[valid], axis=0).astype(np.uint8)
                available |= surface
        left, top, right, bottom = slot
        available &= ((x+px >= left+3) & (x+px < right-3) &
                      (y+py >= top+3) & (y+py < bottom-3))
        fused[y+py[available], x+px[available]] = texture[available]
        coverage[y+py[available], x+px[available]] = True
    return fused, coverage


def mask_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def match_centers(reference, predicted):
    if not len(reference) or not len(predicted):
        return {"matched": 0, "missed": len(reference), "extra": len(predicted), "mean_error_px": None}
    distances = cdist(reference, predicted)
    actual, pairs = linear_sum_assignment(np.where(distances <= 19, distances, 10000.))
    matched = distances[actual, pairs]
    matched = matched[matched <= 19]
    return {"matched": len(matched), "missed": len(reference)-len(matched),
            "extra": len(predicted)-len(matched),
            "mean_error_px": float(np.mean(matched)) if len(matched) else None}


def evaluate(root, outputs, rows):
    from evaluate import aligned_reference
    from geometry import Ground, read_rgb
    from segmentation import fixed_white_paint, segment

    old_geometry = json.loads((root/"results/geometry.json").read_text(encoding="utf-8"))
    ground = Ground(**old_geometry["ground"])
    size = tuple(old_geometry["canvas"])
    references = []
    for scene in SCENES:
        metadata = json.loads((root/f"reference/scene{scene}-top-camera.json").read_text(encoding="utf-8"))
        raw = read_rgb(root/f"reference/scene{scene}-top.png")
        references.append(aligned_reference(raw, metadata, ground, size))
    paint = fixed_white_paint(references)
    for scene, (row, reference, (fused, overlay)) in enumerate(zip(rows, references, outputs), 1):
        cv2.setRNGSeed(30)
        labels = segment(reference, paint)
        old = read_rgb(root/f"results/scene{scene}/fused.png")
        base = read_rgb(root/f"results/scene{scene}/ground.png")
        old_labels = segment(old, paint)
        new_labels = segment(fused, paint)
        vehicle = labels.vehicle > 0
        region = cv2.dilate(vehicle.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        _, _, stats, centers = cv2.connectedComponentsWithStats(labels.roof)
        truth = centers[1:][stats[1:, cv2.CC_STAT_AREA] >= 25]
        old_records = json.loads((root/f"results/scene{scene}/fusion.json").read_text(encoding="utf-8"))
        old_centers = [item["center_xy_px"] for item in old_records["objects"]]
        row["reference_roof_instances"] = len(truth)
        changed = np.any(fused != base, axis=2)
        allowed = np.zeros(changed.shape, dtype=bool)
        for left, top, right, bottom in parking_bays():
            allowed[top+3:bottom-3, left+3:right-3] = True
        row["outside_overlay_changed_pixels"] = int(np.count_nonzero(changed & ~overlay))
        row["outside_parking_bay_interiors_changed_pixels"] = int(np.count_nonzero(changed & ~allowed))
        if row["outside_parking_bay_interiors_changed_pixels"]:
            raise ValueError(f"Scene {scene} modified the ground outside parking bay interiors")
        row["overlay_iou"] = mask_iou(overlay, vehicle)
        for name, rgb, mask, centers in (
                ("previous", old, old_labels.vehicle > 0, old_centers),
                ("rgb_fit", fused, new_labels.vehicle > 0, row["centers_xy_px"])):
            row[name] = {
                "vehicle_mask_iou": mask_iou(vehicle, mask),
                "extra_vehicle_pixels": int(np.count_nonzero(mask & ~region)),
                "vehicle_rgb_mae": float(np.mean(np.abs(rgb[region].astype(float)-reference[region]))),
                "centers": match_centers(truth, centers),
            }


def run(root, target, mode):
    sys.path.insert(0, str(root))
    import geometry

    cv2.setNumThreads(2)
    frames = [{name: geometry.read_rgb(root/f"inputs/scene{scene}/Parking_Cam_{name}.png")
               for name in geometry.VIEWS} for scene in SCENES]
    backgrounds = [geometry.read_rgb(root/f"results/scene{scene}/ground.png") for scene in SCENES]
    cameras = calibrate(geometry, frames, backgrounds[0])
    if mode == "calibration":
        return

    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=.065,
                                    box_detections_per_img=120, min_size=800,
                                    max_size=1350).eval().to(device)
    target.mkdir(parents=True, exist_ok=True)
    outputs, rows = [], []
    for scene, images, ground in zip(SCENES, frames, backgrounds):
        detections = segment_images(images, model, device, torch)
        size = ground.shape[1::-1]
        fits, low_confidence = fit_vehicles(cameras, detections, next(iter(images.values())).shape[1::-1], size)
        fused, coverage = composite(ground, images, cameras, fits)
        geometry.write_png(target/f"scene{scene}.png", fused)
        outputs.append((fused, coverage))
        row = {
            "scene": scene,
            "detections_per_camera": {name: len(items) for name, items in detections.items()},
            "fitted_vehicles": len(fits),
            "views_supporting_each_vehicle": [len(support) for _, support, _ in fits],
            "low_confidence_bays": low_confidence,
            "centers_xy_px": [(params[:2]*[MAP_PIXELS_PER_UNIT, -MAP_PIXELS_PER_UNIT]
                               +(np.asarray(size)-1)/2).tolist() for params, _, _ in fits],
        }
        rows.append(row)
        print(f"Scene {scene}: fitted {len(fits)} vehicles; detections {row['detections_per_camera']}", flush=True)
    evaluate(root, outputs, rows)
    means = {
        method: {key: float(np.mean([row[method][key] for row in rows]))
                 for key in ("vehicle_mask_iou", "extra_vehicle_pixels", "vehicle_rgb_mae")}
        for method in ("previous", "rgb_fit")
    }
    for method in means:
        means[method]["matched_centers"] = sum(row[method]["centers"]["matched"] for row in rows)
        means[method]["reference_centers"] = sum(row["reference_roof_instances"] for row in rows)
    report = {
        "mean_across_scenes": means,
        "calibration": "RGB road outlines and crosswalk plus traffic-island edges matched to existing ground canvas",
        "scale": "arbitrary parking-map units; distances reported in BEV pixels",
        "segmentation": str(weights),
        "reference_labels": "Color-based vehicle masks and roof centroids from overhead RGB, evaluation only",
        "limitations": "Parking-bay centers restrict vehicle search. Preexisting artifacts in the supplied fixed background are retained outside fitted vehicle coverage.",
        "cameras": {name: {"K": cam.matrix.tolist(), "rotation": cam.rotation.tolist(),
                           "translation": cam.offset.tolist(), "residual_px": cam.error}
                    for name, cam in cameras.items()},
        "scenes": rows,
    }
    (target/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in rows:
        print(row["scene"], row["previous"], row["rgb_fit"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("calibration", "full"), default="full")
    args = parser.parse_args()
    run(args.source, args.out, args.mode)

