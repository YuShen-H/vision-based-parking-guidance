"""Associate the detector's image-local polygons with the scene's stable IDs."""

import json
import subprocess
import sys
from collections import defaultdict

import cv2
import numpy as np


def run_detector(script, images, model, convnext, output):
    command = [
        sys.executable, "-u", str(script), "--images", *map(str, images),
        "--model", str(model), "--out", str(output),
    ]
    if convnext:
        command.extend(("--convnext", str(convnext)))
    subprocess.run(command, check=True)
    return output / "predictions.json"


def read_predictions(path, image_names, camera_to_map, slot_polygons):
    predictions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(predictions, list):
        raise ValueError("predictions.json must contain a list of detections")
    camera_ids = {name.casefold(): camera for camera, name in image_names.items()}
    slot_areas = {slot: cv2.contourArea(quad) for slot, quad in slot_polygons.items()}
    best_per_camera = {}
    for prediction in predictions:
        image = prediction["image"].replace("\\", "/").rsplit("/", 1)[-1]
        camera = camera_ids.get(image.casefold())
        if camera is None:
            raise ValueError(f"Prediction image does not belong to this scene: {image}")
        quad = np.asarray(prediction["quad"], dtype=np.float32)
        if quad.shape != (4, 2) or not np.isfinite(quad).all():
            raise ValueError(f"Invalid prediction polygon in {image}")
        mapped = cv2.perspectiveTransform(quad[None], camera_to_map[camera])[0]
        hull = cv2.convexHull(mapped)
        area = cv2.contourArea(hull)
        if area <= 0:
            continue

        best_slot, best_iou = None, 0.0
        for slot, slot_quad in slot_polygons.items():
            overlap, _ = cv2.intersectConvexConvex(hull, slot_quad)
            iou = overlap / (area + slot_areas[slot] - overlap)
            if iou > best_iou:
                best_slot, best_iou = slot, iou
        if best_iou < 0.30:
            continue

        state = prediction.get("occupancy")
        confidence = float(prediction.get("occupancy_confidence") or 0)
        score = float(prediction["score"])
        if not 0 <= score <= 1 or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid prediction confidence in {image}")
        key = camera, best_slot
        rank = best_iou * score
        if key not in best_per_camera or rank > best_per_camera[key]["rank"]:
            best_per_camera[key] = {
                "camera": camera, "iou": round(best_iou, 4), "rank": rank,
                "occupancy": state if state in {"empty", "occupied"} else "unknown",
                "confidence": confidence,
            }

    evidence = defaultdict(list)
    for (_, slot), match in best_per_camera.items():
        evidence[slot].append(match)
    states = {}
    for slot in slot_polygons:
        votes = {
            match["occupancy"] for match in evidence[slot]
            if match["confidence"] >= 0.65 and match["occupancy"] != "unknown"
        }
        states[slot] = votes.pop() if len(votes) == 1 else "unknown"
    return states, evidence
