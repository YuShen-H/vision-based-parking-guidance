import json
from pathlib import Path

import cv2
import numpy as np


STATE_COLORS = {
    "empty": (137, 221, 86),
    "occupied": (116, 121, 246),
    "unknown": (183, 171, 151),
}


def camera_contact_sheet(images):
    tiles = []
    for name, image in images.items():
        width = 560
        height = round(image.shape[0] * width / image.shape[1])
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        tile = cv2.copyMakeBorder(tile, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(31, 28, 24))
        cv2.putText(tile, name.replace("Parking_Cam_", "").replace("_", " "),
                    (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (239, 239, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def camera_coverage(count):
    colors = np.array([
        [45, 57, 220], [87, 67, 36], [151, 125, 60], [181, 175, 64], [183, 225, 111],
    ], dtype=np.uint8)
    colored = colors[np.minimum(count, 4)]
    colored[count == 255] = (30, 26, 24)
    return colored


def draw_slots(mosaic, slots, states):
    mask = mosaic.copy()
    outlines = {}
    for slot, polygon in slots.items():
        quad = np.rint(polygon).astype(np.int32)
        color = STATE_COLORS[states[slot]]
        cv2.fillConvexPoly(mask, quad, color, cv2.LINE_AA)
        outlines[slot] = quad, color
    result = cv2.addWeighted(mosaic, 0.67, mask, 0.33, 0)
    for quad, color in outlines.values():
        cv2.polylines(result, [quad], True, color, 2, cv2.LINE_AA)
    free = sorted(slot for slot in outlines if states[slot] == "empty")
    for index, slot in enumerate(free):
        quad, color = outlines[slot]
        center = quad.mean(axis=0) + [0, 10 if index % 2 else -10]
        label(result, slot, center, 0.33, (10, 24, 19), color)
    return result


def label(image, text, center, scale, foreground, background):
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = round(center[0] - width / 2)
    y = round(center[1] + height / 2)
    cv2.rectangle(image, (x - 4, y - height - 4), (x + width + 4, y + baseline + 3),
                  background, -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                foreground, 1, cv2.LINE_AA)


def draw_route(base, routes, target, entrance):
    result = base.copy()
    entry = tuple(np.rint(entrance).astype(int))
    if target is not None:
        route = routes[target]
        points = np.rint(route["map_xy"]).astype(np.int32)
        cv2.polylines(result, [points], False, (22, 27, 20), 10, cv2.LINE_AA)
        cv2.polylines(result, [points], False, (255, 241, 64), 5, cv2.LINE_AA)
        cv2.circle(result, tuple(points[-1]), 7, (255, 241, 64), -1, cv2.LINE_AA)
        label(result, target + " ACCESS", points[-1] + [0, 24], 0.48, (23, 25, 19), (255, 241, 64))
    cv2.circle(result, entry, 7, (244, 247, 239), -1, cv2.LINE_AA)
    label(result, "ENTRY", (max(entry[0], 38), entry[1] - 20), 0.48, (23, 25, 19), (244, 247, 239))
    return result


def write_report(output, report):
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (output / "index.html").write_text(
        template.replace("__REPORT_DATA__", payload), encoding="utf-8"
    )
