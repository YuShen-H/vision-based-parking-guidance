#!/usr/bin/env python3
"""Prepare single-camera parking-slot ROI previews and crops from Blender exports.

Standard Python (OpenCV + pandas + numpy); Blender/bpy is NOT required.
Supports the original eight views and ninth overhead view (Top).

Default:
  python3 prepare_parking_roi.py
Options:
  python3 prepare_parking_roi_9cams.py --camera Top
  python3 prepare_parking_roi_9cams.py --camera all
  python3 prepare_parking_roi.py --camera Front_Left --preview-only
  python3 prepare_parking_roi.py --camera Front_Left --include-partial

Input: output/parking_slot_camera_rois.csv and Parking_Cam_*.png
Output: output/roi_previews/ and roi_crops/ and roi_crop_manifest.csv
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAMERAS = (
    "Front_Left", "Front", "Front_Right", "Right",
    "Rear_Right", "Rear", "Rear_Left", "Left", "Top",
)
REQUIRED_COLUMNS = {
    "camera", "slot_id", "occupied", "frame_status", "image",
    "polygon_pixel_clipped", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
}


def parse_args():
    p = argparse.ArgumentParser(description="View and crop parking slot ROIs from CSV")
    p.add_argument("--camera", default="Front_Left", choices=(*CAMERAS, "all"),
                   help="Camera to process (default: Front_Left)")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Directory containing PNG images and parking_slot_camera_rois.csv")
    p.add_argument("--preview-only", action="store_true", help="Only save annotated full image")
    p.add_argument("--include-partial", action="store_true",
                   help="Also include partially in-frame ROIs (not recommended for training)")
    p.add_argument("--min-width", type=int, default=32, help="Minimum ROI bounding-box width")
    p.add_argument("--min-height", type=int, default=32, help="Minimum ROI bounding-box height")
    p.add_argument("--pad", type=float, default=0.15,
                   help="Padding added around ground-plane ROI as a fraction of box size")
    return p.parse_args()


def find_data_dir(script_path: Path, specified: Path | None) -> Path:
    if specified is not None:
        folder = specified.expanduser().resolve()
        if not (folder / "parking_slot_camera_rois.csv").is_file():
            raise FileNotFoundError(f"CSV not found in: {folder}")
        return folder
    for folder in (script_path.parent / "output", script_path.parent / "parking_version2_outputs", script_path.parent):
        if (folder / "parking_slot_camera_rois.csv").is_file():
            return folder
    raise FileNotFoundError(
        "Cannot find parking_slot_camera_rois.csv. Place this script next to "
        "output or use --data-dir /path/to/output"
    )


def load_polygon(value):
    if pd.isna(value) or not isinstance(value, str) or not value.strip():
        return None
    try:
        array = np.asarray(json.loads(value), dtype=np.float64)
    except (ValueError, TypeError):
        return None
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3:
        return None
    if not np.isfinite(array).all():
        return None
    return array


def bbox_from_row(row):
    values = [row[k] for k in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")]
    if not all(pd.notna(v) and np.isfinite(float(v)) for v in values):
        return None
    x1, y1, x2, y2 = map(float, values)
    return x1, y1, x2, y2


def label_color(occupied):
    return (0, 0, 255) if int(occupied) else (0, 200, 0)  # OpenCV BGR


def process_camera(camera, df, data_dir, args):
    rows = df.loc[df["camera"] == camera].copy()
    if rows.empty:
        raise ValueError(f"No CSV records for camera {camera}")
    image_names = rows["image"].dropna().unique()
    if len(image_names) != 1:
        raise ValueError(f"Camera {camera}: expected one source image, got {image_names}")
    image_path = data_dir / str(image_names[0])
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image missing or cannot be read: {image_path}")
    h, w = image.shape[:2]
    annotated = image.copy()
    crop_dir = data_dir / "roi_crops" / camera
    preview_dir = data_dir / "roi_previews"
    preview_dir.mkdir(exist_ok=True, parents=True)
    if not args.preview_only:
        crop_dir.mkdir(exist_ok=True, parents=True)
    manifest = []
    drawn = cropped = skipped_small = 0
    statuses = {"inside_frame"}
    if args.include_partial:
        statuses.add("partial_frame")

    for _, row in rows.iterrows():
        if str(row["frame_status"]) not in statuses:
            continue
        polygon = load_polygon(row["polygon_pixel_clipped"])
        bbox = bbox_from_row(row)
        if polygon is None or bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        too_small_for_crop = bw < args.min_width or bh < args.min_height
        points = np.rint(polygon).astype(np.int32)
        color = label_color(row["occupied"])
        cv2.polylines(annotated, [points], True, color, 2, cv2.LINE_AA)
        px, py = np.min(points, axis=0)
        name = str(row["slot_id"])
        cv2.putText(annotated, name, (max(0, int(px)), max(14, int(py)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        drawn += 1

        if args.preview_only:
            continue
        if too_small_for_crop:
            skipped_small += 1
            continue
        # Expand the GROUND-PLANE polygon bbox to include elevated car bodies.
        # This is a rectangular crop; we do not mask pixels outside the polygon.
        pad_x, pad_y = bw * args.pad, bh * args.pad
        xx1 = max(0, math.floor(x1 - pad_x))
        yy1 = max(0, math.floor(y1 - pad_y))
        xx2 = min(w, math.ceil(x2 + pad_x))
        yy2 = min(h, math.ceil(y2 + pad_y))
        if xx2 <= xx1 or yy2 <= yy1:
            continue
        crop = image[yy1:yy2, xx1:xx2]
        state = "occupied" if int(row["occupied"]) == 1 else "vacant"
        filename = f"{camera}_{name}.png"
        dest = crop_dir / state / filename
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not cv2.imwrite(str(dest), crop):
            raise OSError(f"Failed to write {dest}")
        cropped += 1
        manifest.append({
            "camera": camera, "slot_id": name, "occupied": int(row["occupied"]),
            "state": state, "frame_status": str(row["frame_status"]),
            "source_image": image_path.name, "crop_path": str(dest.relative_to(data_dir)),
            "crop_xmin": xx1, "crop_ymin": yy1,
            "crop_xmax": xx2, "crop_ymax": yy2,
            "width": xx2-xx1, "height": yy2-yy1,
            "occlusion_checked": False,
        })

    cv2.rectangle(annotated, (5,5), (min(w-1,380),43), (25,25,25), -1)
    cv2.putText(annotated, f"{camera} | ROI={drawn} | Red=occupied Green=vacant",
                (12,29), cv2.FONT_HERSHEY_SIMPLEX, .49, (255,255,255), 1, cv2.LINE_AA)
    preview = preview_dir / f"Parking_Cam_{camera}_ROI_preview.png"
    if not cv2.imwrite(str(preview), annotated):
        raise OSError(f"Failed to write preview {preview}")
    print(f"[{camera}] preview ROIs={drawn}, crops={cropped}, small skipped={skipped_small}")
    print(f"  Preview: {preview}")
    if cropped:
        print(f"  Crops:   {crop_dir}")
    return manifest


def main():
    args = parse_args()
    if args.pad < 0:
        raise ValueError("--pad must be nonnegative")
    data_dir = find_data_dir(Path(__file__).resolve(), args.data_dir)
    csv_file = data_dir / "parking_slot_camera_rois.csv"
    df = pd.read_csv(csv_file, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    requested = CAMERAS if args.camera == "all" else (args.camera,)
    records = []
    for camera in requested:
        records.extend(process_camera(camera, df, data_dir, args))
    if not args.preview_only:
        columns = ["camera", "slot_id", "occupied", "state", "frame_status",
                   "source_image", "crop_path", "crop_xmin", "crop_ymin",
                   "crop_xmax", "crop_ymax", "width", "height", "occlusion_checked"]
        manifest = data_dir / ("roi_crop_manifest_all.csv" if args.camera == "all"
                               else f"roi_crop_manifest_{args.camera}.csv")
        pd.DataFrame.from_records(records, columns=columns).to_csv(
            manifest, index=False, encoding="utf-8-sig")
        print(f"Manifest: {manifest}")
    print("IMPORTANT: geometric visibility does not imply no occlusion. Inspect crops before training.")


if __name__ == "__main__":
    main()
