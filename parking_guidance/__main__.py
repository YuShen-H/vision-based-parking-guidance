import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .occupancy import read_predictions, run_detector
from .planning import read_layout, read_scene_routes
from .visuals import camera_contact_sheet, camera_coverage, draw_route, draw_slots, write_report


ROOT = Path(__file__).resolve().parents[1]
BEV = ROOT / "experiments" / "parking-bev"
DETECTOR = ROOT / "experiments" / "occupancy-detection" / "predict_multitask_unet.py"
sys.path.insert(0, str(BEV))
from build_map import project, read_image, save_image, stitch_lot, write_json


def load_scene(scene):
    metadata = json.loads((scene / "camera_metadata.json").read_text(encoding="utf-8"))
    cameras = metadata["cameras"]
    if metadata.get("version") != "V4_ANGLED_60" or len(cameras) != 4:
        raise ValueError("This demo requires the four-camera Lot 4 scene export")
    if len({camera["name"] for camera in cameras}) != 4:
        raise ValueError("Scene camera names must be unique")
    world = np.asarray(metadata["ground_world_corners"], dtype=np.float32)
    width = 900
    height = round(width * np.linalg.norm(world[3] - world[0]) / np.linalg.norm(world[1] - world[0]))
    corners = np.float32([[24, 24], [width + 24, 24], [width + 24, height + 24], [24, height + 24]])
    config = {
        "canvas": [width + 48, height + 48],
        "map_corners": corners.tolist(),
        "cameras": {},
    }
    paths, frames = {}, {}
    for camera in cameras:
        name = camera["name"]
        path = (scene / camera["image"]).resolve()
        image = read_image(path)
        if tuple(camera["resolution"]) != image.shape[1::-1]:
            raise ValueError(f"{path.name} differs from its export resolution")
        paths[name], frames[name] = path, image
        config["cameras"][name] = {"image_corners": camera["image_ground_corners"]}
    if len({path.name.casefold() for path in paths.values()}) != 4:
        raise ValueError("Scene camera filenames must be unique")
    return metadata, paths, frames, config, cv2.getPerspectiveTransform(world, corners)


def run(args):
    print("[1/5] Loading four Blender camera views and the scene layout", flush=True)
    metadata, paths, images, config, world_to_map = load_scene(args.scene.resolve())
    slots, nodes, graph = read_layout(args.scene)
    scene_routes = read_scene_routes(args.scene, slots, graph)
    if args.slot and args.slot not in slots:
        raise ValueError(f"Unknown parking slot: {args.slot}")
    output = args.output or ROOT / "outputs" / f"lot4-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_image(output / "01-camera-views.jpg", camera_contact_sheet(images))

    print("[2/5] Stitching the bird's-eye view and mapping coverage", flush=True)
    cv2.setNumThreads(2)
    mosaic, coverage, map_data = stitch_lot("4", config, images, output)
    map_data["world_to_map"] = world_to_map.tolist()
    write_json(output / "lot-4-map.json", map_data)
    save_image(output / "02-coverage.png", camera_coverage(coverage))
    histogram = map_data["ground_pixels_by_camera_count"]
    coverage_percent = round(100 * (1 - histogram["0"] / sum(histogram.values())), 2)

    print("[3/5] Mapping occupancy to the scene's parking IDs", flush=True)
    slot_pixels = {slot_id: project(slot.polygon, world_to_map) for slot_id, slot in slots.items()}
    prediction_path = args.predictions
    evidence = {}
    if args.model:
        prediction_path = run_detector(
            DETECTOR, paths.values(), args.model.resolve(),
            args.convnext.resolve() if args.convnext else None, output / "detection",
        )
    if prediction_path:
        source = "model" if args.model else "predictions"
        transforms = {camera: np.asarray(matrix) for camera, matrix in map_data["camera_to_map"].items()}
        states, evidence = read_predictions(
            prediction_path, {camera: path.name for camera, path in paths.items()},
            transforms, slot_pixels,
        )
    else:
        source = "ground_truth"
        states = {slot_id: slot.state for slot_id, slot in slots.items()}
    write_json(output / "slots.json", [{
        "slot_id": slot_id, "occupancy": states[slot_id], "source": source,
        "map_polygon": slot_pixels[slot_id].round(3).tolist(),
        "access_node_id": slot.access_node_id, "target_node_id": slot.target_node_id,
        "evidence": evidence.get(slot_id, []),
    } for slot_id, slot in slots.items()])
    overlay = draw_slots(mosaic, slot_pixels, states)
    save_image(output / "03-slots.png", overlay)
    counts = Counter(states.values())
    print(f"      {source}: {counts['empty']} free, {counts['occupied']} occupied, "
          f"{counts['unknown']} unknown", flush=True)

    print("[4/5] Selecting routes exported by the Blender scene", flush=True)
    routes = {}
    available = sorted(
        ((slot_id, route) for slot_id, route in scene_routes["routes"].items()
         if states[slot_id] == "empty"),
        key=lambda item: item[1]["distance_world"],
    )
    for slot_id, route in available:
        world_path = [nodes[node_id] for node_id in route["node_ids"]]
        routes[slot_id] = {
            **route,
            "access_node_id": slots[slot_id].access_node_id,
            "map_xy": project(world_path, world_to_map).round(3).tolist(),
            "world_xy": [list(point) for point in world_path],
        }
    source_node = scene_routes["source_node"]
    entrance = project([nodes[source_node]], world_to_map)[0].round(3).tolist()
    target = args.slot or next(iter(routes), None)
    if target not in routes:
        target = None
    if target:
        status = "ok"
    elif args.slot:
        status = "target_unreachable" if states[args.slot] == "empty" else f"target_{states[args.slot]}"
    else:
        status = "no_available_route"
    route_data = {
        "algorithm": scene_routes["algorithm"], "source_node": source_node,
        "routing_source": "blender_scene_export", "requested_slot": args.slot,
        "selected_slot": target, "status": status, "routes": routes,
    }
    write_json(output / "routes.json", route_data)
    save_image(output / "04-route.png", draw_route(overlay, routes, target, entrance))

    print("[5/5] Writing the interactive report and run summary", flush=True)
    summary = {
        "lot": 4, "source": source, "camera_count": len(images), "coverage_percent": coverage_percent,
        "slot_count": len(slots), "node_count": len(nodes), "edge_count": sum(map(len, graph.values())),
        "counts": {state: counts[state] for state in ("empty", "occupied", "unknown")},
        "reachable_empty_count": len(routes), "selected_slot": target, "status": status,
        "example_route_visible_in_source": metadata.get("example_route_visible"),
    }
    write_json(output / "summary.json", summary)
    write_report(output, {
        **summary, **route_data, "canvas": config["canvas"], "entry": entrance,
        "has_detector_images": args.model is not None,
        "detector_images": [f"detection/{path.stem}_polygons.png" for path in paths.values()],
        "detector_heatmaps": [f"detection/{path.stem}_center_heatmap.png" for path in paths.values()],
    })
    print(f"      Route: {target or status} ({len(routes)} reachable free spaces)", flush=True)
    print(f"Report: {output / 'index.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the four-camera Lot 4 parking-guidance demo.")
    parser.add_argument("--scene", type=Path, default=ROOT / "samples" / "lot4",
                        help="Lot 4 camera images and CSV/JSON exported together from Blender")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--slot", help="A fixed Blender parking ID, e.g. R01_S01")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--predictions", type=Path, help="Replay the detector's predictions.json")
    source.add_argument("--model", type=Path, help="Run the trained MultiTask U-Net checkpoint")
    parser.add_argument("--convnext", type=Path, help="Optional trained ConvNeXt occupancy checkpoint")
    args = parser.parse_args()
    if args.convnext and not args.model:
        parser.error("--convnext requires --model")
    for path in (args.predictions, args.model, args.convnext):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    try:
        run(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Demo failed: {error}\n")


if __name__ == "__main__":
    main()
