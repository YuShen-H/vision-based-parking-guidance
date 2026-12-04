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
from .planning import read_layout
from .visuals import camera_contact_sheet, camera_coverage, draw_route, draw_slots, write_report


ROOT = Path(__file__).resolve().parents[1]
BEV = ROOT / "experiments" / "parking-bev"
DETECTOR = ROOT / "experiments" / "occupancy-detection" / "predict_multitask_unet.py"
NEURAL_ASTAR = ROOT / "experiments" / "neural-astar"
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
    if metadata.get("example_route_visible") is not False:
        raise ValueError("Export the Blender input images with --hide-example-route before running guidance.")
    slots, nodes, graph = read_layout(args.scene)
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
    if args.model:
        prediction_path = run_detector(
            DETECTOR, paths.values(), args.model.resolve(), args.convnext.resolve(),
            output / "detection",
        )
    source = "model" if args.model else "predictions"
    transforms = {camera: np.asarray(matrix) for camera, matrix in map_data["camera_to_map"].items()}
    states, evidence = read_predictions(
        prediction_path, {camera: path.name for camera, path in paths.items()},
        transforms, slot_pixels,
    )
    counts = Counter(states.values())
    if counts["empty"] + counts["occupied"] == 0:
        raise ValueError("No occupancy predictions were confirmed. A result page was not generated.")
    write_json(output / "slots.json", [{
        "slot_id": slot_id, "occupancy": states[slot_id], "source": source,
        "map_polygon": slot_pixels[slot_id].round(3).tolist(),
        "access_node_id": slot.access_node_id, "target_node_id": slot.target_node_id,
        "evidence": evidence.get(slot_id, []),
    } for slot_id, slot in slots.items()])
    overlay = draw_slots(mosaic, slot_pixels, states)
    save_image(output / "03-slots.png", overlay)
    print(f"      {source}: {counts['empty']} free, {counts['occupied']} occupied, "
          f"{counts['unknown']} unknown", flush=True)

    print("[4/5] Comparing the team's A* and Neural A* on directed parking lanes", flush=True)
    sys.path.insert(0, str(NEURAL_ASTAR))
    from compare_lot_routes import LotRouteComparison

    planner = LotRouteComparison(nodes, graph, metadata["ground_world_corners"], slots, args.neural_astar_model)
    source_node = "ENTRY"
    routes = {}
    for slot_id, slot in slots.items():
        if states[slot_id] != "empty":
            continue
        comparison = planner.compare(source_node, slot)
        if comparison is None:
            continue
        for route in comparison.values():
            world_path = [nodes[node_id] for node_id in route["node_ids"]]
            route["map_xy"] = project(world_path, world_to_map).round(3).tolist()
        routes[slot_id] = {
            "access_node_id": slot.access_node_id, "target_node_id": slot.target_node_id,
            **comparison,
        }
    routes = dict(sorted(routes.items(), key=lambda item: item[1]["astar"]["distance_world"]))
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
        "algorithms": ["A*", "Neural A*"], "source_node": source_node,
        "requested_slot": args.slot,
        "selected_slot": target, "status": status, "routes": routes,
    }
    write_json(output / "routes.json", route_data)
    for algorithm, filename in (("astar", "04-route.png"), ("neural_astar", "04-neural-route.png")):
        route = routes[target][algorithm] if target else None
        save_image(output / filename, draw_route(overlay, route, target, entrance))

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
    parser = argparse.ArgumentParser(description="Generate Lot 4 guidance from parking occupancy predictions.")
    parser.add_argument("--scene", type=Path, default=ROOT / "samples" / "lot4",
                        help="Lot 4 camera images and CSV/JSON exported together from Blender")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--slot", help="A fixed Blender parking ID, e.g. R01_S01")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--predictions", type=Path, help="Use the detector's results from the same scene images")
    source.add_argument("--model", type=Path, help="Run the trained MultiTask U-Net checkpoint")
    parser.add_argument("--convnext", type=Path, help="Trained ConvNeXt occupancy checkpoint (required with --model)")
    parser.add_argument("--neural-astar-model", type=Path, help="Checkpoint from the team's Neural A* training")
    args = parser.parse_args()
    if not args.model and not args.predictions:
        parser.error("The result page requires --model and --convnext, or --predictions from the same scene.")
    if args.model and not args.convnext:
        parser.error("--model requires --convnext to produce occupancy predictions")
    if args.convnext and not args.model:
        parser.error("--convnext requires --model")
    if not args.neural_astar_model:
        parser.error("The result page requires --neural-astar-model for the route comparison")
    for path in (args.predictions, args.model, args.convnext, args.neural_astar_model):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Guidance failed: {error}\n")


if __name__ == "__main__":
    main()
