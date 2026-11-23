import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from parking_guidance.planning import read_layout, read_rows


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "lot4"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Lot4IntegrationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)

    def run_demo(self, name, *args):
        output = self.directory / name
        result = subprocess.run(
            [sys.executable, "-B", "-m", "parking_guidance", "--output", str(output), *args],
            cwd=ROOT, capture_output=True, text=True, errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    def test_routes_follow_directed_edges_and_change_with_destination(self):
        auto = self.run_demo("auto")
        selected = self.run_demo("specified", "--slot", "R01_S01")
        self.assertTrue((auto / "index.html").is_file())
        self.assertTrue((auto / "04-route.png").is_file())
        summary = read_json(auto / "summary.json")
        self.assertEqual(summary["counts"], {"empty": 10, "occupied": 38, "unknown": 0})
        self.assertGreater(summary["coverage_percent"], 98)
        self.assertFalse(summary["example_route_visible_in_source"])

        slots, _, graph = read_layout(SAMPLE)
        route_data = read_json(auto / "routes.json")
        self.assertEqual(route_data["selected_slot"], "R01_S08")
        self.assertEqual(route_data["routing_source"], "blender_scene_export")
        example = read_rows(ROOT / "blender_simulation" / "parking_v4_outputs" / "example_route_v4.csv")
        self.assertEqual(route_data["routes"]["R01_S08"]["node_ids"], [row["node_id"] for row in example])
        alternate_data = read_json(selected / "routes.json")
        self.assertEqual(alternate_data["selected_slot"], "R01_S01")
        self.assertEqual(len(route_data["routes"]), 10)
        self.assertNotEqual((auto / "04-route.png").read_bytes(),
                            (selected / "04-route.png").read_bytes())
        for slot, route in route_data["routes"].items():
            self.assertEqual(slots[slot].state, "empty")
            path = route["node_ids"]
            self.assertEqual(path[0], "ENTRY")
            self.assertEqual(path[-2:], [slots[slot].access_node_id, slots[slot].target_node_id])
            length = sum(dict(graph[node])[target] for node, target in zip(path, path[1:]))
            self.assertAlmostEqual(route["distance_world"], length, places=4)

    def test_replay_associates_stable_slots_and_rejects_conflicting_evidence(self):
        base = self.run_demo("base")
        map_data = read_json(base / "lot-4-map.json")
        slot_map = {slot["slot_id"]: slot["map_polygon"] for slot in read_json(base / "slots.json")}
        cameras = read_json(SAMPLE / "camera_metadata.json")["cameras"]

        records = []
        for slot, camera, occupancy in [
            ("R01_S01", cameras[2], "empty"),
            ("R01_S02", cameras[2], "occupied"),
            ("R01_S08", cameras[2], "empty"),
            ("R01_S08", cameras[3], "occupied"),
        ]:
            points = np.float32(slot_map[slot])
            transform = np.asarray(map_data["map_to_camera"][camera["name"]])
            image_quad = cv2.perspectiveTransform(points[None], transform)[0]
            records.append({
                "image": f"C:/camera/{camera['image']}", "slot_id": "S1", "score": .98,
                "quad": image_quad.tolist(), "occupancy": occupancy, "occupancy_confidence": .95,
            })
        path = self.directory / "predictions.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        replay = self.run_demo("replay", "--predictions", str(path))
        data = read_json(replay / "routes.json")
        self.assertEqual(tuple(data["routes"]), ("R01_S01",))
        self.assertEqual(data["selected_slot"], "R01_S01")
        states = {slot["slot_id"]: slot["occupancy"] for slot in read_json(replay / "slots.json")}
        self.assertEqual(states["R01_S02"], "occupied")
        self.assertEqual(states["R01_S08"], "unknown")
        occupied = self.run_demo("blocked", "--predictions", str(path), "--slot", "R01_S02")
        self.assertEqual(read_json(occupied / "summary.json")["status"], "target_occupied")


if __name__ == "__main__":
    unittest.main()
