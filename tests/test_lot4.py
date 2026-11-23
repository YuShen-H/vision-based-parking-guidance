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

    def run_cli(self, name, *args):
        output = self.directory / name
        result = subprocess.run(
            [sys.executable, "-B", "-m", "parking_guidance", "--output", str(output), *args],
            cwd=ROOT, capture_output=True, text=True, errors="replace",
        )
        return output, result

    def run_demo(self, name, predictions, *args):
        checkpoint = self.directory / "routing-test.pt"
        if not checkpoint.exists():
            sys.path.insert(0, str(ROOT / "experiments" / "neural-astar"))
            try:
                import torch
                from train import NeuralAstar

                torch.manual_seed(42)
                model = NeuralAstar(encoder_arch="CNN", encoder_depth=2)
                torch.save({"encoder_depth": 2, "model_state_dict": model.state_dict()}, checkpoint)
            finally:
                sys.path.pop(0)
        output, result = self.run_cli(name, "--predictions", str(predictions),
                                      "--neural-astar-model", str(checkpoint), *args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return output

    def predictions(self, *examples):
        slots, _, _ = read_layout(SAMPLE)
        metadata = read_json(SAMPLE / "camera_metadata.json")
        records = []
        for slot_id, camera_index, occupancy in examples:
            camera = metadata["cameras"][camera_index]
            transform = cv2.getPerspectiveTransform(
                np.float32(metadata["ground_world_corners"]), np.float32(camera["image_ground_corners"])
            )
            image_quad = cv2.perspectiveTransform(np.float32([slots[slot_id].polygon]), transform)[0]
            records.append({
                "image": f"C:/camera/{camera['image']}", "slot_id": "S1", "score": .98,
                "quad": image_quad.tolist(), "occupancy": occupancy, "occupancy_confidence": .95,
            })
        path = self.directory / "predictions.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        return path

    def test_missing_occupancy_does_not_generate_a_result_page(self):
        output, result = self.run_cli("missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--model and --convnext", result.stderr)
        self.assertFalse(output.exists())
        output, result = self.run_cli("unet-only", "--model", "unet.pt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--model requires --convnext", result.stderr)
        self.assertFalse(output.exists())

        unused_model = self.directory / "unused.pt"
        unused_model.touch()
        output, result = self.run_cli("unconfirmed", "--predictions", str(self.predictions()),
                                      "--neural-astar-model", str(unused_model))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No occupancy predictions were confirmed", result.stderr)
        self.assertFalse((output / "index.html").exists())
        self.assertFalse((output / "routes.json").exists())

    def test_routes_follow_directed_edges_and_change_with_destination(self):
        predictions = self.predictions(("R01_S01", 2, "empty"), ("R01_S08", 2, "empty"),
                                       ("R03_S03", 0, "empty"))
        auto = self.run_demo("auto", predictions)
        selected = self.run_demo("specified", predictions, "--slot", "R01_S01")
        self.assertTrue((auto / "index.html").is_file())
        self.assertTrue((auto / "04-route.png").is_file())
        self.assertTrue((auto / "04-neural-route.png").is_file())
        summary = read_json(auto / "summary.json")
        self.assertEqual(summary["counts"], {"empty": 3, "occupied": 0, "unknown": 45})
        self.assertGreater(summary["coverage_percent"], 98)
        self.assertFalse(summary["example_route_visible_in_source"])

        slots, _, graph = read_layout(SAMPLE)
        route_data = read_json(auto / "routes.json")
        self.assertEqual(route_data["selected_slot"], "R01_S08")
        self.assertEqual(route_data["algorithms"], ["A*", "Neural A*"])
        example = read_rows(ROOT / "blender_simulation" / "parking_v4_outputs" / "example_route_v4.csv")
        self.assertEqual(route_data["routes"]["R01_S08"]["astar"]["node_ids"], [row["node_id"] for row in example])
        alternate_data = read_json(selected / "routes.json")
        self.assertEqual(alternate_data["selected_slot"], "R01_S01")
        self.assertEqual(set(route_data["routes"]), {"R01_S01", "R01_S08", "R03_S03"})
        self.assertNotEqual((auto / "04-route.png").read_bytes(),
                            (selected / "04-route.png").read_bytes())
        for slot, comparison in route_data["routes"].items():
            for algorithm in ("astar", "neural_astar"):
                route = comparison[algorithm]
                path = route["node_ids"]
                self.assertEqual(path[:2], ["ENTRY", "MAIN_000"])
                self.assertEqual(path[-2:], [slots[slot].access_node_id, slots[slot].target_node_id])
                length = sum(dict(graph[node])[target] for node, target in zip(path, path[1:]))
                self.assertAlmostEqual(route["distance_world"], length, places=4)

    def test_replay_associates_stable_slots_and_rejects_conflicting_evidence(self):
        path = self.predictions(("R01_S01", 2, "empty"), ("R01_S02", 2, "occupied"),
                                ("R01_S08", 2, "empty"), ("R01_S08", 3, "occupied"))
        replay = self.run_demo("replay", path)
        data = read_json(replay / "routes.json")
        self.assertEqual(tuple(data["routes"]), ("R01_S01",))
        self.assertEqual(data["selected_slot"], "R01_S01")
        states = {slot["slot_id"]: slot["occupancy"] for slot in read_json(replay / "slots.json")}
        self.assertEqual(states["R01_S02"], "occupied")
        self.assertEqual(states["R01_S08"], "unknown")
        occupied = self.run_demo("blocked", path, "--slot", "R01_S02")
        self.assertEqual(read_json(occupied / "summary.json")["status"], "target_occupied")


if __name__ == "__main__":
    unittest.main()
