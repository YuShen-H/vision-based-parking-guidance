# Vision-Based Parking Guidance

An offline parking guidance prototype for National Central University (NCU). The system aligns fixed-camera views into an RGB bird’s-eye view (BEV), maps parking-space detections onto the lot, and plans routes along one-way lanes.

**Team 05** · 黃御珅, 陸薏如, 蔡咏學

[Run the campus demo](#run-the-demo) · [Watch the 45-second showcase](demo-video2/parking_demo.mp4) · [Explore the Blender benchmark](#blender-benchmark)

![Campus demo showing an A* route to bay S02 in yellow and vacant spaces in green](demo-video2/assets/site-last.jpg)

*The campus demo uses an offline snapshot of 39 spaces, with 11 vacant and 28 occupied.*

## Run the demo

```bash
git clone https://github.com/YuShen-H/vision-based-parking-guidance.git
cd vision-based-parking-guidance
```

Open [ncu-parking-guidance/index.html](ncu-parking-guidance/index.html) in Chrome or Edge. Select a vacant bay on the map, or ask the demo to recommend one by shortest driving route, proximity to the lot entrance, or proximity to a selected building. You can also import a new [occupancy snapshot](ncu-parking-guidance/assets/ncu-bev-predictions.json). [Campus demo guide](ncu-parking-guidance/README.md)

## From camera views to parking routes

1. **Align and fuse the camera views.** Calibrate the fixed cameras, project their images onto a shared ground plane, and blend overlap regions. The fusion aims to preserve bay lines, pavement markings, road geometry, and the appearance of vehicle roofs. [RGB BEV fusion](experiments/parking-bev/README.md)
2. **Locate and classify parking spaces.** MultiTask U-Net predicts bay corners, and ConvNeXt-Tiny classifies occupancy. Detections are matched to mapped bays. Unmatched or conflicting results are marked unknown. [Parking-space detection and occupancy](experiments/occupancy-detection/README.md)
3. **Recommend a bay and plan a route.** The campus demo filters for reachable vacant spaces and uses A* to trace a route from the lot entrance through the directed lane graph to the selected bay. [Campus map and routing](ncu-parking-guidance/README.md)

| Fused RGB bird’s-eye view | Occupancy overlay |
| --- | --- |
| ![Fused camera views showing the parking layout, painted arrows, and vehicle roofs](ncu-parking-guidance/assets/bev.png) | ![The same view with vacant bays outlined in green and occupied bays outlined in red](ncu-parking-guidance/assets/ncu-bev-detections.png) |

*Both views use the same 1778 × 1125 image coordinates.*

## Blender benchmark

We compared A* and Neural A* on **50 Blender scenes** spanning five occupancy levels. Both planners used the same directed lane graph and evaluated 2,135 candidate destinations marked vacant across the scenes.

| Planner | Valid routes | Shortest routes | Mean route length (scene units) | Mean nodes expanded |
| --- | ---: | ---: | ---: | ---: |
| A* | 2,135 / 2,135 | 2,135 (100%) | 14.29 | 31.10 |
| Neural A* | 2,135 / 2,135 | 1,769 (82.86%) | 16.07 | 24.38 |

Neural A* expanded **21.61% fewer nodes** and produced routes that were **12.47% longer** on average. Blender ground truth showed that 28 of the 2,135 candidates were actually occupied (1.31%). [Benchmark methods and data](scene04-navigation/all-50/README.md)

![Two routes to bay R04_S01 on the same simulated lot. A* follows the yellow route and Neural A* follows the cyan route.](scene04-navigation/all-50/figures/route-example.png)

*In this example, A* travels 16.57 scene units and Neural A* travels 26.97 scene units to the same vacant bay.*

## Reproduce the results

| What to run | Where to start |
| --- | --- |
| Compare planners in the browser | Open the [50-scene offline demo](scene04-navigation/all-50/dist/index.html). |
| Regenerate the benchmark | Follow the [navigation workflow](scene04-navigation/README.md) using the bundled BEVs, detections, Blender ground truth, and Neural A* checkpoint. |
| Run the four-camera Lot 4 example | Use the [Lot 4 integration guide](parking_guidance/README.md) with the [sample frames](samples/lot4/) and either matching detection JSON or model weights. |
| Generate a simulated parking lot | Use the [Blender scene and camera export guide](blender_simulation/README.md). |
| Train or evaluate the grid planner | See the [Neural A* grid experiments](experiments/neural-astar/README.md). |
| Re-render the showcase | See the [video project and source assets](demo-video2/README.md). |

Each experiment guide lists its data and model sources. Store generated training results in `outputs/` or the experiment’s `runs/` directory.

## Contributing

Start from the latest `main` and open a pull request with a summary of the changes, data sources, and test results.
