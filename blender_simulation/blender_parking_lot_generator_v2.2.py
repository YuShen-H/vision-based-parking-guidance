# Blender 5.3.0 - Procedural parking lot generator V3
# Creates a NEW, horizontal parking lot in front of the existing building.
# All generated objects are parented to one controller so scale/position
# changes affect the complete parking lot consistently.
#
# Run: Blender > Scripting workspace > open this file > Run Script.
#
# IMPORTANT:
# - This script does not delete or modify your building or other scene objects.
# - It only replaces the collection named Generated_Parking_V3 if it exists.
# - Change the USER SETTINGS below to adjust parking spaces, scale and position.

import bpy
import csv
import math
import os
import random
from mathutils import Vector, Matrix

# ============================================================
# 1. USER SETTINGS
# ============================================================

# Parking-space layout
NUM_ROWS = 2
SLOTS_PER_ROW = 14              # 14 per row = 28 parking spaces
SLOT_WIDTH = 2.50               # local meters, before overall scale
SLOT_DEPTH = 5.00
AISLE_WIDTH = 6.00

# Overall size and placement
PARKING_SCALE = 0.25             # previously selected preferred scale
ORIGIN_X = 0.0                   # positive = right, negative = left
ORIGIN_Y = -1.30                 # negative = toward the front of the building
ORIGIN_Z = 0.0

# Margins and appearance
SIDE_MARGIN = 1.20
END_MARGIN = 1.00
GROUND_THICKNESS = 0.12
LINE_WIDTH = 0.045
LINE_HEIGHT = 0.018
CURB_WIDTH = 0.22
CURB_HEIGHT = 0.12

# Vehicle occupancy
OCCUPANCY_RATE = 0.35
RANDOM_SEED = 21
CREATE_CARS = True

# Driving route
ADD_DIRECTION_ARROWS = True
ADD_ROUTE_LINE = True
ADD_ENTRY_EXIT_LABELS = True
AISLE_DASH_COUNT = 13

# Collection / output
COLLECTION_NAME = "Generated_Parking_V3"
CONTROLLER_NAME = "Parking_Lot_Controller_V3"
CSV_FILENAME = "parking_slots_ground_truth_v3.csv"
EXPORT_CSV = True

# ============================================================
# 2. DERIVED DIMENSIONS
# ============================================================

random.seed(RANDOM_SEED)

LOT_WIDTH = SLOTS_PER_ROW * SLOT_WIDTH + 2 * SIDE_MARGIN
LOT_DEPTH = 2 * SLOT_DEPTH + AISLE_WIDTH + 2 * END_MARGIN

ROW_A_Y = AISLE_WIDTH / 2 + SLOT_DEPTH / 2
ROW_B_Y = -(AISLE_WIDTH / 2 + SLOT_DEPTH / 2)

# ============================================================
# 3. CLEAN PREVIOUS V3 OUTPUT ONLY
# ============================================================

old_col = bpy.data.collections.get(COLLECTION_NAME)
if old_col:
    for obj in list(old_col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(old_col)

# Hide the two legacy generated-parking collections to prevent overlapping
# layouts. The building and other scene collections are left untouched.
for legacy_name in ("Python_Parking_Lot", "Generated_Parking"):
    legacy_col = bpy.data.collections.get(legacy_name)
    if legacy_col:
        legacy_col.hide_viewport = True
        legacy_col.hide_render = True
        print("[Parking Generator] Hidden legacy collection:", legacy_name)

parking_col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(parking_col)

# ============================================================
# 4. MATERIALS
# ============================================================

def make_material(name, color, roughness=0.85):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat

MAT_ASPHALT = make_material("V3_Asphalt", (0.22, 0.27, 0.32))
MAT_LINE = make_material("V3_White_Marking", (0.92, 0.94, 0.91))
MAT_ROUTE = make_material("V3_Route_Yellow", (1.00, 0.62, 0.05))
MAT_CURB = make_material("V3_Curb_Green", (0.20, 0.43, 0.24))
MAT_TEXT = make_material("V3_Label_White", (1.00, 1.00, 1.00))
MAT_CAR_BLUE = make_material("V3_Car_Blue", (0.035, 0.24, 0.48), 0.45)
MAT_CAR_RED = make_material("V3_Car_Red", (0.58, 0.08, 0.055), 0.45)
MAT_GLASS = make_material("V3_Car_Glass", (0.10, 0.19, 0.23), 0.35)
MAT_TIRE = make_material("V3_Tire", (0.025, 0.025, 0.03), 0.95)

# ============================================================
# 5. CONTROLLER
# ============================================================

controller = bpy.data.objects.new(CONTROLLER_NAME, None)
parking_col.objects.link(controller)
controller.empty_display_type = 'PLAIN_AXES'
controller.empty_display_size = 1.0
controller.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
controller.scale = (PARKING_SCALE, PARKING_SCALE, PARKING_SCALE)

def register_object(obj):
    """Parent every generated object to the single scale controller."""
    if obj.name not in parking_col.objects:
        parking_col.objects.link(obj)
    obj.parent = controller
    # Keep the parent inverse at identity so the controller's 0.25 scale
    # and position are inherited by every generated child.
    obj.matrix_parent_inverse = Matrix.Identity(4)
    return obj

def make_box(name, location, dimensions, material, bevel=0.0):
    """Create a cuboid using local coordinates, then parent to controller."""
    x, y, z = location
    dx, dy, dz = dimensions
    verts = [
        (-dx/2, -dy/2, -dz/2), ( dx/2, -dy/2, -dz/2),
        ( dx/2,  dy/2, -dz/2), (-dx/2,  dy/2, -dz/2),
        (-dx/2, -dy/2,  dz/2), ( dx/2, -dy/2,  dz/2),
        ( dx/2,  dy/2,  dz/2), (-dx/2,  dy/2,  dz/2),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2),
        (2, 6, 7, 3), (4, 0, 3, 7),
    ]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    parking_col.objects.link(obj)
    obj.location = (x, y, z)
    register_object(obj)

    if bevel > 0:
        mod = obj.modifiers.new("Soft_Edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj

def make_text(name, body, location, size, material, rotation_z=0.0):
    curve = bpy.data.curves.new(name + "_Font", type='FONT')
    curve.body = body
    curve.size = size
    curve.extrude = 0.002
    obj = bpy.data.objects.new(name, curve)
    parking_col.objects.link(obj)
    obj.location = location
    obj.rotation_euler[2] = rotation_z
    obj.data.materials.append(material)
    register_object(obj)
    return obj

def make_arrow(name, x, y, z, direction=1, size=0.8, material=None):
    """Flat arrow pointing along +X or -X."""
    if material is None:
        material = MAT_ROUTE
    shaft_len = size * 0.62
    shaft_w = size * 0.16
    head_len = size * 0.38
    head_w = size * 0.58
    cx = x
    if direction >= 0:
        points = [
            (-shaft_len/2, -shaft_w/2), (head_len/2, -shaft_w/2),
            (head_len/2, -head_w/2), (size/2, 0),
            (head_len/2, head_w/2), (head_len/2, shaft_w/2),
            (-shaft_len/2, shaft_w/2)
        ]
    else:
        points = [
            (shaft_len/2, -shaft_w/2), (-head_len/2, -shaft_w/2),
            (-head_len/2, -head_w/2), (-size/2, 0),
            (-head_len/2, head_w/2), (-head_len/2, shaft_w/2),
            (shaft_len/2, shaft_w/2)
        ]
    verts = [(px, py, 0) for px, py in points]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], [tuple(range(len(verts)))])
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    parking_col.objects.link(obj)
    obj.location = (cx, y, z)
    register_object(obj)
    return obj

# ============================================================
# 6. PARKING GROUND AND PERIMETER
# ============================================================

make_box(
    "Parking_Ground_V3",
    (0, 0, -GROUND_THICKNESS/2),
    (LOT_WIDTH, LOT_DEPTH, GROUND_THICKNESS),
    MAT_ASPHALT,
    bevel=0.06
)

# Green perimeter strips / curbs
curb_z = CURB_HEIGHT / 2
make_box("Curb_Left", (-LOT_WIDTH/2 + CURB_WIDTH/2, 0, curb_z),
         (CURB_WIDTH, LOT_DEPTH, CURB_HEIGHT), MAT_CURB, 0.025)
make_box("Curb_Right", (LOT_WIDTH/2 - CURB_WIDTH/2, 0, curb_z),
         (CURB_WIDTH, LOT_DEPTH, CURB_HEIGHT), MAT_CURB, 0.025)

for label, y in [("Upper", LOT_DEPTH/2 - CURB_WIDTH/2),
                 ("Lower", -LOT_DEPTH/2 + CURB_WIDTH/2)]:
    make_box("Curb_" + label, (0, y, curb_z),
             (LOT_WIDTH, CURB_WIDTH, CURB_HEIGHT), MAT_CURB, 0.025)

# ============================================================
# 7. PARKING SPACE LINES
# ============================================================

line_z = LINE_HEIGHT / 2 + 0.012
slot_start_x = -SLOTS_PER_ROW * SLOT_WIDTH / 2
slot_end_x = SLOTS_PER_ROW * SLOT_WIDTH / 2

for row_name, row_y in [("A", ROW_A_Y), ("B", ROW_B_Y)]:
    y_inner = row_y - (SLOT_DEPTH/2 if row_y > 0 else -SLOT_DEPTH/2)
    y_outer = row_y + (SLOT_DEPTH/2 if row_y > 0 else -SLOT_DEPTH/2)

    # Boundary line at the back of the row
    outer_y = row_y + (SLOT_DEPTH/2 if row_y > 0 else -SLOT_DEPTH/2)
    make_box(
        f"Row_{row_name}_Back_Line",
        (0, outer_y, line_z),
        (SLOTS_PER_ROW * SLOT_WIDTH, LINE_WIDTH, LINE_HEIGHT),
        MAT_LINE
    )

    # Individual stall divider lines
    for i in range(SLOTS_PER_ROW + 1):
        x = slot_start_x + i * SLOT_WIDTH
        make_box(
            f"Row_{row_name}_Slot_Line_{i+1:02d}",
            (x, row_y, line_z),
            (LINE_WIDTH, SLOT_DEPTH, LINE_HEIGHT),
            MAT_LINE
        )

# ============================================================
# 8. CENTRAL DRIVING AISLE AND ROUTE MARKINGS
# ============================================================

aisle_z = 0.018

# Dashed center line in the driving aisle
dash_length = max(0.45, (slot_end_x - slot_start_x) / (AISLE_DASH_COUNT * 2.0))
usable_width = slot_end_x - slot_start_x
for i in range(AISLE_DASH_COUNT):
    x = -usable_width/2 + (i + 0.5) * usable_width / AISLE_DASH_COUNT
    make_box(
        f"Aisle_Center_Dash_{i+1:02d}",
        (x, 0, aisle_z),
        (dash_length, LINE_WIDTH, LINE_HEIGHT),
        MAT_LINE
    )

# Yellow route guide: continuous segmented line with directional arrows
if ADD_ROUTE_LINE:
    route_y = 0.0
    route_z = 0.035
    route_segments = max(12, SLOTS_PER_ROW)
    seg_len = usable_width / route_segments
    for i in range(route_segments):
        x = -usable_width/2 + (i + 0.5) * seg_len
        make_box(
            f"Driving_Route_Segment_{i+1:02d}",
            (x, route_y, route_z),
            (seg_len * 0.55, 0.075, 0.012),
            MAT_ROUTE
        )

if ADD_DIRECTION_ARROWS:
    arrow_count = max(3, SLOTS_PER_ROW // 3)
    for i in range(arrow_count):
        x = -usable_width/2 + (i + 1) * usable_width/(arrow_count + 1)
        make_arrow(
            f"Driving_Direction_Arrow_{i+1:02d}",
            x, 0, 0.055, direction=1, size=0.75, material=MAT_ROUTE
        )

# Entry / exit zones at opposite ends of the aisle
entry_x = -LOT_WIDTH/2 + 0.45
exit_x = LOT_WIDTH/2 - 0.45
make_box("Entry_Marking", (entry_x, 0, 0.035),
         (0.10, AISLE_WIDTH * 0.72, 0.015), MAT_ROUTE)
make_box("Exit_Marking", (exit_x, 0, 0.035),
         (0.10, AISLE_WIDTH * 0.72, 0.015), MAT_ROUTE)

if ADD_ENTRY_EXIT_LABELS:
    make_text("Entry_Label", "ENTRY", (entry_x + 0.20, -0.65, 0.07),
              0.72, MAT_TEXT, math.pi/2)
    make_text("Exit_Label", "EXIT", (exit_x - 0.85, 0.65, 0.07),
              0.72, MAT_TEXT, math.pi/2)

# ============================================================
# 9. VEHICLES AND OCCUPANCY GROUND TRUTH
# ============================================================

slot_records = []
car_index = 0

def create_car(slot_id, x, y, row_name):
    global car_index
    car_index += 1
    body_mat = MAT_CAR_BLUE if car_index % 2 else MAT_CAR_RED
    body_w = 1.62
    body_l = 3.65
    body_h = 0.62
    wheel_w = 0.18
    wheel_h = 0.42

    make_box(
        f"Car_{car_index:03d}_Body",
        (x, y, 0.46),
        (body_w, body_l, body_h),
        body_mat,
        bevel=0.16
    )
    make_box(
        f"Car_{car_index:03d}_Cabin",
        (x, y, 0.91),
        (body_w * 0.82, body_l * 0.48, 0.42),
        MAT_GLASS,
        bevel=0.12
    )

    # Four simplified wheels on the sides
    for side, wx in [("L", -body_w/2), ("R", body_w/2)]:
        for end, wy in [("F", -body_l*0.32), ("B", body_l*0.32)]:
            make_box(
                f"Car_{car_index:03d}_Wheel_{side}_{end}",
                (x + wx, y + wy, 0.25),
                (wheel_w, 0.62, wheel_h),
                MAT_TIRE,
                bevel=0.035
            )

for row_name, row_y in [("A", ROW_A_Y), ("B", ROW_B_Y)]:
    for i in range(SLOTS_PER_ROW):
        slot_id = f"{row_name}{i+1:02d}"
        x = slot_start_x + (i + 0.5) * SLOT_WIDTH
        occupied = random.random() < OCCUPANCY_RATE

        # Cars sit inside the marked stall, not in the driving aisle.
        if CREATE_CARS and occupied:
            create_car(slot_id, x, row_y, row_name)

        # Approximate center of each slot in controller-local coordinates.
        slot_records.append({
            "slot_id": slot_id,
            "row": row_name,
            "slot_index": i + 1,
            "center_x_local": x,
            "center_y_local": row_y,
            "occupied": int(occupied),
            "center_x_world": ORIGIN_X + x * PARKING_SCALE,
            "center_y_world": ORIGIN_Y + row_y * PARKING_SCALE,
            "slot_width_world": SLOT_WIDTH * PARKING_SCALE,
            "slot_depth_world": SLOT_DEPTH * PARKING_SCALE,
        })

# ============================================================
# 10. LABELS FOR ROWS AND AISLE
# ============================================================

make_text("Aisle_Label", "DRIVING AISLE  -  FOLLOW ARROWS",
          (-2.8, -0.42, 0.075), 0.48, MAT_TEXT)

# ============================================================
# 11. EXPORT CSV
# ============================================================

if EXPORT_CSV:
    try:
        csv_path = bpy.path.abspath("//" + CSV_FILENAME)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(slot_records[0].keys()))
            writer.writeheader()
            writer.writerows(slot_records)
        print("[Parking Generator] CSV exported:", csv_path)
    except Exception as exc:
        print("[Parking Generator] CSV export failed:", exc)

# ============================================================
# 12. SELECT CONTROLLER AND REPORT
# ============================================================

bpy.ops.object.select_all(action='DESELECT')
controller.select_set(True)
bpy.context.view_layer.objects.active = controller

print("\n========== PARKING LOT V3 CREATED ==========")
print("Collection:", COLLECTION_NAME)
print("Controller:", CONTROLLER_NAME)
print("Rows:", NUM_ROWS)
print("Spaces per row:", SLOTS_PER_ROW)
print("Total parking spaces:", NUM_ROWS * SLOTS_PER_ROW)
print("Occupied spaces:", sum(r["occupied"] for r in slot_records))
print("Local lot size (m):", round(LOT_WIDTH, 2), "x", round(LOT_DEPTH, 2))
print("Overall scale:", PARKING_SCALE)
print("World lot size (m):",
      round(LOT_WIDTH * PARKING_SCALE, 2), "x",
      round(LOT_DEPTH * PARKING_SCALE, 2))
print("Controller location:", tuple(controller.location))
print("All generated objects are parented to the controller.")
print("============================================\n")
