import bpy
import random
import math

# ============================================================
# Blender 5.3.0 - Procedural Parking Lot Generator
# Recommended setup:
#   Keep the existing Sketchfab building.
#   Generate a separate 40-slot parking area.
#   Two rows, 20 slots per row, with a central driving aisle.
# ============================================================

# -------------------------
# 1. USER CONFIGURATION
# -------------------------

# Move the generated parking lot to align it with your existing building.
# Start with (0, 0). After generation, adjust these two values if needed.
ORIGIN_X = 0.0
ORIGIN_Y = 0.0

SLOTS_PER_ROW = 20
SLOT_WIDTH = 2.5       # meters
SLOT_DEPTH = 5.0       # meters
AISLE_WIDTH = 7.0      # meters

# Random vehicle occupancy. Example: 0.35 means about 35% of slots occupied.
RANDOM_OCCUPANCY_RATE = 0.35
RANDOM_SEED = 21

# Show simple proxy cars. These are placeholders, not realistic vehicle assets.
CREATE_PROXY_CARS = True

# Re-running the script removes and rebuilds only this generated collection.
GENERATED_COLLECTION_NAME = "Python_Parking_Lot"

# -------------------------
# 2. CLEAN OLD GENERATED SCENE
# -------------------------

old_collection = bpy.data.collections.get(GENERATED_COLLECTION_NAME)
if old_collection:
    for obj in list(old_collection.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(old_collection)

parking_collection = bpy.data.collections.new(GENERATED_COLLECTION_NAME)
bpy.context.scene.collection.children.link(parking_collection)

random.seed(RANDOM_SEED)

# -------------------------
# 3. MATERIALS
# -------------------------

def make_material(name, color, roughness=0.8):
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

MAT_ASPHALT = make_material("PL_Asphalt", (0.12, 0.14, 0.16))
MAT_LINE = make_material("PL_Parking_Line", (0.92, 0.94, 0.90))
MAT_ROAD = make_material("PL_Road_Marking", (0.95, 0.95, 0.88))
MAT_SOIL = make_material("PL_Garden_Soil", (0.20, 0.13, 0.08))
MAT_GRASS = make_material("PL_Garden_Grass", (0.12, 0.30, 0.10))
MAT_SHRUB = make_material("PL_Shrub", (0.20, 0.42, 0.12))
MAT_TIRE = make_material("PL_Tire", (0.025, 0.025, 0.03))
MAT_GLASS = make_material("PL_Car_Glass", (0.08, 0.16, 0.20), 0.35)
CAR_MATERIALS = [
    make_material("PL_Car_White", (0.78, 0.80, 0.82), 0.35),
    make_material("PL_Car_Blue", (0.06, 0.20, 0.42), 0.35),
    make_material("PL_Car_Red", (0.48, 0.06, 0.045), 0.35),
    make_material("PL_Car_Silver", (0.40, 0.43, 0.46), 0.35),
    make_material("PL_Car_Black", (0.035, 0.04, 0.05), 0.35),
]

# -------------------------
# 4. OBJECT HELPERS
# -------------------------

def link_to_parking_collection(obj):
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    parking_collection.objects.link(obj)
    return obj

def world_location(x, y, z):
    return (x + ORIGIN_X, y + ORIGIN_Y, z)

def make_box(name, x, y, z, sx, sy, sz, material, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=world_location(x, y, z))
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material:
        obj.data.materials.append(material)
    if bevel > 0:
        mod = obj.modifiers.new("Small_Edge_Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return link_to_parking_collection(obj)

def make_cylinder(name, x, y, z, radius, depth, material, rotation=None):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=12,
        radius=radius,
        depth=depth,
        location=world_location(x, y, z)
    )
    obj = bpy.context.object
    obj.name = name
    if rotation:
        obj.rotation_euler = rotation
    if material:
        obj.data.materials.append(material)
    return link_to_parking_collection(obj)

# -------------------------
# 5. PARKING LOT DIMENSIONS
# -------------------------

total_length = SLOTS_PER_ROW * SLOT_WIDTH
half_length = total_length / 2.0
half_aisle = AISLE_WIDTH / 2.0

# Two parking rows face the central driving aisle.
upper_inner = half_aisle
upper_outer = upper_inner + SLOT_DEPTH
lower_inner = -half_aisle
lower_outer = lower_inner - SLOT_DEPTH

parking_center_y = (upper_outer + lower_outer) / 2.0
parking_total_width = SLOT_DEPTH * 2 + AISLE_WIDTH

# Ground includes a margin for landscaping.
ground_length = total_length + 4.0
ground_width = parking_total_width + 5.0

# -------------------------
# 6. ASPHALT GROUND
# -------------------------

make_box(
    "Parking_Ground",
    0, parking_center_y, -0.18,
    ground_length, ground_width, 0.36,
    MAT_ASPHALT,
    bevel=0.05
)

# Central aisle is a visual road surface on the same ground plane.
make_box(
    "Central_Driving_Aisle",
    0, 0, 0.012,
    total_length, AISLE_WIDTH, 0.025,
    MAT_ASPHALT
)

# -------------------------
# 7. PARKING SPACE LINES + SLOT IDS
# -------------------------

slot_records = []

for row_name, inner_y, outer_y in [
    ("A", upper_inner, upper_outer),
    ("B", lower_inner, lower_outer),
]:
    slot_center_y = (inner_y + outer_y) / 2.0

    for index in range(SLOTS_PER_ROW):
        x_left = -half_length + index * SLOT_WIDTH
        x_right = x_left + SLOT_WIDTH
        x_center = (x_left + x_right) / 2.0

        slot_id = f"{row_name}_{index + 1:02d}"

        # Side boundary lines. Each line runs from aisle edge to outer edge.
        make_box(
            f"Line_{slot_id}_L",
            x_left, slot_center_y, 0.035,
            0.055, SLOT_DEPTH, 0.035,
            MAT_LINE
        )

        # The final boundary closes the row.
        if index == SLOTS_PER_ROW - 1:
            make_box(
                f"Line_{row_name}_End",
                x_right, slot_center_y, 0.035,
                0.055, SLOT_DEPTH, 0.035,
                MAT_LINE
            )

        # Store world-space slot center and metadata for later AI labels.
        slot_records.append({
            "slot_id": slot_id,
            "row": row_name,
            "index": index + 1,
            "center_x": x_center + ORIGIN_X,
            "center_y": slot_center_y + ORIGIN_Y,
            "center_z": 0.05,
            "width": SLOT_WIDTH,
            "depth": SLOT_DEPTH,
            "occupied": False,
        })

# -------------------------
# 8. FLOWER BEDS / LANDSCAPING
#    Both: perimeter green strips + small garden islands.
# -------------------------

garden_y_top = upper_outer + 1.15
garden_y_bottom = lower_outer - 1.15

# Long flowerbeds outside the two parking rows.
for name, y in [
    ("Garden_Perimeter_Upper", garden_y_top),
    ("Garden_Perimeter_Lower", garden_y_bottom),
]:
    make_box(name + "_Soil", 0, y, 0.04, total_length - 1.0, 1.0, 0.18, MAT_SOIL, 0.08)
    make_box(name + "_Grass", 0, y, 0.14, total_length - 1.2, 0.82, 0.08, MAT_GRASS, 0.05)

    # Repeated low shrubs.
    for i in range(0, SLOTS_PER_ROW, 2):
        shrub_x = -half_length + (i + 0.5) * SLOT_WIDTH
        make_box(
            f"{name}_Shrub_{i+1:02d}",
            shrub_x, y, 0.30,
            0.55, 0.38, 0.28,
            MAT_SHRUB,
            bevel=0.10
        )

# Small landscaped islands at both ends of the aisle.
for side, x in [("Left", -half_length - 1.0), ("Right", half_length + 1.0)]:
    make_box(
        f"Garden_Island_{side}_Soil",
        x, 0, 0.05,
        1.0, 3.2, 0.18,
        MAT_SOIL,
        bevel=0.12
    )
    make_box(
        f"Garden_Island_{side}_Grass",
        x, 0, 0.15,
        0.82, 3.0, 0.08,
        MAT_GRASS,
        bevel=0.10
    )

# -------------------------
# 9. SIMPLE ROAD MARKINGS
# -------------------------

# Dashed center guideline along the central aisle.
for i in range(10):
    x = -half_length + 2.5 + i * 5.0
    if x < half_length - 1.0:
        make_box(
            f"Aisle_Center_Dash_{i+1:02d}",
            x, 0, 0.045,
            1.2, 0.08, 0.025,
            MAT_ROAD
        )

# Direction arrows made from simple rectangular bars and arrow heads.
def make_arrow(name, x, y, direction=1):
    make_box(name + "_Shaft", x, y, 0.05, 0.9, 0.10, 0.025, MAT_ROAD)
    # A simple angled arrow head.
    bpy.ops.mesh.primitive_cube_add(size=1, location=world_location(x + direction * 0.42, y, 0.055))
    head = bpy.context.object
    head.name = name + "_Head"
    head.dimensions = (0.28, 0.10, 0.025)
    head.rotation_euler[2] = math.radians(35 if direction == 1 else 145)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    head.data.materials.append(MAT_ROAD)
    link_to_parking_collection(head)

make_arrow("Aisle_Arrow_1", -half_length + 5.0, 1.6, 1)
make_arrow("Aisle_Arrow_2",  half_length - 5.0, -1.6, -1)

# -------------------------
# 10. SIMPLE PROXY VEHICLES
# -------------------------

def make_proxy_car(slot, material, car_number):
    x = slot["center_x"] - ORIGIN_X
    y = slot["center_y"] - ORIGIN_Y

    # Cars are oriented along the parking-space depth (Y direction).
    make_box(
        f"Car_{car_number:03d}_Body",
        x, y, 0.62,
        1.75, 4.05, 0.95,
        material,
        bevel=0.18
    )

    make_box(
        f"Car_{car_number:03d}_Cabin",
        x, y, 1.22,
        1.42, 2.05, 0.48,
        MAT_GLASS,
        bevel=0.16
    )

    # Four dark wheels, cylinders rotated so their axes point along X.
    for wheel_y in [y - 1.25, y + 1.25]:
        for wheel_x in [x - 0.91, x + 0.91]:
            make_cylinder(
                f"Car_{car_number:03d}_Wheel",
                wheel_x, wheel_y, 0.38,
                0.28, 0.16,
                MAT_TIRE,
                rotation=(0, math.radians(90), 0)
            )

if CREATE_PROXY_CARS:
    occupied_count = 0
    for slot in slot_records:
        slot["occupied"] = (random.random() < RANDOM_OCCUPANCY_RATE)
        if slot["occupied"]:
            occupied_count += 1
            make_proxy_car(slot, random.choice(CAR_MATERIALS), occupied_count)
else:
    occupied_count = 0

# -------------------------
# 11. EXPORT SLOT GROUND-TRUTH CSV
# -------------------------

import csv
import os

# Save beside the current .blend file.
if bpy.data.filepath:
    output_dir = os.path.dirname(bpy.data.filepath)
else:
    output_dir = os.path.expanduser("~/Desktop")

csv_path = os.path.join(output_dir, "parking_slots_ground_truth.csv")

with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
    fieldnames = [
        "slot_id", "row", "index",
        "center_x", "center_y", "center_z",
        "width", "depth", "occupied"
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    for record in slot_records:
        row = record.copy()
        row["occupied"] = int(row["occupied"])
        writer.writerow(row)

# -------------------------
# 12. FINISH / VIEWPORT
# -------------------------

# Select generated objects and frame them in the viewport.
bpy.ops.object.select_all(action="DESELECT")
for obj in parking_collection.objects:
    obj.select_set(True)

if bpy.context.view_layer.objects.active:
    bpy.context.view_layer.objects.active.select_set(False)

print("==============================================")
print("Parking lot generation completed.")
print(f"Slots: {len(slot_records)}")
print(f"Occupied slots: {occupied_count}")
print(f"Empty slots: {len(slot_records) - occupied_count}")
print(f"Ground-truth CSV: {csv_path}")
print("Generated collection:", GENERATED_COLLECTION_NAME)
print("==============================================")
