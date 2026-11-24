# Blender 5.3.0 - Parking lot generator v2.0
# Run from Blender 5.3.0: Scripting > Open this file > Run Script.
# v2.0: scale, X/Y/Z position, slot count, road markings, cars and CSV
# are controlled from the USER SETTINGS section below.
# Creates a new generated parking lot; does not use imported parking meshes.
# Exports parking_slots_ground_truth.csv with WORLD coordinates.

import bpy
import csv
import os
import random
from mathutils import Vector

# ============================================================
# 1. USER SETTINGS - EDIT THESE VALUES
# ============================================================
NUM_ROWS = 2                 # Two rows, as selected
SLOTS_PER_ROW = 4            # Spaces in EACH row; total = 2 * this value
SLOT_WIDTH = 2.50            # Local-space width of each parking space
SLOT_DEPTH = 5.00            # Local-space depth of each parking space
AISLE_WIDTH = 6.00           # Central driving aisle

PARKING_SCALE = 0.25         # Previously tested and selected scale
ORIGIN_X = 0.0               # Negative = move left; positive = move right
ORIGIN_Y = 0.0               # Negative = move down; positive = move up
ORIGIN_Z = 0.0               # Height adjustment

SIDE_MARGIN = 1.20
END_MARGIN = 1.00
GROUND_THICKNESS = 0.12
OCCUPANCY_RATE = 0.35
RANDOM_SEED = 21
LINE_WIDTH = 0.045
LINE_HEIGHT = 0.018
AISLE_DASH_COUNT = 7
ADD_DIRECTION_ARROWS = True
ADD_ENTRY_EXIT_LABELS = True

COLLECTION_NAME = "Generated_Parking"
CONTROLLER_NAME = "Parking_Lot_Scale_Controller"
CSV_FILENAME = "parking_slots_ground_truth.csv"

# ============================================================
# 2. MATERIALS
# ============================================================
def make_material(name, color, roughness=0.82):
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

MAT_ASPHALT = make_material("Parking_Asphalt", (0.22, 0.27, 0.32))
MAT_LINE = make_material("Parking_Marking_White", (0.92, 0.94, 0.91))
MAT_ARROW = make_material("Road_Arrow_White", (0.98, 0.98, 0.93))
MAT_BORDER = make_material("Parking_Border", (0.16, 0.20, 0.22))
MAT_CAR_BLUE = make_material("Vehicle_Blue", (0.035, 0.22, 0.48))
MAT_CAR_WHITE = make_material("Vehicle_White", (0.78, 0.82, 0.84))
MAT_CAR_RED = make_material("Vehicle_Red", (0.55, 0.055, 0.035))
MAT_GLASS = make_material("Vehicle_Glass", (0.055, 0.12, 0.16))
MAT_GREEN = make_material("Roadside_Green", (0.16, 0.34, 0.16))

# ============================================================
# 3. RESET ONLY THE PREVIOUS GENERATED COLLECTION
# ============================================================
old_col = bpy.data.collections.get(COLLECTION_NAME)
if old_col:
    for obj in list(old_col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(old_col)

parking_col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(parking_col)

# Empty controller parents every generated object.
ctrl_mesh = bpy.data.meshes.new(CONTROLLER_NAME + "_Mesh")
ctrl = bpy.data.objects.new(CONTROLLER_NAME, ctrl_mesh)
parking_col.objects.link(ctrl)
# Apply global position and uniform scale from USER SETTINGS.
ctrl.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
ctrl.scale = (PARKING_SCALE, PARKING_SCALE, PARKING_SCALE)

# ============================================================
# 4. GEOMETRY HELPERS
# ============================================================
def link_to_parking(obj):
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    parking_col.objects.link(obj)
    obj.parent = ctrl
    return obj


def make_box(name, loc, dims, material, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    link_to_parking(obj)
    obj.location = loc
    if material:
        obj.data.materials.append(material)
    if bevel > 0:
        mod = obj.modifiers.new("Soft_Edges", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj


def make_flat_line(name, x1, y1, x2, y2, width, z, material):
    dx, dy = x2 - x1, y2 - y1
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 0:
        return None
    obj = make_box(name, ((x1+x2)/2, (y1+y2)/2, z),
                   (length, width, LINE_HEIGHT), material)
    import math
    obj.rotation_euler[2] = math.atan2(dy, dx)
    return obj


def make_arrow(name, cx, cy, direction="UP", length=1.35, width=0.72,
               z=0.095, material=MAT_ARROW):
    half_w = width / 2
    stem_w = width * 0.30
    stem_len = length * 0.52
    pts = [(-stem_w/2, -length/2), (stem_w/2, -length/2),
           (stem_w/2, -length/2+stem_len), (half_w, -length/2+stem_len),
           (0, length/2), (-half_w, -length/2+stem_len),
           (-stem_w/2, -length/2+stem_len)]
    if direction == "DOWN":
        pts = [(x, -y) for x, y in pts]
    elif direction == "LEFT":
        pts = [(-y, x) for x, y in pts]
    elif direction == "RIGHT":
        pts = [(y, -x) for x, y in pts]
    verts = [(cx+x, cy+y, z) for x, y in pts]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], [tuple(range(len(verts)))])
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    parking_col.objects.link(obj)
    obj.parent = ctrl
    return obj


def make_text(name, body, loc, size=0.62, material=MAT_ARROW):
    curve = bpy.data.curves.new(name + "_Font", type="FONT")
    curve.body = body
    curve.size = size
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    parking_col.objects.link(obj)
    obj.parent = ctrl
    obj.location = loc
    curve.materials.append(material)
    return obj

# ============================================================
# 5. CALCULATE DIMENSIONS
# ============================================================
if NUM_ROWS != 2:
    raise ValueError("This generator is configured for exactly 2 rows.")
if SLOTS_PER_ROW < 1:
    raise ValueError("SLOTS_PER_ROW must be at least 1.")
if not 0.0 <= OCCUPANCY_RATE <= 1.0:
    raise ValueError("OCCUPANCY_RATE must be between 0 and 1.")
if PARKING_SCALE <= 0:
    raise ValueError("PARKING_SCALE must be greater than zero.")

random.seed(RANDOM_SEED)
row_width = SLOTS_PER_ROW * SLOT_WIDTH
ground_width = row_width + 2 * SIDE_MARGIN
ground_length = 2 * SLOT_DEPTH + AISLE_WIDTH + 2 * END_MARGIN
row1_y = -(AISLE_WIDTH/2 + SLOT_DEPTH/2)
row2_y = +(AISLE_WIDTH/2 + SLOT_DEPTH/2)

# ============================================================
# 6. PARKING SURFACE AND PERIMETER
# ============================================================
make_box("Parking_Ground", (0, 0, -GROUND_THICKNESS/2),
         (ground_width, ground_length, GROUND_THICKNESS), MAT_ASPHALT, 0.06)

for sx in (-ground_width/2, ground_width/2):
    make_box("Parking_Perimeter_Border", (sx, 0, 0.025),
             (0.10, ground_length, 0.05), MAT_BORDER)
for sy in (-ground_length/2, ground_length/2):
    make_box("Parking_Perimeter_Border", (0, sy, 0.025),
             (ground_width, 0.10, 0.05), MAT_BORDER)

# ============================================================
# 7. TWO ROWS OF PARKING STALLS
# ============================================================
slot_records = []
slot_line_z = 0.055
for row_index, row_y in enumerate((row1_y, row2_y), start=1):
    y_min, y_max = row_y-SLOT_DEPTH/2, row_y+SLOT_DEPTH/2
    for boundary in range(SLOTS_PER_ROW+1):
        x = -row_width/2 + boundary*SLOT_WIDTH
        make_flat_line(f"Row_{row_index}_Slot_Line_{boundary+1:02d}",
                       x, y_min, x, y_max, LINE_WIDTH, slot_line_z, MAT_LINE)
    # Outer end lines of each row make the stalls visually closed.
    for x in (-row_width/2, row_width/2):
        make_flat_line(f"Row_{row_index}_End_Line", x, y_min, x, y_max,
                       LINE_WIDTH, slot_line_z, MAT_LINE)
    for slot_index in range(SLOTS_PER_ROW):
        x = -row_width/2 + (slot_index+0.5)*SLOT_WIDTH
        slot_records.append({
            "slot_id": f"R{row_index}_S{slot_index+1:02d}",
            "row": row_index,
            "index": slot_index+1,
            "local_x": x,
            "local_y": row_y,
            "local_z": 0.06,
            "width": SLOT_WIDTH,
            "depth": SLOT_DEPTH,
            "occupied": int(random.random() < OCCUPANCY_RATE),
        })

# ============================================================
# 8. CENTRAL ROAD: DASHED LINE, EDGE LINES AND ARROWS
# ============================================================
dash_length = 0.55
dash_gap = 0.34
pattern_length = AISLE_DASH_COUNT*dash_length + (AISLE_DASH_COUNT-1)*dash_gap
dash_start = -pattern_length/2
for i in range(AISLE_DASH_COUNT):
    y1 = dash_start + i*(dash_length+dash_gap)
    make_flat_line(f"Aisle_Center_Dash_{i+1:02d}", 0, y1, 0, y1+dash_length,
                   0.065, 0.075, MAT_LINE)

for x in (-AISLE_WIDTH*0.42, AISLE_WIDTH*0.42):
    make_flat_line("Aisle_Edge_Marking", x, -AISLE_WIDTH/2+0.15,
                   x, AISLE_WIDTH/2-0.15, 0.035, 0.065, MAT_LINE)

if ADD_DIRECTION_ARROWS:
    # One-way flow from the lower entrance towards the upper exit (+Y).
    make_arrow("Aisle_Direction_Arrow_1", 0, -0.70, "UP")
    make_arrow("Aisle_Direction_Arrow_2", 0, 0.80, "UP")

if ADD_ENTRY_EXIT_LABELS:
    make_text("Entry_Label", "ENTRY", (0, -ground_length/2+0.38, 0.085), 0.58)
    make_text("Exit_Label", "EXIT", (0, ground_length/2-0.38, 0.085), 0.58)
    make_arrow("Entry_Approach_Arrow", 0, -ground_length/2+1.15,
               "UP", 0.85, 0.52)
    make_arrow("Exit_Direction_Arrow", 0, ground_length/2-1.15,
               "UP", 0.85, 0.52)

# ============================================================
# 9. VEHICLES IN OCCUPIED STALLS
# ============================================================
car_materials = [MAT_CAR_BLUE, MAT_CAR_WHITE, MAT_CAR_RED]
for rec in slot_records:
    if not rec["occupied"]:
        continue
    x, y = rec["local_x"], rec["local_y"]
    car_w, car_l, body_h = SLOT_WIDTH*0.68, SLOT_DEPTH*0.76, 1.15
    make_box(f"Car_{rec['slot_id']}_Body", (x, y, 0.06+body_h/2),
             (car_w, car_l, body_h), random.choice(car_materials), 0.12)
    make_box(f"Car_{rec['slot_id']}_Roof", (x, y, 0.06+body_h+0.27),
             (car_w*0.78, car_l*0.48, 0.48), MAT_GLASS, 0.10)

# ============================================================
# 10. SIDE GREEN STRIPS
# ============================================================
for x in (-ground_width/2+0.28, ground_width/2-0.28):
    make_box("Roadside_Green_Strip", (x, 0, 0.045),
             (0.30, ground_length-0.45, 0.07), MAT_GREEN, 0.04)

# ============================================================
# 11. EXPORT GROUND TRUTH CSV USING WORLD-SPACE CENTRES
# ============================================================
bpy.context.view_layer.update()
output_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ""
if not output_dir:
    output_dir = os.path.join(os.path.expanduser("~"), "Desktop")
csv_path = os.path.join(output_dir, CSV_FILENAME)

fields = ["slot_id", "row", "index", "center_x", "center_y", "center_z",
          "local_center_x", "local_center_y", "local_center_z",
          "width_local", "depth_local", "width_world", "depth_world", "occupied"]
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for rec in slot_records:
        local = Vector((rec["local_x"], rec["local_y"], rec["local_z"]))
        world = ctrl.matrix_world @ local
        writer.writerow({
            "slot_id": rec["slot_id"], "row": rec["row"], "index": rec["index"],
            "center_x": round(world.x, 6), "center_y": round(world.y, 6),
            "center_z": round(world.z, 6),
            "local_center_x": round(rec["local_x"], 6),
            "local_center_y": round(rec["local_y"], 6),
            "local_center_z": round(rec["local_z"], 6),
            "width_local": rec["width"], "depth_local": rec["depth"],
            "width_world": round(rec["width"]*PARKING_SCALE, 6),
            "depth_world": round(rec["depth"]*PARKING_SCALE, 6),
            "occupied": rec["occupied"],
        })

# ============================================================
# 12. SELECT CONTROLLER AND PRINT SUMMARY
# ============================================================
bpy.ops.object.select_all(action="DESELECT")
ctrl.select_set(True)
bpy.context.view_layer.objects.active = ctrl

print("\n========== PARKING LOT GENERATED ==========")
print(f"Rows: {NUM_ROWS}; spaces per row: {SLOTS_PER_ROW}; total: {len(slot_records)}")
print(f"Scale: {PARKING_SCALE}; origin: X={ORIGIN_X}, Y={ORIGIN_Y}, Z={ORIGIN_Z}")
print(f"Local ground size: {ground_width:.2f} x {ground_length:.2f}")
print(f"World ground size: {ground_width*PARKING_SCALE:.2f} x {ground_length*PARKING_SCALE:.2f}")
print(f"Ground truth CSV: {csv_path}")
print("===========================================\n")
