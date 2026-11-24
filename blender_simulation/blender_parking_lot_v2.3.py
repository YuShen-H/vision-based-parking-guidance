# Blender 5.3.0 - Procedural Parking Lot Generator v2.3
# Realistic horizontal parking lot for the existing building / park scene.
#
# Run:
#   Blender > Scripting workspace > open this file > Run Script
#
# Design:
#   - 2 rows x 14 spaces = 28 parking spaces
#   - Central two-way driving aisle with visible lane markings and arrows
#   - ENTRY / EXIT labels
#   - Asphalt, curbs, landscaped edges, shrubs, parked proxy cars
#   - All generated objects are parented to ONE scale/location controller
#   - Existing building and other scene objects are not deleted or modified
#
# Important:
#   - The generator only replaces its own "Generated_Parking_V2_3" collection.
#   - PARKING_SCALE = 0.25 preserves the previously selected overall scale.
#   - Assuming the building is on the +Y side, a more negative ORIGIN_Y moves
#     the parking lot farther forward/away from the building.

import bpy
import csv
import math
import os
import random
from mathutils import Vector

# ============================================================
# 1. USER SETTINGS
# ============================================================

# Parking-space layout
NUM_ROWS = 2
SLOTS_PER_ROW = 14
SLOT_WIDTH = 2.50           # meters, local generator units
SLOT_DEPTH = 5.00
AISLE_WIDTH = 6.00

# Overall placement and scale
PARKING_SCALE = 0.25
ORIGIN_X = 0.0
ORIGIN_Y = -2.00            # more negative = farther from building (+Y side)
ORIGIN_Z = 0.0

# Margins and construction
SIDE_MARGIN = 1.20
END_MARGIN = 1.00
GROUND_THICKNESS = 0.12
CURB_WIDTH = 0.22
CURB_HEIGHT = 0.12
CURB_GAP_AT_ENTRANCES = 3.5

# Road and marking appearance
LINE_WIDTH = 0.045
LINE_HEIGHT = 0.018
CENTER_DASH_LENGTH = 1.20
CENTER_DASH_GAP = 1.10
ARROW_LENGTH = 2.30
ARROW_WIDTH = 0.85

# Cars
CREATE_CARS = True
OCCUPANCY_RATE = 0.35
RANDOM_SEED = 21
CAR_WIDTH = 1.80
CAR_LENGTH = 4.30
CAR_HEIGHT = 1.45

# Landscaping
ADD_LANDSCAPING = True
LANDSCAPE_WIDTH = 0.85
SHRUB_SPACING = 1.15

# Output
COLLECTION_NAME = "Generated_Parking_V2_3"
CONTROLLER_NAME = "Parking_Lot_Controller_V2_3"
CSV_FILENAME = "parking_slots_ground_truth_v2_3.csv"

# ============================================================
# 2. MATERIALS
# ============================================================

def make_material(name, color, roughness=0.85, metallic=0.0):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat

MAT_ASPHALT = make_material("Parking_V23_Asphalt", (0.19, 0.22, 0.25))
MAT_LINE = make_material("Parking_V23_White_Marking", (0.92, 0.93, 0.88))
MAT_YELLOW = make_material("Parking_V23_Traffic_Yellow", (0.98, 0.68, 0.08))
MAT_CURB = make_material("Parking_V23_Concrete_Curb", (0.52, 0.55, 0.55))
MAT_GRASS = make_material("Parking_V23_Grass", (0.16, 0.32, 0.13))
MAT_SOIL = make_material("Parking_V23_Soil", (0.20, 0.13, 0.08))
MAT_SHRUB = make_material("Parking_V23_Shrub", (0.10, 0.25, 0.08))
MAT_BODY_BLUE = make_material("Parking_V23_Car_Blue", (0.035, 0.22, 0.48), 0.35, 0.25)
MAT_BODY_RED = make_material("Parking_V23_Car_Red", (0.55, 0.07, 0.045), 0.35, 0.2)
MAT_BODY_SILVER = make_material("Parking_V23_Car_Silver", (0.55, 0.60, 0.63), 0.32, 0.35)
MAT_GLASS = make_material("Parking_V23_Car_Glass", (0.035, 0.075, 0.10), 0.22, 0.25)
MAT_TIRE = make_material("Parking_V23_Tire", (0.018, 0.020, 0.022), 0.95)

# ============================================================
# 3. COLLECTION AND CONTROLLER
# ============================================================

old_col = bpy.data.collections.get(COLLECTION_NAME)
if old_col:
    for obj in list(old_col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(old_col)

parking_col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(parking_col)

controller = bpy.data.objects.new(CONTROLLER_NAME, None)
parking_col.objects.link(controller)
controller.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
controller.scale = (PARKING_SCALE, PARKING_SCALE, PARKING_SCALE)
controller.empty_display_type = 'CIRCLE'
controller.empty_display_size = 1.0
controller.show_in_front = True

def link_and_parent(obj):
    parking_col.objects.link(obj)
    obj.parent = controller
    obj.matrix_parent_inverse.identity()
    return obj

# ============================================================
# 4. GEOMETRY HELPERS
# All geometry is created in controller-local coordinates.
# ============================================================

def make_box(name, center, dims, material, bevel=0.0):
    x, y, z = center
    dx, dy, dz = (dims[0] / 2, dims[1] / 2, dims[2] / 2)

    verts = [
        (x-dx, y-dy, z-dz), (x+dx, y-dy, z-dz),
        (x+dx, y+dy, z-dz), (x-dx, y+dy, z-dz),
        (x-dx, y-dy, z+dz), (x+dx, y-dy, z+dz),
        (x+dx, y+dy, z+dz), (x-dx, y+dy, z+dz),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2),
        (2, 6, 7, 3), (3, 7, 4, 0),
    ]

    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    link_and_parent(obj)

    if bevel > 0:
        mod = obj.modifiers.new("Soft_Edges", 'BEVEL')
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = 'ANGLE'
        mod2 = obj.modifiers.new("Weighted_Normals", 'WEIGHTED_NORMAL')
    return obj

def make_cylinder(name, location, radius, depth, material, vertices=12):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    # Build cylinder around local Z; wheel helper rotates it to X when needed.
    verts = []
    faces = []
    for z in (-depth/2, depth/2):
        for i in range(vertices):
            a = 2 * math.pi * i / vertices
            verts.append((radius * math.cos(a), radius * math.sin(a), z))
    faces.append(tuple(range(vertices-1, -1, -1)))
    faces.append(tuple(range(vertices, 2*vertices)))
    for i in range(vertices):
        j = (i + 1) % vertices
        faces.append((i, j, vertices+j, vertices+i))
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    link_and_parent(obj)
    obj.location = location
    return obj

def make_uv_sphere(name, location, scale, material):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    link_and_parent(obj)
    obj.location = location
    obj.scale = scale
    # Use a low-poly ico sphere for lightweight landscaping.
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1, location=(0,0,0))
    temp = bpy.context.object
    mesh_new = temp.data.copy()
    bpy.data.objects.remove(temp, do_unlink=True)
    obj.data = mesh_new
    obj.data.materials.append(material)
    return obj

def make_text(name, body, location, size, material, rotation_z=0.0):
    curve = bpy.data.curves.new(name + "_Curve", type='FONT')
    curve.body = body
    curve.size = size
    curve.extrude = 0.003
    curve.bevel_depth = 0.001
    obj = bpy.data.objects.new(name, curve)
    link_and_parent(obj)
    obj.location = location
    obj.rotation_euler[2] = rotation_z
    obj.data.materials.append(material)
    return obj

def make_triangle_arrow(name, tip, direction, length, width, z, material):
    # Arrow polygon in XY plane. direction is a normalized 2D vector.
    dx, dy = direction
    px, py = -dy, dx
    bx = tip[0] - dx * length
    by = tip[1] - dy * length
    verts = [
        (tip[0], tip[1], z),
        (bx + px*width/2, by + py*width/2, z),
        (bx - px*width/2, by - py*width/2, z),
    ]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], [(0,1,2)])
    mesh.materials.append(material)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    link_and_parent(obj)
    return obj

# ============================================================
# 5. DIMENSIONS AND BASE
# ============================================================

total_width = SLOTS_PER_ROW * SLOT_WIDTH + 2 * SIDE_MARGIN
total_depth = 2 * SLOT_DEPTH + AISLE_WIDTH + 2 * END_MARGIN

x_min = -total_width / 2
x_max = total_width / 2
y_min = -total_depth / 2
y_max = total_depth / 2

z_ground = GROUND_THICKNESS / 2
z_mark = GROUND_THICKNESS + LINE_HEIGHT / 2 + 0.006
z_road = GROUND_THICKNESS + 0.012

make_box(
    "Parking_Asphalt_Base_V23",
    (0, 0, 0),
    (total_width, total_depth, GROUND_THICKNESS),
    MAT_ASPHALT,
    bevel=0.08
)

# Slightly raised concrete perimeter curbs. Leave gaps at both road entrances.
curb_z = GROUND_THICKNESS + CURB_HEIGHT / 2
make_box("Curb_Left", (x_min-CURB_WIDTH/2, 0, curb_z),
         (CURB_WIDTH, total_depth, CURB_HEIGHT), MAT_CURB, 0.04)
make_box("Curb_Right", (x_max+CURB_WIDTH/2, 0, curb_z),
         (CURB_WIDTH, total_depth, CURB_HEIGHT), MAT_CURB, 0.04)

# Front and rear curb segments, with entry/exit openings in the middle.
for side, yy in (("South", y_min-CURB_WIDTH/2), ("North", y_max+CURB_WIDTH/2)):
    half = (total_width - CURB_GAP_AT_ENTRANCES) / 2
    cx = (CURB_GAP_AT_ENTRANCES/2 + half/2)
    for sign in (-1, 1):
        make_box(f"Curb_{side}_{'L' if sign < 0 else 'R'}",
                 (sign*cx, yy, curb_z),
                 (half, CURB_WIDTH, CURB_HEIGHT), MAT_CURB, 0.04)

# ============================================================
# 6. PARKING SPACE MARKINGS AND GROUND-TRUTH CENTERS
# ============================================================

slot_records = []
aisle_half = AISLE_WIDTH / 2
row_centers = [
    -(aisle_half + SLOT_DEPTH/2),
    +(aisle_half + SLOT_DEPTH/2),
]

for row_index, cy in enumerate(row_centers, start=1):
    # Each parking bay opens toward the central driving aisle.
    if cy > 0:
        aisle_edge = aisle_half
        back_edge = aisle_half + SLOT_DEPTH
    else:
        aisle_edge = -aisle_half
        back_edge = -(aisle_half + SLOT_DEPTH)

    # White dividers at each slot boundary.
    for i in range(SLOTS_PER_ROW + 1):
        xx = x_min + SIDE_MARGIN + i * SLOT_WIDTH
        make_box(
            f"Parking_Line_R{row_index}_{i+1:02d}",
            (xx, (aisle_edge + back_edge)/2, z_mark),
            (LINE_WIDTH, SLOT_DEPTH, LINE_HEIGHT),
            MAT_LINE
        )

    # Back line closes the end of each parking bay.
    make_box(
        f"Parking_Back_Line_R{row_index}",
        (0, back_edge, z_mark),
        (SLOTS_PER_ROW*SLOT_WIDTH, LINE_WIDTH, LINE_HEIGHT),
        MAT_LINE
    )

    for slot_index in range(SLOTS_PER_ROW):
        cx = x_min + SIDE_MARGIN + (slot_index + 0.5) * SLOT_WIDTH
        slot_records.append({
            "slot_id": f"R{row_index:02d}_S{slot_index+1:02d}",
            "row": row_index,
            "slot": slot_index + 1,
            "center_x_local": cx,
            "center_y_local": cy,
            "world_x": ORIGIN_X + PARKING_SCALE * cx,
            "world_y": ORIGIN_Y + PARKING_SCALE * cy,
            "world_z": ORIGIN_Z,
            "width_local": SLOT_WIDTH,
            "depth_local": SLOT_DEPTH,
            "occupied": 0,
        })

# ============================================================
# 7. CENTRAL DRIVING AISLE AND DIRECTIONAL ROAD MARKINGS
# ============================================================

# Yellow edge guides define the central two-way aisle.
for side, yy in (("Aisle_Edge_South", -aisle_half+0.18),
                 ("Aisle_Edge_North", aisle_half-0.18)):
    make_box(side, (0, yy, z_road),
             (total_width-2*END_MARGIN, 0.055, 0.018), MAT_YELLOW)

# Broken centerline across the aisle, parallel to the long axis.
dash_count = max(4, int((total_width - 2*END_MARGIN) /
                        (CENTER_DASH_LENGTH + CENTER_DASH_GAP)))
usable = total_width - 2*END_MARGIN
step = usable / dash_count
for i in range(dash_count):
    xx = -usable/2 + (i+0.5)*step
    make_box(
        f"Aisle_Center_Dash_{i+1:02d}",
        (xx, 0, z_road+0.006),
        (min(CENTER_DASH_LENGTH, step*0.72), 0.055, 0.018),
        MAT_LINE
    )

# Direction arrows: two directions, repeated along the aisle.
arrow_x_positions = [-total_width*0.28, 0, total_width*0.28]
for i, xx in enumerate(arrow_x_positions, start=1):
    # Eastbound arrow in the upper half of the aisle.
    make_box(f"Route_East_Shaft_{i}", (xx, 1.15, z_road+0.012),
             (ARROW_LENGTH*0.72, 0.075, 0.018), MAT_YELLOW)
    make_triangle_arrow(f"Route_East_Head_{i}",
                        (xx+ARROW_LENGTH/2, 1.15),
                        (1,0), ARROW_LENGTH*0.38, ARROW_WIDTH*0.55,
                        z_road+0.025, MAT_YELLOW)

    # Westbound arrow in the lower half of the aisle.
    make_box(f"Route_West_Shaft_{i}", (xx, -1.15, z_road+0.012),
             (ARROW_LENGTH*0.72, 0.075, 0.018), MAT_LINE)
    make_triangle_arrow(f"Route_West_Head_{i}",
                        (xx-ARROW_LENGTH/2, -1.15),
                        (-1,0), ARROW_LENGTH*0.38, ARROW_WIDTH*0.55,
                        z_road+0.025, MAT_LINE)

# Entrance / exit labels and arrows near the left and right openings.
make_text("Entry_Label", "ENTRY", (-total_width/2+0.10, -aisle_half-0.65, z_road+0.03),
          0.62, MAT_YELLOW)
make_text("Exit_Label", "EXIT", (total_width/2-2.25, aisle_half+0.12, z_road+0.03),
          0.62, MAT_YELLOW)

make_triangle_arrow("Entry_Direction_Arrow",
                    (-total_width/2+1.1, 0), (1,0),
                    1.25, 0.75, z_road+0.04, MAT_YELLOW)
make_triangle_arrow("Exit_Direction_Arrow",
                    (total_width/2-1.1, 0), (1,0),
                    1.25, 0.75, z_road+0.04, MAT_YELLOW)

# ============================================================
# 8. LANDSCAPING
# ============================================================

if ADD_LANDSCAPING:
    # Narrow grass strips along the two long outer edges.
    grass_y = [
        y_min - LANDSCAPE_WIDTH/2 - 0.18,
        y_max + LANDSCAPE_WIDTH/2 + 0.18,
    ]
    for i, yy in enumerate(grass_y, start=1):
        make_box(f"Landscape_Grass_Border_{i}",
                 (0, yy, GROUND_THICKNESS/2+0.015),
                 (total_width-1.0, LANDSCAPE_WIDTH, 0.07),
                 MAT_GRASS, 0.08)

        # Low shrubs spaced evenly along each planted strip.
        count = max(3, int((total_width-2.0)/SHRUB_SPACING))
        for j in range(count):
            xx = -(total_width-2.0)/2 + j*((total_width-2.0)/(count-1))
            make_uv_sphere(
                f"Landscape_Shrub_{i}_{j+1:02d}",
                (xx, yy, GROUND_THICKNESS+0.10),
                (0.22, 0.22, 0.16),
                MAT_SHRUB
            )

# ============================================================
# 9. PARKED VEHICLE PROXIES
# ============================================================

if CREATE_CARS:
    random.seed(RANDOM_SEED)
    occupied_indices = set()
    target_count = round(len(slot_records) * OCCUPANCY_RATE)
    candidates = list(range(len(slot_records)))
    random.shuffle(candidates)
    occupied_indices = set(candidates[:target_count])

    body_materials = [MAT_BODY_BLUE, MAT_BODY_RED, MAT_BODY_SILVER]
    for idx, rec in enumerate(slot_records):
        if idx not in occupied_indices:
            continue

        rec["occupied"] = 1
        cx = rec["center_x_local"]
        cy = rec["center_y_local"]
        body_mat = body_materials[idx % len(body_materials)]

        # Keep a small clearance around the parking-space boundaries.
        car_w = min(CAR_WIDTH, SLOT_WIDTH-0.35)
        car_l = min(CAR_LENGTH, SLOT_DEPTH-0.45)
        base_z = GROUND_THICKNESS + CAR_HEIGHT*0.24

        make_box(
            f"Car_{rec['slot_id']}_Body",
            (cx, cy, base_z),
            (car_w, car_l, CAR_HEIGHT*0.48),
            body_mat, 0.16
        )
        make_box(
            f"Car_{rec['slot_id']}_Cabin",
            (cx, cy-0.10, base_z+CAR_HEIGHT*0.50),
            (car_w*0.78, car_l*0.48, CAR_HEIGHT*0.38),
            MAT_GLASS, 0.12
        )

        # Four low-poly wheels, cylinders oriented along X.
        wheel_z = GROUND_THICKNESS + 0.28
        for side in (-1, 1):
            for end in (-1, 1):
                wheel = make_cylinder(
                    f"Car_{rec['slot_id']}_Wheel_{side}_{end}",
                    (cx+side*(car_w/2-0.02),
                     cy+end*(car_l*0.30),
                     wheel_z),
                    0.27, 0.16, MAT_TIRE, 12
                )
                wheel.rotation_euler[1] = math.pi/2

# ============================================================
# 10. EXPORT PARKING SLOT GROUND TRUTH CSV
# ============================================================

for rec in slot_records:
    rec["world_x"] = ORIGIN_X + PARKING_SCALE * rec["center_x_local"]
    rec["world_y"] = ORIGIN_Y + PARKING_SCALE * rec["center_y_local"]
    rec["world_z"] = ORIGIN_Z
    rec["world_width"] = PARKING_SCALE * SLOT_WIDTH
    rec["world_depth"] = PARKING_SCALE * SLOT_DEPTH

blend_dir = bpy.path.abspath("//")
csv_path = os.path.join(blend_dir, CSV_FILENAME)

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "slot_id", "row", "slot",
            "center_x_local", "center_y_local",
            "world_x", "world_y", "world_z",
            "width_local", "depth_local",
            "world_width", "world_depth", "occupied"
        ]
    )
    writer.writeheader()
    writer.writerows(slot_records)

# ============================================================
# 11. VIEWPORT CLEANUP AND SUMMARY
# ============================================================

# Hide known previous generated parking collections so the old and new
# parking layouts do not appear as two overlapping maps. They are preserved
# in the file and can be shown again from the Outliner if needed.
PREVIOUS_PARKING_COLLECTIONS = (
    "Generated_Parking",
    "Generated_Parking_V3",
    "Generated_Parking_V2",
    "Python_Parking_Lot",
)
for previous_name in PREVIOUS_PARKING_COLLECTIONS:
    previous_col = bpy.data.collections.get(previous_name)
    if previous_col and previous_col != parking_col:
        previous_col.hide_viewport = True
        previous_col.hide_render = True

# Hide relationship lines in current 3D view(s) to reduce visual clutter.
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            area.spaces.active.overlay.show_relationship_lines = False

# Select the controller so the entire generated lot can be moved/scaled.
bpy.ops.object.select_all(action='DESELECT')
controller.select_set(True)
bpy.context.view_layer.objects.active = controller

print("====================================================")
print("Parking Lot Generator v2.3 completed.")
print(f"Collection: {COLLECTION_NAME}")
print(f"Controller: {CONTROLLER_NAME}")
print(f"Parking spaces: {len(slot_records)}")
print(f"Occupied spaces: {sum(r['occupied'] for r in slot_records)}")
print(f"Overall scale: {PARKING_SCALE}")
print(f"Origin: ({ORIGIN_X}, {ORIGIN_Y}, {ORIGIN_Z})")
print(f"Local size: {total_width:.2f} m x {total_depth:.2f} m")
print(f"Scaled size: {total_width*PARKING_SCALE:.2f} x {total_depth*PARKING_SCALE:.2f}")
print(f"Ground-truth CSV: {csv_path}")
print("To move/scale the lot, edit the controller object.")
print("====================================================")
