# V5 with v2.6 exact RGB material palette and matching lighting/color management.
# blender_parking_lot_v5_irregular_9cams.py
# Blender 5.3.0
# V5 irregular-layout parking lot demo
# - single parking-lot scene (no augmentation yet)
# - 9 cameras: Front_Left / Front / Front_Right / Right / Rear_Right / Rear / Rear_Left / Left / Top
# - exports 9 rendered PNGs + slot world ROI + camera ROI + camera metadata
# - output format aligned with v2.6 style as much as possible

import bpy
import csv
import json
import math
import os
import random
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# =====================================================
# USER SETTINGS
# =====================================================
PARKING_SCALE = 0.20
ORIGIN_X = 0.0
ORIGIN_Y = -10.0
ORIGIN_Z = 0.0
RANDOM_SEED = 52
OCCUPANCY_RATE = 0.62
CREATE_CARS = True
ADD_GREENERY = True
SHOW_ONLY_V5 = True
STALL_ROTATION_OFFSET = 90.0  # row direction -> actual stall / vehicle heading
CAR_FORWARD_OFFSET = 0.10

# Save directly to your requested folder when run on your Mac.
OUTPUT_ROOT_OVERRIDE = '/Users/0409ernestgmail.com/Desktop/NCU/115-1/Computer Vision/Project Proposal/Blender/parking_lot_uf/blender_parking_lot_v5'
OUTPUT_DIRECTORY_NAME = 'output'
SCENE_OUTPUT_NAME = 'parking_version5_outputs'

COLLECTION_NAME = 'Generated_Parking_V5_Irregular'
CONTROLLER_NAME = 'Parking_Lot_V5_Controller'
CAMERA_COLLECTION_NAME = 'Parking_Cameras_V5'
CAMERA_CONTROLLER_NAME = 'Parking_Cameras_V5_Controller'

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
IMAGE_FORMAT = 'PNG'

# Ground / line appearance (local generator coordinates)
GROUND_THICKNESS = 0.16
ROAD_TOP_Z = 0.090
ROAD_THICKNESS = 0.035
CURB_HEIGHT = 0.12
CURB_THICKNESS = 0.05
LINE_Z = 0.205
LINE_WIDTH = 0.045
ARROW_SCALE = 1.25

# Slot / car geometry (local generator coordinates)
SLOT_WIDTH = 2.50
SLOT_DEPTH = 5.00
CAR_WIDTH = 1.82
CAR_LENGTH = 4.35
CAR_HEIGHT = 1.42

# Camera settings
CAMERA_LENS_MM = 38.0
CAMERA_SENSOR_WIDTH_MM = 36.0
CAMERA_Z_BASE = 10.5
CAMERA_DISTANCE_SCALE = 0.82
CAMERA_SIDE_DISTANCE_SCALE = 0.78
TOP_CAMERA_EXTRA_Z = 10.0
SUN_ENERGY = 1.8
WORLD_STRENGTH = 0.55
EXPOSURE = -0.4

random.seed(RANDOM_SEED)
assert 0.0 <= OCCUPANCY_RATE <= 1.0
assert PARKING_SCALE > 0

# =====================================================
# HELPERS
# =====================================================
def remove_collection(name):
    c = bpy.data.collections.get(name)
    if not c:
        return
    for obj in list(c.all_objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(c)


def ensure_output_dir():
    base = OUTPUT_ROOT_OVERRIDE.strip() if OUTPUT_ROOT_OVERRIDE else ''
    if not base:
        blend_dir = bpy.path.abspath('//')
        base = blend_dir if blend_dir else os.path.expanduser('~')
    out_dir = os.path.join(base, OUTPUT_DIRECTORY_NAME, SCENE_OUTPUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def make_material(name, rgb, roughness=0.82, metallic=0.0):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = (*rgb, 1.0)
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Metallic'].default_value = metallic
    return m


M = {
    'asphalt': make_material('V5_Asphalt', (0.23, 0.26, 0.29), 0.82),
    'road': make_material('V5_Road', (0.19, 0.22, 0.25), 0.82),
    'white': make_material('V5_White', (0.94, 0.94, 0.89), 0.82),
    'yellow': make_material('V5_Yellow', (0.95, 0.65, 0.07), 0.82),
    'grass': make_material('V5_Grass', (0.17, 0.36, 0.16), 0.82),
    'soil': make_material('V5_Soil', (0.26, 0.18, 0.11), 0.82),
    'curb': make_material('V5_Curb', (0.51, 0.52, 0.52), 0.82),
    'shrub': make_material('V5_Shrub', (0.12, 0.30, 0.09), 0.82),
    'glass': make_material('V5_Glass', (0.07, 0.13, 0.18), 0.25, 0.0),
    'tire': make_material('V5_Tire', (0.04, 0.045, 0.05), 0.82),
    'car_blue': make_material('V5_Car_Blue', (0.05, 0.22, 0.48), 0.82),
    'car_red': make_material('V5_Car_Red', (0.57, 0.08, 0.05), 0.82),
    'car_silver': make_material('V5_Car_Silver', (0.65, 0.69, 0.72), 0.82),
    'car_white': make_material('V5_Car_White', (0.85, 0.86, 0.84), 0.82),
}
CAR_MATS = [M['car_blue'], M['car_red'], M['car_silver'], M['car_white']]

remove_collection(COLLECTION_NAME)
remove_collection(CAMERA_COLLECTION_NAME)

parking_col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(parking_col)
ctrl = bpy.data.objects.new(CONTROLLER_NAME, None)
ctrl.empty_display_type = 'CIRCLE'
ctrl.empty_display_size = 2.0
ctrl.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
ctrl.scale = (PARKING_SCALE, PARKING_SCALE, PARKING_SCALE)
parking_col.objects.link(ctrl)

camera_col = bpy.data.collections.new(CAMERA_COLLECTION_NAME)
bpy.context.scene.collection.children.link(camera_col)
cam_ctrl = bpy.data.objects.new(CAMERA_CONTROLLER_NAME, None)
cam_ctrl.empty_display_type = 'PLAIN_AXES'
cam_ctrl.empty_display_size = 2.0
camera_col.objects.link(cam_ctrl)


def add_mesh_object(name, verts, faces, material=None, parent=ctrl):
    mesh = bpy.data.meshes.new(name + '_Mesh')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    parking_col.objects.link(obj)
    obj.parent = parent
    if material is not None:
        mesh.materials.append(material)
    return obj


def add_box(name, cx, cy, cz, dx, dy, dz, material, rotation_deg=0.0, bevel=0.0, parent=ctrl):
    x = dx / 2.0
    y = dy / 2.0
    z = dz / 2.0
    verts = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
             (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    obj = add_mesh_object(name, verts, faces, material, parent=parent)
    obj.location = (cx, cy, cz)
    obj.rotation_euler[2] = math.radians(rotation_deg)
    if bevel > 0:
        mod = obj.modifiers.new('Bevel', 'BEVEL')
        mod.width = bevel
        mod.segments = 2
    return obj


def add_polygon(name, points2d, z, material, parent=ctrl):
    verts = [(x, y, z) for x, y in points2d]
    obj = add_mesh_object(name, verts, [tuple(range(len(points2d)))], material, parent=parent)
    return obj


def add_line_segment(name, p0, p1, width, z, material, parent=ctrl):
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-8:
        return None
    nx = -dy / dist * width / 2.0
    ny = dx / dist * width / 2.0
    pts = [
        (x0 + nx, y0 + ny, z),
        (x0 - nx, y0 - ny, z),
        (x1 - nx, y1 - ny, z),
        (x1 + nx, y1 + ny, z),
    ]
    return add_mesh_object(name, pts, [(0, 1, 2, 3)], material, parent=parent)


def add_poly_outline(prefix, pts, width, z, material):
    for i in range(len(pts)):
        add_line_segment(f'{prefix}_{i+1}', pts[i], pts[(i + 1) % len(pts)], width, z, material)


def look_at(obj, target, roll=0.0):
    direction = Vector(target) - obj.location
    quat = direction.to_track_quat('-Z', 'Y')
    obj.rotation_euler = quat.to_euler()
    obj.rotation_euler.rotate_axis('Z', roll)


def rect_corners(cx, cy, width, depth, rotation_deg):
    hw = width / 2.0
    hd = depth / 2.0
    ang = math.radians(rotation_deg)
    ca = math.cos(ang)
    sa = math.sin(ang)
    pts = [(-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)]
    out = []
    for px, py in pts:
        x = cx + px * ca - py * sa
        y = cy + px * sa + py * ca
        out.append((x, y))
    return out


def forward_vec(rotation_deg):
    a = math.radians(rotation_deg)
    return (math.cos(a), math.sin(a))


def create_text(name, text, x, y, z, size, material):
    curve = bpy.data.curves.new(name + '_Curve', 'FONT')
    curve.body = text
    curve.size = size
    obj = bpy.data.objects.new(name, curve)
    parking_col.objects.link(obj)
    obj.parent = ctrl
    obj.location = (x, y, z)
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)
    return obj


def add_arrow(name, x, y, direction_deg, scale=1.0, material=None):
    material = material or M['white']
    length = 1.8 * scale
    shaft_w = 0.18 * scale
    head_l = 0.60 * scale
    head_w = 0.68 * scale
    ang = math.radians(direction_deg)
    ca = math.cos(ang)
    sa = math.sin(ang)
    points = [
        (-length * 0.5, -shaft_w * 0.5),
        (length * 0.5 - head_l, -shaft_w * 0.5),
        (length * 0.5 - head_l, -head_w * 0.5),
        (length * 0.5, 0.0),
        (length * 0.5 - head_l, head_w * 0.5),
        (length * 0.5 - head_l, shaft_w * 0.5),
        (-length * 0.5, shaft_w * 0.5),
    ]
    pts = []
    for px, py in points:
        rx = x + px * ca - py * sa
        ry = y + px * sa + py * ca
        pts.append((rx, ry))
    add_polygon(name, pts, LINE_Z, material)


# =====================================================
# IRREGULAR LAYOUT DEFINITION
# =====================================================
# parking banks: each bank contains one row of parking spaces with its own orientation and spacing
BANKS = [
    # zone, x0, y0, count, spacing, angle_deg
    ('A', -28.0, 24.0, 7, 2.75,   0.0),
    ('B',   2.0, 22.5, 9, 2.75,   0.0),
    ('C', -20.0,  9.0, 5, 2.75,   0.0),
    ('D',  10.0,  6.0, 8, 2.75,   0.0),
    ('E', -24.0,-11.5, 6, 2.75,  60.0),
    ('F',  -2.0,-18.0, 7, 2.75, -60.0),
    ('G',  20.0, -7.5, 5, 2.75,   0.0),
    ('H',  21.0, 12.5, 4, 2.75, -35.0),
]

# roads in local generator coordinates: (name, cx, cy, dx, dy, rot_deg)
ROADS = [
    ('Main_EW',     0.0,   0.0, 78.0,  7.0,   0.0),
    ('Upper_EW',   -2.0,  15.0, 72.0,  6.0,   0.0),
    ('Lower_EW',    4.0, -15.0, 62.0,  6.0,   0.0),
    ('Spine_NS',   -5.0,   2.0,  6.2, 60.0,   0.0),
    ('East_NS',    24.0,   5.0,  6.2, 48.0,   0.0),
    ('Diag_SW',   -19.0,  -6.5,  6.0, 24.0,  60.0),
    ('Diag_Center', 4.0, -10.0,  6.0, 24.0, -60.0),
]

GREEN_ISLANDS = [
    (-16.0,  12.8, 12.0, 3.1, 0.0),
    ( 18.0,  16.0, 10.5, 3.1, 0.0),
    ( -2.0,  -3.0, 15.0, 3.2, 0.0),
    ( 13.0, -15.0, 12.0, 3.0, 0.0),
]

ENTRY_MARK = (-31.0, -18.0)
EXIT_MARK  = ( 31.5,  18.0)

# =====================================================
# BUILD SLOT DEFINITIONS
# =====================================================
SLOTS = []
slot_index_global = 1
for zone, x0, y0, count, spacing, angle_deg in BANKS:
    # BANK angle describes the row direction. The actual parking stall heading
    # (and thus the vehicle orientation) is perpendicular to the row.
    row_ax = math.cos(math.radians(angle_deg))
    row_ay = math.sin(math.radians(angle_deg))
    slot_angle = angle_deg + STALL_ROTATION_OFFSET
    for i in range(count):
        cx = x0 + i * spacing * row_ax
        cy = y0 + i * spacing * row_ay
        slot_id = f'{zone}_{i+1:02d}'
        poly = rect_corners(cx, cy, SLOT_WIDTH, SLOT_DEPTH, slot_angle)
        SLOTS.append({
            'slot_id': slot_id,
            'index_global': slot_index_global,
            'zone': zone,
            'cx': cx,
            'cy': cy,
            'row_angle_deg': angle_deg,
            'angle_deg': slot_angle,
            'width': SLOT_WIDTH,
            'depth': SLOT_DEPTH,
            'polygon_local': poly,
            'occupied': 0,
        })
        slot_index_global += 1

TOTAL_SLOTS = len(SLOTS)
OCCUPIED_COUNT = int(round(TOTAL_SLOTS * OCCUPANCY_RATE))
occupied_ids = set(random.sample([s['slot_id'] for s in SLOTS], OCCUPIED_COUNT))
for s in SLOTS:
    s['occupied'] = 1 if s['slot_id'] in occupied_ids else 0

# =====================================================
# COMPUTE OVERALL BOUNDS
# =====================================================
all_points = []
for s in SLOTS:
    all_points.extend(s['polygon_local'])
for _, cx, cy, dx, dy, rot in ROADS:
    all_points.extend(rect_corners(cx, cy, dx, dy, rot))
for cx, cy, dx, dy, rot in GREEN_ISLANDS:
    all_points.extend(rect_corners(cx, cy, dx, dy, rot))

min_x = min(p[0] for p in all_points) - 6.0
max_x = max(p[0] for p in all_points) + 6.0
min_y = min(p[1] for p in all_points) - 6.0
max_y = max(p[1] for p in all_points) + 6.0
lot_cx = (min_x + max_x) / 2.0
lot_cy = (min_y + max_y) / 2.0
lot_dx = max_x - min_x
lot_dy = max_y - min_y
lot_radius = max(lot_dx, lot_dy) * 0.5

# =====================================================
# HIDE OTHER VERSIONS (OPTIONAL)
# =====================================================
if SHOW_ONLY_V5:
    for c in bpy.data.collections:
        if c.name not in {COLLECTION_NAME, CAMERA_COLLECTION_NAME} and c.name != 'Collection':
            if c.name.startswith('Generated_Parking') or c.name.startswith('Parking_Cameras') or c.name.startswith('V'):
                c.hide_viewport = True
                c.hide_render = True

# =====================================================
# BUILD GEOMETRY
# =====================================================
add_box('Parking_Ground_Base_V5', lot_cx, lot_cy, 0.0, lot_dx, lot_dy, GROUND_THICKNESS, M['asphalt'], bevel=0.08)

for road_name, cx, cy, dx, dy, rot in ROADS:
    add_box(f'Road_{road_name}', cx, cy, ROAD_TOP_Z, dx, dy, ROAD_THICKNESS, M['road'], rotation_deg=rot, bevel=0.04)

# Entry / Exit lane markings
create_text('Entry_Label', 'ENTRY', ENTRY_MARK[0] - 1.2, ENTRY_MARK[1] - 0.7, 0.21, 0.85, M['yellow'])
create_text('Exit_Label', 'EXIT', EXIT_MARK[0] - 0.8, EXIT_MARK[1] - 0.7, 0.21, 0.85, M['yellow'])
add_arrow('Entry_Arrow', ENTRY_MARK[0], ENTRY_MARK[1] + 1.5, 90.0, ARROW_SCALE, M['yellow'])
add_arrow('Exit_Arrow', EXIT_MARK[0], EXIT_MARK[1] - 1.5, 90.0, ARROW_SCALE, M['yellow'])

# Crosswalks
crosswalks = [
    (-28.0,  9.3, 0.0),
    (  2.0,  2.5, 0.0),
    ( 24.0, -0.3, 90.0),
    ( -1.0,-12.0, 0.0),
]
for idx, (cx, cy, rot) in enumerate(crosswalks, 1):
    stripe_count = 6
    stripe_w = 0.24
    stripe_gap = 0.23
    total_w = stripe_count * stripe_w + (stripe_count - 1) * stripe_gap
    for sidx in range(stripe_count):
        offset = -total_w / 2.0 + stripe_w / 2.0 + sidx * (stripe_w + stripe_gap)
        a = math.radians(rot)
        dx = math.cos(a + math.pi/2) * offset
        dy = math.sin(a + math.pi/2) * offset
        add_box(f'Crosswalk_{idx}_{sidx+1}', cx + dx, cy + dy, LINE_Z, 2.4, stripe_w, 0.01, M['white'], rotation_deg=rot)

# Direction arrows for roads
arrow_specs = [
    (-20.0,  0.0,   0.0), (-5.0, 0.0, 0.0), (12.0, 0.0, 0.0), (27.0, 0.0, 0.0),
    (-8.0,  15.0,   0.0), (10.0,15.0, 0.0),
    (-8.0, -15.0,   0.0), (10.0,-15.0, 0.0),
    (-5.0, 26.0,  -90.0), (-5.0,8.0, -90.0), (-5.0,-9.0,-90.0),
    (24.0, 18.0,  -90.0), (24.0,0.0,-90.0),
    (-18.0,-8.0,  60.0), ( 6.0,-11.5,-60.0),
]
for idx, (x, y, d) in enumerate(arrow_specs, 1):
    add_arrow(f'Flow_Arrow_{idx}', x, y, d, 1.0, M['white'] if idx % 3 else M['yellow'])

# Green islands and shrubs
if ADD_GREENERY:
    for idx, (cx, cy, dx, dy, rot) in enumerate(GREEN_ISLANDS, 1):
        add_box(f'Island_Soil_{idx}', cx, cy, 0.085, dx, dy, 0.04, M['soil'], rotation_deg=rot)
        add_box(f'Island_Grass_{idx}', cx, cy, 0.105, dx - 0.35, dy - 0.35, 0.04, M['grass'], rotation_deg=rot)
        # 3 shrubs per island
        for k in range(3):
            t = -0.32 + k * 0.32
            ang = math.radians(rot)
            ox = math.cos(ang) * (dx * t * 0.7)
            oy = math.sin(ang) * (dx * t * 0.7)
            add_box(f'Shrub_{idx}_{k+1}', cx + ox, cy + oy, 0.24, 0.55, 0.55, 0.24, M['shrub'], rotation_deg=rot, bevel=0.08)

# Parking slot outlines
for s in SLOTS:
    poly = s['polygon_local']
    add_poly_outline(f"Slot_{s['slot_id']}", poly, LINE_WIDTH, LINE_Z, M['white'])

# Cars
for s in SLOTS:
    if not CREATE_CARS or not s['occupied']:
        continue
    rot = s['angle_deg']
    fx, fy = forward_vec(rot)
    # move car slightly deeper inside stall to leave visible front line
    car_cx = s['cx'] + fx * CAR_FORWARD_OFFSET
    car_cy = s['cy'] + fy * CAR_FORWARD_OFFSET
    body_mat = random.choice(CAR_MATS)
    add_box(f"Car_{s['slot_id']}_Body", car_cx, car_cy, 0.16, CAR_LENGTH, CAR_WIDTH, 0.58, body_mat, rotation_deg=rot, bevel=0.16)
    add_box(f"Car_{s['slot_id']}_Roof", car_cx + fx * 0.10, car_cy + fy * 0.10, 0.60, CAR_LENGTH * 0.55, CAR_WIDTH * 0.78, 0.20, M['glass'], rotation_deg=rot, bevel=0.10)
    # wheels
    wx = CAR_LENGTH * 0.34
    wy = CAR_WIDTH * 0.40
    for side in (-1, 1):
        for front in (-1, 1):
            lx = front * wx
            ly = side * wy
            ang = math.radians(rot)
            rx = car_cx + lx * math.cos(ang) - ly * math.sin(ang)
            ry = car_cy + lx * math.sin(ang) + ly * math.cos(ang)
            add_box(f"Car_{s['slot_id']}_Wheel_{front}_{side}", rx, ry, 0.10, 0.36, 0.18, 0.20, M['tire'], rotation_deg=rot)

# =====================================================
# LIGHTING / WORLD
# =====================================================
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = IMAGE_WIDTH
scene.render.resolution_y = IMAGE_HEIGHT
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = IMAGE_FORMAT
scene.view_settings.view_transform = 'AgX'
for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
    try:
        scene.view_settings.look = look
        break
    except (TypeError, ValueError):
        pass
scene.view_settings.exposure = EXPOSURE
scene.view_settings.gamma = 1.0
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False

world = scene.world
if world is None:
    world = bpy.data.worlds.new('World')
    scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs[0].default_value = (0.48, 0.50, 0.54, 1.0)
    bg.inputs[1].default_value = WORLD_STRENGTH

# ensure only one V5 sun
for obj in list(bpy.data.objects):
    if obj.type == 'LIGHT' and obj.name.startswith('V5_Sun'):
        bpy.data.objects.remove(obj, do_unlink=True)

light_data = bpy.data.lights.new(name='V5_Sun_Data', type='SUN')
light_data.energy = SUN_ENERGY
sun = bpy.data.objects.new('V5_Sun', light_data)
parking_col.objects.link(sun)
sun.parent = ctrl
sun.location = (0.0, 0.0, 40.0)
sun.rotation_euler = tuple(map(math.radians, (38.0, -18.0, 25.0)))
light_data.angle = math.radians(8.0)
# Match v2.6: only V5 sun is active during rendering.
for other in bpy.data.objects:
    if other != sun and other.type == 'LIGHT' and other.data.type == 'SUN':
        other.hide_render = True

# Make the 3D viewport readable: use material colors and turn off X-Ray.
# This changes editor display only; rendering uses the node materials above.
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.shading.show_xray = False
            space.shading.color_type = 'MATERIAL'

# =====================================================
# CAMERAS
# =====================================================
CAMERA_ORDER = [
    'Front_Left', 'Front', 'Front_Right',
    'Right',
    'Rear_Right', 'Rear', 'Rear_Left',
    'Left',
    'Top'
]

# global center / extents in world space after scale + translation
world_center = ctrl.matrix_world @ Vector((lot_cx, lot_cy, 0.0))
world_dx = lot_dx * PARKING_SCALE
world_dy = lot_dy * PARKING_SCALE
extent = max(world_dx, world_dy)
cam_z = ORIGIN_Z + CAMERA_Z_BASE * PARKING_SCALE * 8.0
oblique_dist = extent * CAMERA_DISTANCE_SCALE
side_dist = extent * CAMERA_SIDE_DISTANCE_SCALE

camera_specs = {
    'Front_Left':  {'pos': (world_center.x - oblique_dist * 0.62, world_center.y - oblique_dist * 0.58, cam_z), 'target': (world_center.x - 0.06 * world_dx, world_center.y - 0.06 * world_dy, ORIGIN_Z)},
    'Front':       {'pos': (world_center.x,                           world_center.y - oblique_dist * 0.78, cam_z * 0.88), 'target': (world_center.x, world_center.y - 0.03 * world_dy, ORIGIN_Z)},
    'Front_Right': {'pos': (world_center.x + oblique_dist * 0.62, world_center.y - oblique_dist * 0.58, cam_z), 'target': (world_center.x + 0.06 * world_dx, world_center.y - 0.06 * world_dy, ORIGIN_Z)},
    'Right':       {'pos': (world_center.x + side_dist,            world_center.y,                           cam_z * 0.86), 'target': (world_center.x + 0.05 * world_dx, world_center.y, ORIGIN_Z)},
    'Rear_Right':  {'pos': (world_center.x + oblique_dist * 0.64, world_center.y + oblique_dist * 0.58, cam_z), 'target': (world_center.x + 0.06 * world_dx, world_center.y + 0.06 * world_dy, ORIGIN_Z)},
    'Rear':        {'pos': (world_center.x,                         world_center.y + oblique_dist * 0.80, cam_z * 0.88), 'target': (world_center.x, world_center.y + 0.03 * world_dy, ORIGIN_Z)},
    'Rear_Left':   {'pos': (world_center.x - oblique_dist * 0.64, world_center.y + oblique_dist * 0.58, cam_z), 'target': (world_center.x - 0.06 * world_dx, world_center.y + 0.06 * world_dy, ORIGIN_Z)},
    'Left':        {'pos': (world_center.x - side_dist,            world_center.y,                           cam_z * 0.86), 'target': (world_center.x - 0.05 * world_dx, world_center.y, ORIGIN_Z)},
    'Top':         {'pos': (world_center.x, world_center.y, cam_z + extent + TOP_CAMERA_EXTRA_Z), 'target': (world_center.x, world_center.y, ORIGIN_Z)},
}

cameras = {}
for cam_name in CAMERA_ORDER:
    data = bpy.data.cameras.new(f'Parking_Cam_{cam_name}_Data')
    data.lens = CAMERA_LENS_MM
    data.sensor_width = CAMERA_SENSOR_WIDTH_MM
    cam_obj = bpy.data.objects.new(f'Parking_Cam_{cam_name}', data)
    camera_col.objects.link(cam_obj)
    cam_obj.parent = cam_ctrl
    px, py, pz = camera_specs[cam_name]['pos']
    cam_obj.location = (px, py, pz)
    look_at(cam_obj, camera_specs[cam_name]['target'])
    if cam_name == 'Top':
        # Blender cameras look along local -Z: zero rotation is a true nadir view.
        cam_obj.data.type = 'ORTHO'
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
        # Fit the whole irregular lot within 1280x720, with 8% padding.
        aspect = IMAGE_WIDTH / IMAGE_HEIGHT
        cam_obj.data.ortho_scale = max(world_dx * 1.08, world_dy * aspect * 1.08)
    else:
        cam_obj.data.type = 'PERSP'
    cameras[cam_name] = cam_obj

# =====================================================
# OUTPUT METADATA
# =====================================================
output_dir = ensure_output_dir()

# Ensure parent transforms and camera matrices are evaluated before projection.
bpy.context.view_layer.update()

# slot world geometry
slot_world_rows = []
for s in SLOTS:
    poly_world = []
    for x, y in s['polygon_local']:
        w = ctrl.matrix_world @ Vector((x, y, LINE_Z))
        poly_world.append((w.x, w.y, w.z))
    s['polygon_world'] = poly_world
    slot_world_rows.append({
        'slot_id': s['slot_id'],
        'zone': s['zone'],
        'occupied': s['occupied'],
        'center_world_x': (ctrl.matrix_world @ Vector((s['cx'], s['cy'], 0.0))).x,
        'center_world_y': (ctrl.matrix_world @ Vector((s['cx'], s['cy'], 0.0))).y,
        'angle_deg': s['angle_deg'],
        'width_world': s['width'] * PARKING_SCALE,
        'depth_world': s['depth'] * PARKING_SCALE,
        'p1_x': poly_world[0][0], 'p1_y': poly_world[0][1], 'p1_z': poly_world[0][2],
        'p2_x': poly_world[1][0], 'p2_y': poly_world[1][1], 'p2_z': poly_world[1][2],
        'p3_x': poly_world[2][0], 'p3_y': poly_world[2][1], 'p3_z': poly_world[2][2],
        'p4_x': poly_world[3][0], 'p4_y': poly_world[3][1], 'p4_z': poly_world[3][2],
    })

world_csv = os.path.join(output_dir, 'parking_slot_world_rois.csv')
with open(world_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(slot_world_rows[0].keys()))
    writer.writeheader()
    writer.writerows(slot_world_rows)

# v2.6-compatible slot summary csv
slot_summary_csv = os.path.join(output_dir, 'parking_slots_expanded_v2.csv')
with open(slot_summary_csv, 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['slot_id', 'zone', 'occupied', 'center_local_x', 'center_local_y', 'center_world_x', 'center_world_y', 'angle_deg']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for s in SLOTS:
        cw = ctrl.matrix_world @ Vector((s['cx'], s['cy'], 0.0))
        writer.writerow({
            'slot_id': s['slot_id'],
            'zone': s['zone'],
            'occupied': s['occupied'],
            'center_local_x': s['cx'],
            'center_local_y': s['cy'],
            'center_world_x': cw.x,
            'center_world_y': cw.y,
            'angle_deg': s['angle_deg'],
        })

# camera metadata
camera_meta = {}
for cam_name, cam_obj in cameras.items():
    loc = cam_obj.matrix_world.translation
    rot = cam_obj.rotation_euler
    camera_meta[cam_name] = {
        'object_name': cam_obj.name,
        'location': [loc.x, loc.y, loc.z],
        'rotation_euler_rad': [rot.x, rot.y, rot.z],
        'projection_type': cam_obj.data.type,
        'ortho_scale': cam_obj.data.ortho_scale if cam_obj.data.type == 'ORTHO' else None,
        'lens_mm': cam_obj.data.lens,
        'sensor_width_mm': cam_obj.data.sensor_width,
        'resolution_x': IMAGE_WIDTH,
        'resolution_y': IMAGE_HEIGHT,
    }

with open(os.path.join(output_dir, 'camera_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(camera_meta, f, indent=2)

# scene metadata
scene_meta = {
    'scene_version': 'V5_Irregular_Single',
    'total_slots': TOTAL_SLOTS,
    'occupied_count': OCCUPIED_COUNT,
    'vacant_count': TOTAL_SLOTS - OCCUPIED_COUNT,
    'occupancy_rate': OCCUPANCY_RATE,
    'random_seed': RANDOM_SEED,
    'parking_scale': PARKING_SCALE,
    'origin': [ORIGIN_X, ORIGIN_Y, ORIGIN_Z],
    'image_width': IMAGE_WIDTH,
    'image_height': IMAGE_HEIGHT,
    'camera_names': CAMERA_ORDER,
}
with open(os.path.join(output_dir, 'scene_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(scene_meta, f, indent=2)

# =====================================================
# RENDER 9 CAMERAS
# =====================================================
for cam_name in CAMERA_ORDER:
    scene.camera = cameras[cam_name]
    scene.render.filepath = os.path.join(output_dir, f'Parking_Cam_{cam_name}.png')
    bpy.ops.render.render(write_still=True)

# =====================================================
# PROJECT WORLD ROI TO ALL 9 CAMERAS
# =====================================================
roi_rows = []
roi_json = {}
depsgraph = bpy.context.evaluated_depsgraph_get()
for cam_name in CAMERA_ORDER:
    cam = cameras[cam_name]
    roi_json[cam_name] = []
    for s in SLOTS:
        pts_px = []
        visibility_flags = []
        for wx, wy, wz in s['polygon_world']:
            co_world = Vector((wx, wy, wz))
            ndc = world_to_camera_view(scene, cam, co_world)
            px = ndc.x * IMAGE_WIDTH
            py = (1.0 - ndc.y) * IMAGE_HEIGHT
            pts_px.append((px, py))
            visibility_flags.append((0.0 <= ndc.x <= 1.0) and (0.0 <= ndc.y <= 1.0) and ndc.z >= 0.0)
        xs = [p[0] for p in pts_px]
        ys = [p[1] for p in pts_px]
        row = {
            'camera_name': cam_name,
            'image_name': f'Parking_Cam_{cam_name}.png',
            'slot_id': s['slot_id'],
            'zone': s['zone'],
            'occupied': s['occupied'],
            'visible_any': int(any(visibility_flags)),
            'visible_all': int(all(visibility_flags)),
            'bbox_xmin': min(xs),
            'bbox_ymin': min(ys),
            'bbox_xmax': max(xs),
            'bbox_ymax': max(ys),
            'p1_x': pts_px[0][0], 'p1_y': pts_px[0][1],
            'p2_x': pts_px[1][0], 'p2_y': pts_px[1][1],
            'p3_x': pts_px[2][0], 'p3_y': pts_px[2][1],
            'p4_x': pts_px[3][0], 'p4_y': pts_px[3][1],
        }
        roi_rows.append(row)
        roi_json[cam_name].append(row)

roi_csv = os.path.join(output_dir, 'parking_slot_camera_rois.csv')
with open(roi_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(roi_rows[0].keys()))
    writer.writeheader()
    writer.writerows(roi_rows)

with open(os.path.join(output_dir, 'parking_slot_camera_rois.json'), 'w', encoding='utf-8') as f:
    json.dump(roi_json, f, indent=2)

# marker file
with open(os.path.join(output_dir, 'completed.marker'), 'w', encoding='utf-8') as f:
    f.write('v5 irregular parking scene generated successfully\n')

print('==============================================')
print('V5 irregular parking lot generated successfully')
print(f'Total slots       : {TOTAL_SLOTS}')
print(f'Occupied / Vacant : {OCCUPIED_COUNT} / {TOTAL_SLOTS - OCCUPIED_COUNT}')
print(f'Output directory  : {output_dir}')
print('Rendered cameras  : ' + ', '.join(CAMERA_ORDER))
print('Generated files   :')
print('  - Parking_Cam_[9 views].png')
print('  - parking_slot_world_rois.csv')
print('  - parking_slot_camera_rois.csv')
print('  - parking_slot_camera_rois.json')
print('  - parking_slots_expanded_v2.csv')
print('  - camera_metadata.json')
print('  - scene_metadata.json')
print('==============================================')
