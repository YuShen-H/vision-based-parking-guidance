# Blender 5.3.0 | Parking lot v2.5 | 4 lower-angle overlapping cameras
# Run this script in a .blend that already contains blender_parking_lot_v2.5.py.
# This script ONLY adjusts V2.5 cameras and scene lighting/render settings.
# No parking spaces, cars, routes, or V2.4 cameras are changed.
#
# Design: each camera looks inward from its own corner toward a NEAR-CENTER region.
# The four images do NOT need to show the complete parking lot. Their overlapping
# parking-ground coverage is useful for later image fusion / multi-camera detection.

import bpy
import json
import math
import os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ========================== USER SETTINGS ==========================
GROUND_NAME = 'Parking_Asphalt_Base_V2_Expanded'
PARKING_COLLECTION = 'Generated_Parking_Expanded_V2'
CAMERA_COLLECTION = 'Parking_Cameras_Expanded_V2'
CONTROLLER_NAME = 'Parking_Lot_Expanded_V2_Controller'

# Camera position (WORLD UNITS, i.e., after controller scale 0.2)
CAMERA_HEIGHT = 3.40           # Lower than 5.5 in the full-view version
OUTSIDE_MARGIN_X = 0.65       # Corner camera sits just OUTSIDE lot boundary
OUTSIDE_MARGIN_Y = 0.65
CAMERA_LENS_MM = 24.0         # 20 wider | 24 balanced | 28 tighter

# Each camera's target is this fraction of the way from its own corner toward
# the opposite side. 0.50 aims at CENTER; 0.35 aims closer to its own corner.
# Larger value => more shared central area, but some nearby edge may be cropped.
TARGET_FRACTION_X = 0.43
TARGET_FRACTION_Y = 0.43
TARGET_Z_ABOVE_GROUND = 0.08

# Optional extra aim correction in world units (positive X / Y)
AIM_OFFSET_X = 0.0
AIM_OFFSET_Y = 0.0

RENDER_ALL_CAMERAS = True
RESOLUTION_X = 1280
RESOLUTION_Y = 720
OUTPUT_FOLDER = 'parking_camera_captures_v2_5_fusion'

# Keep the less washed-out color style chosen earlier
SUN_ENERGY = 1.8
SUN_ANGLE_DEG = 8.0
WORLD_STRENGTH = 0.55
WORLD_COLOR = (0.48, 0.50, 0.54, 1.0)
EXPOSURE = -0.40
GAMMA = 1.0

# Sample grid used to estimate ground coverage/overlap on the asphalt pad.
# Coverage estimates are projective and do not account for vehicle occlusion.
COVERAGE_GRID_X = 45
COVERAGE_GRID_Y = 55

# ============================ UTILITIES ============================
def world_bounds(obj):
    corners = [obj.matrix_world @ Vector(p) for p in obj.bound_box]
    return (min(p.x for p in corners), max(p.x for p in corners),
            min(p.y for p in corners), max(p.y for p in corners),
            min(p.z for p in corners), max(p.z for p in corners))


def get_collection(name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    c.hide_render = False
    c.hide_viewport = False
    return c


def aim_camera(cam, target):
    vector = Vector(target) - cam.location
    if vector.length < 1e-6:
        raise RuntimeError('Camera location and aim target coincide: ' + cam.name)
    cam.rotation_euler = vector.to_track_quat('-Z', 'Y').to_euler()


def configure_lighting(scene):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.film_transparent = False

    sun = bpy.data.objects.get('Parking_Sun_V25')
    if sun is None:
        data = bpy.data.lights.new('Parking_Sun_V25_Data', 'SUN')
        sun = bpy.data.objects.new('Parking_Sun_V25', data)
        scene.collection.objects.link(sun)
    sun.hide_render = False
    sun.data.energy = SUN_ENERGY
    sun.data.angle = math.radians(SUN_ANGLE_DEG)
    sun.rotation_euler = tuple(map(math.radians, (38.0, -18.0, 25.0)))
    for obj in bpy.data.objects:
        if obj != sun and obj.type == 'LIGHT' and obj.data.type == 'SUN':
            obj.hide_render = True

    if scene.world is None:
        scene.world = bpy.data.worlds.new('Parking_World_V25')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    if bg is None:
        bg = scene.world.node_tree.nodes.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = WORLD_COLOR
    bg.inputs['Strength'].default_value = WORLD_STRENGTH

    scene.view_settings.view_transform = 'AgX'
    for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
        try:
            scene.view_settings.look = look
            break
        except (TypeError, ValueError):
            continue
    scene.view_settings.exposure = EXPOSURE
    scene.view_settings.gamma = GAMMA


def project_visible(scene, cam, point):
    p = world_to_camera_view(scene, cam, point)
    return p.z > 0 and 0 <= p.x <= 1 and 0 <= p.y <= 1


def grid_overlap_report(scene, camera_pairs, bounds, ground_z):
    xmin, xmax, ymin, ymax, _, _ = bounds
    visible_per_camera = {tag: 0 for tag, _ in camera_pairs}
    pair_common = {}
    combo_count = 0
    total = COVERAGE_GRID_X * COVERAGE_GRID_Y
    for iy in range(COVERAGE_GRID_Y):
        yy = ymin + (iy + 0.5) / COVERAGE_GRID_Y * (ymax - ymin)
        for ix in range(COVERAGE_GRID_X):
            xx = xmin + (ix + 0.5) / COVERAGE_GRID_X * (xmax - xmin)
            p = Vector((xx, yy, ground_z))
            names = [tag for tag, cam in camera_pairs if project_visible(scene, cam, p)]
            for tag in names:
                visible_per_camera[tag] += 1
            if len(names) >= 2:
                combo_count += 1
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    k = '+'.join(sorted((names[i], names[j])))
                    pair_common[k] = pair_common.get(k, 0) + 1
    return {
        'description': ('Ground-plane image footprint only. Ignores occlusion from '
                        'cars and other objects; not a calibrated fusion accuracy metric.'),
        'grid_samples': total,
        'per_camera_percent_of_ground': {
            k: round(100 * n / total, 2) for k, n in visible_per_camera.items()},
        'ground_visible_in_2_or_more_cameras_percent': round(100 * combo_count / total, 2),
        'pairwise_overlap_percent_of_ground': {
            k: round(100 * n / total, 2) for k, n in pair_common.items()},
    }


# ========================== FIND V2.5 LOT ==========================
scene = bpy.context.scene
ground = bpy.data.objects.get(GROUND_NAME)
if ground is None or ground.type != 'MESH':
    raise RuntimeError('Missing %s. First generate the v2.5 parking lot.' % GROUND_NAME)

bpy.context.view_layer.update()
bounds = world_bounds(ground)
xmin, xmax, ymin, ymax, zmin, zmax = bounds
width = xmax - xmin
depth = ymax - ymin
if width <= 0 or depth <= 0:
    raise RuntimeError('Parking-ground bounds are invalid.')

lot_collection = bpy.data.collections.get(PARKING_COLLECTION)
if lot_collection:
    lot_collection.hide_render = False
    lot_collection.hide_viewport = False

cams_col = get_collection(CAMERA_COLLECTION)
configure_lighting(scene)

# Aim separately toward four respective partial-view regions.
# Naming is based on world axes: Front = -Y, Rear = +Y.
positions = [
    ('Front_Left',  xmin - OUTSIDE_MARGIN_X, ymin - OUTSIDE_MARGIN_Y,
     xmin + TARGET_FRACTION_X * width, ymin + TARGET_FRACTION_Y * depth),
    ('Front_Right', xmax + OUTSIDE_MARGIN_X, ymin - OUTSIDE_MARGIN_Y,
     xmax - TARGET_FRACTION_X * width, ymin + TARGET_FRACTION_Y * depth),
    ('Rear_Left',   xmin - OUTSIDE_MARGIN_X, ymax + OUTSIDE_MARGIN_Y,
     xmin + TARGET_FRACTION_X * width, ymax - TARGET_FRACTION_Y * depth),
    ('Rear_Right',  xmax + OUTSIDE_MARGIN_X, ymax + OUTSIDE_MARGIN_Y,
     xmax - TARGET_FRACTION_X * width, ymax - TARGET_FRACTION_Y * depth),
]

camera_pairs = []
for tag, cx, cy, tx, ty in positions:
    name = 'Expanded_V2_Cam_' + tag
    cam = bpy.data.objects.get(name)
    if cam is not None and cam.type != 'CAMERA':
        raise RuntimeError(name + ' exists but is not a camera')
    if cam is None:
        data = bpy.data.cameras.new(name + '_Data')
        cam = bpy.data.objects.new(name, data)
        cams_col.objects.link(cam)
    elif cams_col.objects.get(cam.name) is None:
        cams_col.objects.link(cam)

    # No inherited transform from other controllers.
    if cam.parent is not None:
        cam.parent = None
    cam.location = (cx, cy, zmax + CAMERA_HEIGHT)
    cam.data.lens = CAMERA_LENS_MM
    cam.data.clip_start = 0.1
    cam.data.clip_end = 500.0
    aim_point = Vector((tx + AIM_OFFSET_X, ty + AIM_OFFSET_Y,
                        zmax + TARGET_Z_ABOVE_GROUND))
    aim_camera(cam, aim_point)
    camera_pairs.append((tag, cam))

bpy.context.view_layer.update()
coverage = grid_overlap_report(scene, camera_pairs, bounds, zmax + 0.015)

# ============================= RENDER =============================
# Save beside the existing .blend file (or on Desktop for unsaved .blend).
base_dir = bpy.path.abspath('//') if bpy.data.filepath else os.path.expanduser('~/Desktop')
output_dir = os.path.join(base_dir, OUTPUT_FOLDER)
os.makedirs(output_dir, exist_ok=True)

metadata = {
    'scene': 'blender_parking_lot_v2.5.py',
    'ground_object': GROUND_NAME,
    'coordinate_system': 'Blender world coordinates',
    'ground_world_bounds': dict(zip(('xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'), bounds)),
    'camera_settings': {
        'height_world': CAMERA_HEIGHT,
        'outside_margin_x_world': OUTSIDE_MARGIN_X,
        'outside_margin_y_world': OUTSIDE_MARGIN_Y,
        'target_fraction_x': TARGET_FRACTION_X,
        'target_fraction_y': TARGET_FRACTION_Y,
        'lens_mm': CAMERA_LENS_MM,
        'resolution': [RESOLUTION_X, RESOLUTION_Y],
    },
    'lighting': {
        'sun_energy': SUN_ENERGY, 'world_strength': WORLD_STRENGTH,
        'exposure': EXPOSURE, 'view_transform': scene.view_settings.view_transform,
        'look': scene.view_settings.look,
    },
    'coverage_estimate': coverage,
    'cameras': [],
}

original_camera = scene.camera
original_path = scene.render.filepath
try:
    for tag, cam in camera_pairs:
        name = 'Parking_Cam_' + tag + '.png'
        path = os.path.join(output_dir, name)
        metadata['cameras'].append({
            'tag': tag,
            'object_name': cam.name,
            'image': name,
            'position_world': [round(float(v), 7) for v in cam.matrix_world.translation],
            'rotation_euler_radians': [round(float(v), 7) for v in cam.rotation_euler],
            'matrix_world_rows': [[round(float(v), 7) for v in row] for row in cam.matrix_world],
            'lens_mm': float(cam.data.lens),
            'sensor_width_mm': float(cam.data.sensor_width),
            'sensor_height_mm': float(cam.data.sensor_height),
            'sensor_fit': cam.data.sensor_fit,
            'resolution': [RESOLUTION_X, RESOLUTION_Y],
        })
        if RENDER_ALL_CAMERAS:
            scene.camera = cam
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            print('Saved:', path)
finally:
    scene.camera = original_camera
    scene.render.filepath = original_path

metadata_path = os.path.join(output_dir, 'camera_metadata.json')
with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print('=' * 65)
print('v2.5 LOWER / PARTIAL VIEW CAMERA RENDER COMPLETE')
print('Output:', output_dir)
print('Coverage estimates:', coverage)
print('Saved metadata:', metadata_path)
print('For a lower angle: CAMERA_HEIGHT = 2.8')
print('For more overlap: CAMERA_LENS_MM = 20, or TARGET_FRACTION_X/Y = 0.48')
print('For less overlap: CAMERA_LENS_MM = 28, or TARGET_FRACTION_X/Y = 0.35')
print('=' * 65)
