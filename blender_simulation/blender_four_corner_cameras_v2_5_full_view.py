# Blender 5.3.0 - v2.5 Four-corner cameras (fixed camera selection)
# Run in the .blend scene containing Generated_Parking_Expanded_V2.
# Restores the exact four-corner geometry from blender_parking_lot_v2.5.py.
# Changes only V2.5 camera objects and scene render/lighting settings; leaves V2.4 cameras alone.

import bpy
import os
import json
import math
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ===================== USER SETTINGS =====================
GROUND_NAME = 'Parking_Asphalt_Base_V2_Expanded'
PARKING_COLLECTION = 'Generated_Parking_Expanded_V2'
CAMERA_COLLECTION = 'Parking_Cameras_Expanded_V2'

# Exact placement / framing settings from the v2.5 parking lot generator
CAMERA_HEIGHT_ABOVE_GROUND = 5.5  # world coordinates above controller origin Z
CAMERA_MARGIN_WORLD = 0.65  # initial camera location before moving backward
CAMERA_RETREAT_START = 1.35  # first try 35% farther from parking-lot center
CAMERA_RETREAT_STEP = 0.10   # increase distance incrementally if corners do not fit
CAMERA_RETREAT_MAX = 5.00    # maximum multiplier
FRAME_MARGIN_X = 0.065      # retain a visible gap around the parking lot
FRAME_MARGIN_Y = 0.070
CAMERA_LENS_MM = 20.0

# v2.5 render appearance: reduce washed-out color
SUN_ENERGY = 1.8
SUN_ANGLE_DEG = 8.0
WORLD_STRENGTH = 0.55
WORLD_COLOR = (0.48, 0.50, 0.54, 1.0)
EXPOSURE = -0.4
GAMMA = 1.0

RESOLUTION_X = 1280
RESOLUTION_Y = 720
RENDER_ALL_CAMERAS = True
OUTPUT_FOLDER = 'parking_camera_captures_v2_5_full_view'

# Reapply the original v2.5 camera poses. This is ON because the existing
# cameras may have been overwritten or confused with v2.4 cameras.
RESTORE_V25_CAMERA_POSES = True

# ===================== FIND THE V2.5 GROUND =====================
ground = bpy.data.objects.get(GROUND_NAME)
if ground is None:
    raise RuntimeError(
        'Cannot find %s. Run blender_parking_lot_v2.5.py first.' % GROUND_NAME
    )

bpy.context.view_layer.update()
world_corners = [ground.matrix_world @ Vector(corner) for corner in ground.bound_box]
min_x = min(p.x for p in world_corners)
max_x = max(p.x for p in world_corners)
min_y = min(p.y for p in world_corners)
max_y = max(p.y for p in world_corners)

# Use the actual V2.5 controller world origin (same aim target as the generator).
controller = bpy.data.objects.get('Parking_Lot_Expanded_V2_Controller')
if controller is not None:
    center = controller.matrix_world.translation.copy()
else:
    center = Vector(((min_x + max_x)/2, (min_y + max_y)/2, 0.0))

lot_col = bpy.data.collections.get(PARKING_COLLECTION)
if lot_col is not None:
    lot_col.hide_render = False
    lot_col.hide_viewport = False

cam_col = bpy.data.collections.get(CAMERA_COLLECTION)
if cam_col is None:
    cam_col = bpy.data.collections.new(CAMERA_COLLECTION)
    bpy.context.scene.collection.children.link(cam_col)
cam_col.hide_render = False
cam_col.hide_viewport = False

# ===================== AUTOMATIC FULL-LOT FRAMING =====================
def calculate_scene_corners(target_collection, ground_object):
    """Use the parking collection to include both the ground and parked cars."""
    evaluated = []
    if target_collection is not None:
        objects = list(target_collection.all_objects)
    else:
        objects = [ground_object]

    for obj in objects:
        if obj.type != 'MESH':
            continue
        try:
            corners = [obj.matrix_world @ Vector(v) for v in obj.bound_box]
            evaluated.extend(corners)
        except (AttributeError, TypeError):
            continue

    if not evaluated:
        evaluated = [ground_object.matrix_world @ Vector(v)
                     for v in ground_object.bound_box]

    return evaluated


def corners_fit(scene, cam, corner_points):
    """Check all parking-lot corners are comfortably inside the image."""
    bpy.context.view_layer.update()
    for p in corner_points:
        screen = world_to_camera_view(scene, cam, p)
        if (screen.z <= 0
                or screen.x < FRAME_MARGIN_X or screen.x > 1 - FRAME_MARGIN_X
                or screen.y < FRAME_MARGIN_Y or screen.y > 1 - FRAME_MARGIN_Y):
            return False
    return True


def move_back_to_fit(cam, start_position, target, corner_points):
    """Move the camera backward along its original sightline, no new angle."""
    sightline = Vector(start_position) - target
    if sightline.length < 1e-6:
        raise RuntimeError('Camera start position coincides with target.')

    scene = bpy.context.scene
    factor = CAMERA_RETREAT_START
    while factor <= CAMERA_RETREAT_MAX + 1e-6:
        cam.location = target + sightline * factor
        cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
        if corners_fit(scene, cam, corner_points):
            return round(factor, 3)
        factor += CAMERA_RETREAT_STEP

    raise RuntimeError(
        'Cannot include all corners. Try CAMERA_RETREAT_MAX=7.0 '
        'or CAMERA_LENS_MM=18.0.'
    )


framing_corners = calculate_scene_corners(lot_col, ground)

# ===================== ORIGINAL V2.5 CAMERA POSES =====================
specs = [
    ('Front_Left',  min_x - CAMERA_MARGIN_WORLD, min_y - CAMERA_MARGIN_WORLD),
    ('Front_Right', max_x + CAMERA_MARGIN_WORLD, min_y - CAMERA_MARGIN_WORLD),
    ('Rear_Left',   min_x - CAMERA_MARGIN_WORLD, max_y + CAMERA_MARGIN_WORLD),
    ('Rear_Right',  max_x + CAMERA_MARGIN_WORLD, max_y + CAMERA_MARGIN_WORLD),
]

cameras = []
for tag, x, y in specs:
    name = 'Expanded_V2_Cam_' + tag  # IMPORTANT: NOT Parking_Cam_ (which could be V2.4)
    cam = bpy.data.objects.get(name)
    if cam is not None and cam.type != 'CAMERA':
        raise RuntimeError('%s exists but is not a camera.' % name)
    if cam is None:
        cam_data = bpy.data.cameras.new(name + '_Data')
        cam = bpy.data.objects.new(name, cam_data)
        cam_col.objects.link(cam)
    elif cam.name not in cam_col.objects:
        cam_col.objects.link(cam)

    if RESTORE_V25_CAMERA_POSES:
        # Begin at original v2.5 position; then retreat with unchanged aiming direction.
        cam.data.lens = CAMERA_LENS_MM
        cam.location = (x, y, center.z + CAMERA_HEIGHT_ABOVE_GROUND)
        cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()

        fit_factor = move_back_to_fit(
            cam, cam.location.copy(), center, framing_corners
        )
        print(f'{name}: retreated {fit_factor:.2f}x to show all four lot corners')

    cam.data.clip_start = 0.1
    cam.data.clip_end = 500.0
    cameras.append((tag, cam))

# ===================== RENDER / LIGHT =====================
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = RESOLUTION_X
scene.render.resolution_y = RESOLUTION_Y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False

sun = bpy.data.objects.get('Parking_Sun_V25')
if sun is None:
    sun_data = bpy.data.lights.new('Parking_Sun_V25_Data', 'SUN')
    sun = bpy.data.objects.new('Parking_Sun_V25', sun_data)
    scene.collection.objects.link(sun)
sun.hide_render = False
sun.data.energy = SUN_ENERGY
sun.data.angle = math.radians(SUN_ANGLE_DEG)
sun.rotation_euler = tuple(map(math.radians, (38.0, -18.0, 25.0)))

# Avoid multiple test suns illuminating the same scene.
for obj in bpy.data.objects:
    if obj.type == 'LIGHT' and obj.data.type == 'SUN' and obj != sun:
        obj.hide_render = True

if scene.world is None:
    scene.world = bpy.data.worlds.new('Parking_World_V25')
world = scene.world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg is None:
    bg = world.node_tree.nodes.new('ShaderNodeBackground')
bg.inputs['Color'].default_value = WORLD_COLOR
bg.inputs['Strength'].default_value = WORLD_STRENGTH

scene.view_settings.view_transform = 'AgX'
for option in ('AgX - Medium High Contrast', 'Medium High Contrast'):
    try:
        scene.view_settings.look = option
        break
    except (TypeError, ValueError):
        pass
scene.view_settings.exposure = EXPOSURE
scene.view_settings.gamma = GAMMA

# ===================== SAVE FOUR IMAGES =====================
blend_dir = bpy.path.abspath('//') if bpy.data.filepath else os.path.expanduser('~/Desktop')
out_dir = os.path.join(blend_dir, OUTPUT_FOLDER)
os.makedirs(out_dir, exist_ok=True)
old_camera = scene.camera
old_path = scene.render.filepath
metadata = {
    'scene': 'Expanded V2 (blender_parking_lot_v2.5.py)',
    'ground': GROUND_NAME,
    'camera_height_world': CAMERA_HEIGHT_ABOVE_GROUND,
    'camera_margin_world': CAMERA_MARGIN_WORLD,
    'retreat_start': CAMERA_RETREAT_START,
    'retreat_step': CAMERA_RETREAT_STEP,
    'retreat_max': CAMERA_RETREAT_MAX,
    'frame_margin_x': FRAME_MARGIN_X,
    'frame_margin_y': FRAME_MARGIN_Y,
    'lens_mm': CAMERA_LENS_MM,
    'resolution': [RESOLUTION_X, RESOLUTION_Y],
    'sun_energy': SUN_ENERGY,
    'world_strength': WORLD_STRENGTH,
    'exposure': EXPOSURE,
    'cameras': [],
}

try:
    for tag, cam in cameras:
        filename = 'Parking_Cam_' + tag + '.png'
        filepath = os.path.join(out_dir, filename)
        metadata['cameras'].append({
            'camera_name': cam.name,
            'image': filename,
            'position_world': [round(float(v), 6) for v in cam.location],
            'rotation_euler': [round(float(v), 6) for v in cam.rotation_euler],
            'lens_mm': cam.data.lens,
        })
        if RENDER_ALL_CAMERAS:
            scene.camera = cam
            scene.render.filepath = filepath
            bpy.ops.render.render(write_still=True)
            print('Rendered', filepath)
finally:
    scene.camera = old_camera
    scene.render.filepath = old_path

with open(os.path.join(out_dir, 'camera_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print('V2.5 cameras moved back to include all lot corners. Output:', out_dir)
