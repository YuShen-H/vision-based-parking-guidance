# Blender 5.3.0 | Four-corner parking-lot camera capture v2 - daylight
# ------------------------------------------------------
# Run AFTER your parking-lot generator has created the parking lot.
# Scripting > Open this .py > Run Script (Alt+P).
# Creates four cameras aimed at the parking-lot center, renders four PNGs,
# and saves camera calibration/pose metadata to camera_metadata.json.
# It does NOT regenerate or move the parking lot.

import bpy
import json
import math
import os
from mathutils import Vector

# ======================== USER SETTINGS ==============================
PARKING_GROUND_NAME = "Parking_Asphalt_Base_V24"  # v2.4 ground object
CAMERA_COLLECTION_NAME = "Parking_Cameras_4Corners"
OUTPUT_SUBFOLDER = "parking_camera_captures"

CORNER_MARGIN_RATIO = 0.06     # outward offset from lot corners, fraction of footprint
CAMERA_HEIGHT = 5.5           # WORLD units above ground, NOT multiplied by PARKING_SCALE
TARGET_HEIGHT = 0.1          # WORLD units above ground surface
LENS_MM = 20.0                # wide-angle perspective (smaller = wider)
RESOLUTION_X = 1280
RESOLUTION_Y = 720
IMAGE_FORMAT = 'PNG'
RENDER_ALL_CAMERAS = True     # False: create cameras only (no image exports)
HIDE_RELATIONSHIP_LINES = True

# Daylight / render settings (applied before taking photographs)
SETUP_DAYLIGHT = True
SUN_ENERGY = 3.0
SUN_ANGLE_DEG = 8.0
SUN_ROTATION_DEG = (30.0, -25.0, 20.0)
WORLD_COLOR = (0.75, 0.82, 0.95, 1.0)
WORLD_STRENGTH = 1.0
VIEW_TRANSFORM = 'AgX'
EXPOSURE = 0.5
GAMMA = 1.0
RENDER_ENGINE = 'BLENDER_EEVEE'  # Blender 5.3
RENDER_SAMPLES = 64            # Applied when supported by your Blender build
# ====================================================================

scene = bpy.context.scene
lot = bpy.data.objects.get(PARKING_GROUND_NAME)
if lot is None or lot.type != 'MESH':
    candidates = [o.name for o in bpy.data.objects if o.type == 'MESH' and
                  ('Parking_Asphalt' in o.name or o.name == 'Parking_Ground')]
    raise RuntimeError(
        'Parking ground not found: %r. Candidate ground objects: %s. '
        'Check PARKING_GROUND_NAME in USER SETTINGS.' %
        (PARKING_GROUND_NAME, candidates)
    )

# Find actual world-space ground corners even when the lot is scaled or moved.
scene.view_layers[0].update()
world_vertices = [lot.matrix_world @ Vector(c) for c in lot.bound_box]
min_x = min(v.x for v in world_vertices)
max_x = max(v.x for v in world_vertices)
min_y = min(v.y for v in world_vertices)
max_y = max(v.y for v in world_vertices)
max_z = max(v.z for v in world_vertices)
width = max_x - min_x
height = max_y - min_y
if width <= 0 or height <= 0:
    raise RuntimeError('Parking ground dimensions are invalid.')

cx = (min_x + max_x) * 0.5
cy = (min_y + max_y) * 0.5
margin_x = width * CORNER_MARGIN_RATIO
margin_y = height * CORNER_MARGIN_RATIO
target = Vector((cx, cy, max_z + TARGET_HEIGHT))

corners = {
    'Front_Left':  (min_x - margin_x, min_y - margin_y),
    'Front_Right': (max_x + margin_x, min_y - margin_y),
    'Rear_Left':   (min_x - margin_x, max_y + margin_y),
    'Rear_Right':  (max_x + margin_x, max_y + margin_y),
}

# Replace only this script's prior camera collection; don't touch building/lot.
old = bpy.data.collections.get(CAMERA_COLLECTION_NAME)
if old:
    for ob in list(old.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.collections.remove(old)

camera_col = bpy.data.collections.new(CAMERA_COLLECTION_NAME)
scene.collection.children.link(camera_col)

# Save output in a persistent location. Unsaved .blend -> Desktop.
if bpy.data.filepath:
    base_dir = os.path.dirname(bpy.data.filepath)
else:
    base_dir = os.path.join(os.path.expanduser('~'), 'Desktop')
output_dir = os.path.join(base_dir, OUTPUT_SUBFOLDER)
os.makedirs(output_dir, exist_ok=True)

cameras = []
meta = {
    'parking_ground': lot.name,
    'parking_world_bounds': {
        'min_x': min_x, 'max_x': max_x, 'min_y': min_y, 'max_y': max_y,
        'ground_top_z': max_z, 'width': width, 'height': height
    },
    'camera_height_above_ground': CAMERA_HEIGHT,
    'target_world_xyz': list(target),
    'resolution': [RESOLUTION_X, RESOLUTION_Y],
    'lighting': {
        'sun_energy': SUN_ENERGY, 'sun_angle_deg': SUN_ANGLE_DEG,
        'world_strength': WORLD_STRENGTH, 'exposure': EXPOSURE,
        'gamma': GAMMA, 'render_engine_requested': RENDER_ENGINE
    },
    'cameras': []
}

for label, (x, y) in corners.items():
    name = 'Parking_Cam_' + label
    data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, data)
    camera_col.objects.link(cam)
    cam.location = (x, y, max_z + CAMERA_HEIGHT)

    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    data.type = 'PERSP'
    data.lens = LENS_MM
    data.clip_start = 0.05
    data.clip_end = 500

    # This makes each camera ready for Blender's camera preview.
    cameras.append((label, cam))
    meta['cameras'].append({
        'name': name,
        'position_world_xyz': list(cam.location),
        'rotation_euler_radians': list(cam.rotation_euler),
        'lens_mm': data.lens,
        'sensor_width_mm': data.sensor_width,
        'image_filename': name + '.png'
    })

if HIDE_RELATIONSHIP_LINES:
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces.active.overlay.show_relationship_lines = False


# ======================== DAYLIGHT SETUP =============================
def setup_daylight():
    # Create/reuse a named Sun so repeated runs don't duplicate lights.
    sun = bpy.data.objects.get('Parking_Sun')
    if sun and sun.type != 'LIGHT':
        raise RuntimeError('Parking_Sun already exists but is not a light.')
    if sun is None:
        light = bpy.data.lights.new('Parking_Sun_Data', 'SUN')
        sun = bpy.data.objects.new('Parking_Sun', light)
        scene.collection.objects.link(sun)
    elif sun.data.type != 'SUN':
        sun.data = bpy.data.lights.new('Parking_Sun_Data', 'SUN')
    sun.data.energy = SUN_ENERGY
    sun.data.angle = math.radians(SUN_ANGLE_DEG)
    sun.rotation_euler = tuple(math.radians(v) for v in SUN_ROTATION_DEG)

    # Existing custom World nodes may not connect their Background node.
    # Create a reliable Background -> World Output surface connection.
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new('Parking_Daylight_World')
        scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    output = next((n for n in nodes if n.type == 'OUTPUT_WORLD'), None)
    if output is None:
        output = nodes.new('ShaderNodeOutputWorld')
    bg = nodes.get('Parking_Daylight_Background')
    if bg is None or bg.type != 'BACKGROUND':
        bg = nodes.new('ShaderNodeBackground')
        bg.name = 'Parking_Daylight_Background'
    bg.inputs['Color'].default_value = WORLD_COLOR
    bg.inputs['Strength'].default_value = WORLD_STRENGTH
    links.new(bg.outputs['Background'], output.inputs['Surface'])

    # Prefer EEVEE; if another Blender build uses a different identifier,
    # use the first available Eevee enum instead of failing.
    engine_values = [item.identifier for item in
        scene.render.bl_rna.properties['engine'].enum_items]
    if RENDER_ENGINE in engine_values:
        scene.render.engine = RENDER_ENGINE
    else:
        matches = [name for name in engine_values if 'EEVEE' in name]
        if matches:
            scene.render.engine = matches[0]
        else:
            print('[Daylight] EEVEE unavailable, preserving engine:', scene.render.engine)

    transforms = [i.identifier for i in
        scene.view_settings.bl_rna.properties['view_transform'].enum_items]
    if VIEW_TRANSFORM in transforms:
        scene.view_settings.view_transform = VIEW_TRANSFORM
    else:
        print('[Daylight] View transform not supported:', VIEW_TRANSFORM)
    # 'Medium High Contrast' look naming differs across Blender releases.
    # Leave Look at the engine's current value for compatibility.
    scene.view_settings.exposure = EXPOSURE
    scene.view_settings.gamma = GAMMA

    # Eevee sample property differs between Blender 4.x/5.x builds.
    if hasattr(scene, 'eevee') and hasattr(scene.eevee, 'taa_render_samples'):
        scene.eevee.taa_render_samples = RENDER_SAMPLES

    scene.render.film_transparent = False
    print('[Daylight] SUN=%s, World strength=%.2f, Exposure=%.2f' %
          (SUN_ENERGY, WORLD_STRENGTH, EXPOSURE))

if SETUP_DAYLIGHT:
    setup_daylight()

# Preserve existing render settings, camera, filepath and scene settings.
old_camera = scene.camera
old_filepath = scene.render.filepath
old_res_x = scene.render.resolution_x
old_res_y = scene.render.resolution_y
old_res_pct = scene.render.resolution_percentage
old_format = scene.render.image_settings.file_format
old_color_mode = scene.render.image_settings.color_mode

try:
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = IMAGE_FORMAT
    scene.render.image_settings.color_mode = 'RGB'

    if RENDER_ALL_CAMERAS:
        for label, cam in cameras:
            scene.camera = cam
            image_path = os.path.join(output_dir, cam.name + '.png')
            scene.render.filepath = image_path
            print('[Camera Capture] Rendering:', cam.name)
            bpy.ops.render.render(write_still=True)
            print('[Camera Capture] Saved:', image_path)

finally:
    scene.camera = old_camera
    scene.render.filepath = old_filepath
    scene.render.resolution_x = old_res_x
    scene.render.resolution_y = old_res_y
    scene.render.resolution_percentage = old_res_pct
    scene.render.image_settings.file_format = old_format
    scene.render.image_settings.color_mode = old_color_mode

metadata_path = os.path.join(output_dir, 'camera_metadata.json')
with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print('\n========== FOUR CORNER CAMERAS READY ==========')
print('Parking ground:', lot.name)
print('World footprint: %.3f x %.3f' % (width, height))
print('Created cameras:', len(cameras))
print('Output folder:', output_dir)
print('Metadata:', metadata_path)
print('Render completed:', RENDER_ALL_CAMERAS)
print('================================================\n')
