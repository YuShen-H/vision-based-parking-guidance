# Blender 5.3.0 | Four-corner parking-lot camera capture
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

# Preserve existing render settings, camera, filepath and scene settings.
old_camera = scene.camera
old_filepath = scene.render.filepath
old_res_x = scene.render.resolution_x
old_res_y = scene.render.resolution_y
old_res_pct = scene.render.resolution_percentage
old_format = scene.render.image_settings.file_format

try:
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = IMAGE_FORMAT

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
