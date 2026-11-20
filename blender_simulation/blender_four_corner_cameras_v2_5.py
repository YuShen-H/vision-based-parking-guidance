# Blender 5.3.0 - Four-corner cameras for Parking Lot v2.5
# Use this AFTER the v2.5 parking lot has already been generated.
#
# Main purpose:
# 1. Find the expanded parking lot ground object
# 2. Compute its real world bounds
# 3. Create 4 corner cameras that look toward the parking lot center
# 4. Set daylight / render parameters
# 5. Render 4 PNG images and save camera metadata JSON
#
# Recommended workflow:
# - Open your .blend scene that already contains the v2.5 parking lot
# - Run blender_parking_lot_v2.5.py first
# - Then run this script
#
# Output:
#   parking_camera_captures_v2_5/
#   ├── Parking_Cam_Front_Left.png
#   ├── Parking_Cam_Front_Right.png
#   ├── Parking_Cam_Rear_Left.png
#   ├── Parking_Cam_Rear_Right.png
#   └── camera_metadata.json

import bpy
import os
import json
import math
from mathutils import Vector

# ============================================================
# 1. USER SETTINGS
# ============================================================

# Target object / collection names from blender_parking_lot_v2.5.py
TARGET_GROUND_OBJECT_NAME = "Parking_Asphalt_Base_V2_Expanded"
TARGET_COLLECTION_NAME = "Generated_Parking_Expanded_V2"
CAMERA_COLLECTION_NAME = "Parking_Cameras_Expanded_V2"

# Camera geometry
CAMERA_HEIGHT = 6.5            # additional height above lot surface
CAMERA_MARGIN_X = 1.6          # how far cameras stay outside left/right edge
CAMERA_MARGIN_Y = 1.6          # how far cameras stay outside front/rear edge
CAMERA_LOOK_OFFSET_Z = 0.0     # aim point Z offset
LENS_MM = 22.0                 # smaller = wider view
CLIP_START = 0.1
CLIP_END = 500.0

# Render settings
RENDER_ALL_CAMERAS = True
RESOLUTION_X = 1280
RESOLUTION_Y = 720
RENDER_ENGINE = "BLENDER_EEVEE"
OUTPUT_FOLDER_NAME = "parking_camera_captures_v2_5"

# Lighting settings
SUN_ENERGY = 3.2
SUN_ANGLE_DEG = 8.0
SUN_ROT_X_DEG = 38.0
SUN_ROT_Y_DEG = -18.0
SUN_ROT_Z_DEG = 25.0

WORLD_STRENGTH = 1.15
WORLD_COLOR = (0.78, 0.84, 0.95, 1.0)

VIEW_TRANSFORM = "AgX"
LOOK = "Medium High Contrast"
EXPOSURE = 0.55
GAMMA = 1.0

# ============================================================
# 2. HELPERS
# ============================================================

def get_or_create_collection(name):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col

def clear_collection_objects(col):
    for obj in list(col.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

def look_at(obj, target):
    direction = Vector(target) - obj.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    obj.rotation_euler = rot_quat.to_euler()

def object_world_bounds(obj):
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_x = min(v.x for v in corners)
    max_x = max(v.x for v in corners)
    min_y = min(v.y for v in corners)
    max_y = max(v.y for v in corners)
    min_z = min(v.z for v in corners)
    max_z = max(v.z for v in corners)
    return min_x, max_x, min_y, max_y, min_z, max_z

def create_camera(name, location, target, collection):
    cam_data = bpy.data.cameras.new(name + "_Data")
    cam_data.lens = LENS_MM
    cam_data.clip_start = CLIP_START
    cam_data.clip_end = CLIP_END

    cam = bpy.data.objects.new(name, cam_data)
    collection.objects.link(cam)
    cam.location = Vector(location)
    look_at(cam, target)
    return cam

def setup_lighting():
    scene = bpy.context.scene

    # Render engine
    scene.render.engine = RENDER_ENGINE
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    # Eevee shadow / sampling tweaks
    if scene.render.engine == "BLENDER_EEVEE":
        if hasattr(scene, "eevee"):
            try:
                scene.eevee.taa_render_samples = 64
            except:
                pass

    # Sun light
    sun = bpy.data.objects.get("Parking_Sun_V25")
    if sun is None:
        light_data = bpy.data.lights.new(name="Parking_Sun_V25_Data", type='SUN')
        sun = bpy.data.objects.new("Parking_Sun_V25", light_data)
        scene.collection.objects.link(sun)

    sun.data.energy = SUN_ENERGY
    sun.data.angle = math.radians(SUN_ANGLE_DEG)
    sun.rotation_euler = (
        math.radians(SUN_ROT_X_DEG),
        math.radians(SUN_ROT_Y_DEG),
        math.radians(SUN_ROT_Z_DEG),
    )

    # World light
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Parking_World_V25")

    world = scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = WORLD_COLOR
        bg.inputs["Strength"].default_value = WORLD_STRENGTH

    # Color management
    scene.view_settings.view_transform = VIEW_TRANSFORM
    try:
        scene.view_settings.look = LOOK
    except:
        pass
    scene.view_settings.exposure = EXPOSURE
    scene.view_settings.gamma = GAMMA

def render_camera(scene, cam_obj, output_path):
    scene.camera = cam_obj
    scene.render.filepath = output_path
    bpy.ops.render.render(write_still=True)

# ============================================================
# 3. FIND PARKING LOT GROUND
# ============================================================

ground_obj = bpy.data.objects.get(TARGET_GROUND_OBJECT_NAME)

if ground_obj is None:
    # fallback: search inside target collection for likely ground object
    target_col = bpy.data.collections.get(TARGET_COLLECTION_NAME)
    if target_col:
        for obj in target_col.objects:
            if "asphalt" in obj.name.lower() or "ground" in obj.name.lower():
                ground_obj = obj
                break

if ground_obj is None:
    raise RuntimeError(
        f"Could not find parking lot ground object: {TARGET_GROUND_OBJECT_NAME}. "
        f"Please run blender_parking_lot_v2.5.py first."
    )

min_x, max_x, min_y, max_y, min_z, max_z = object_world_bounds(ground_obj)

center_x = (min_x + max_x) / 2.0
center_y = (min_y + max_y) / 2.0
center_z = (min_z + max_z) / 2.0
target_point = (center_x, center_y, center_z + CAMERA_LOOK_OFFSET_Z)

lot_width = max_x - min_x
lot_depth = max_y - min_y
lot_height = max_z - min_z

# ============================================================
# 4. CREATE / RESET CAMERA COLLECTION
# ============================================================

cam_col = get_or_create_collection(CAMERA_COLLECTION_NAME)
clear_collection_objects(cam_col)

# ============================================================
# 5. SET UP LIGHTING
# ============================================================

setup_lighting()

# ============================================================
# 6. CREATE FOUR CORNER CAMERAS
# Naming convention:
# Front = smaller Y side
# Rear  = larger Y side
# Left  = smaller X side
# Right = larger X side
# ============================================================

cam_z = max_z + CAMERA_HEIGHT

front_y = min_y - CAMERA_MARGIN_Y
rear_y  = max_y + CAMERA_MARGIN_Y
left_x  = min_x - CAMERA_MARGIN_X
right_x = max_x + CAMERA_MARGIN_X

camera_specs = [
    ("Parking_Cam_Front_Left",  (left_x,  front_y, cam_z)),
    ("Parking_Cam_Front_Right", (right_x, front_y, cam_z)),
    ("Parking_Cam_Rear_Left",   (left_x,  rear_y,  cam_z)),
    ("Parking_Cam_Rear_Right",  (right_x, rear_y,  cam_z)),
]

created_cameras = []
for name, location in camera_specs:
    cam = create_camera(name, location, target_point, cam_col)
    created_cameras.append(cam)

# ============================================================
# 7. OUTPUT DIRECTORY
# ============================================================

blend_dir = bpy.path.abspath("//")
if blend_dir == "//" or not blend_dir:
    blend_dir = os.path.expanduser("~/Desktop")

output_dir = os.path.join(blend_dir, OUTPUT_FOLDER_NAME)
os.makedirs(output_dir, exist_ok=True)

# ============================================================
# 8. RENDER IMAGES
# ============================================================

scene = bpy.context.scene
rendered_files = []

if RENDER_ALL_CAMERAS:
    for cam in created_cameras:
        output_path = os.path.join(output_dir, cam.name + ".png")
        render_camera(scene, cam, output_path)
        rendered_files.append(output_path)

# ============================================================
# 9. SAVE METADATA
# ============================================================

metadata = {
    "target_ground_object": ground_obj.name,
    "target_collection": TARGET_COLLECTION_NAME,
    "lot_bounds_world": {
        "min_x": min_x, "max_x": max_x,
        "min_y": min_y, "max_y": max_y,
        "min_z": min_z, "max_z": max_z,
    },
    "lot_size_world": {
        "width_x": lot_width,
        "depth_y": lot_depth,
        "height_z": lot_height,
    },
    "lot_center_world": {
        "x": center_x, "y": center_y, "z": center_z,
    },
    "camera_settings": {
        "height_above_lot": CAMERA_HEIGHT,
        "margin_x": CAMERA_MARGIN_X,
        "margin_y": CAMERA_MARGIN_Y,
        "lens_mm": LENS_MM,
        "resolution_x": RESOLUTION_X,
        "resolution_y": RESOLUTION_Y,
        "render_engine": RENDER_ENGINE,
    },
    "lighting_settings": {
        "sun_energy": SUN_ENERGY,
        "sun_angle_deg": SUN_ANGLE_DEG,
        "world_strength": WORLD_STRENGTH,
        "world_color": WORLD_COLOR,
        "view_transform": VIEW_TRANSFORM,
        "look": LOOK,
        "exposure": EXPOSURE,
        "gamma": GAMMA,
    },
    "cameras": [],
    "rendered_files": rendered_files,
}

for cam in created_cameras:
    metadata["cameras"].append({
        "name": cam.name,
        "location": [float(v) for v in cam.location],
        "rotation_euler": [float(v) for v in cam.rotation_euler],
        "lens_mm": float(cam.data.lens),
    })

metadata_path = os.path.join(output_dir, "camera_metadata.json")
with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

# ============================================================
# 10. FINAL SELECT / REPORT
# ============================================================

bpy.ops.object.select_all(action='DESELECT')
for cam in created_cameras:
    cam.select_set(True)
if created_cameras:
    bpy.context.view_layer.objects.active = created_cameras[0]

print("===================================================")
print("Four-corner cameras for parking lot v2.5 completed.")
print(f"Target ground object: {ground_obj.name}")
print(f"Camera collection: {CAMERA_COLLECTION_NAME}")
print(f"Output folder: {output_dir}")
print(f"Rendered images: {len(rendered_files)}")
print("Camera names:")
for cam in created_cameras:
    print(" -", cam.name, "at", tuple(round(v, 3) for v in cam.location))
print("Metadata:", metadata_path)
print("===================================================")
