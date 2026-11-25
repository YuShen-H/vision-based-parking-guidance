# Blender 5.3.0 | V4 angled 60-degree lot | 9-camera occupancy dataset
# Preserves V4 angled stalls, road geometry, 48 slot IDs and landscaping.
# NO route graph, Dijkstra, example path, route nodes/edges exports.
# Generates L1..L5 x 10 scenes x 9 PNG + identical V2.6-style ROI ground truth files.
# Blender > Scripting > Open > Run Script.  Output: output/augmentation_v4/
# Uses Blender bpy; do not run via a regular VS Code Python interpreter.

import bpy
import csv
import json
import math
import os
import random
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ========================== 1. SETTINGS ==========================
VERSION = 'V4_ANGLED_60_9CAM_DATASET'
LOT_COLLECTION = 'Generated_Parking_V4_Angled'
CAMERA_COLLECTION = 'Parking_Cameras_V4_Angled'
CONTROLLER_NAME = 'Parking_Lot_V4_Controller'
OUTPUT_FOLDER = 'output'
BATCH_FOLDER_NAME = 'augmentation_v4'
# Same root folder as the existing V2.6 generator.
OUTPUT_ROOT_OVERRIDE = '/Users/0409ernestgmail.com/Desktop/NCU/115-1/Computer Vision/Project Proposal/Blender/parking_lot_uf/blender_parking_lot_v2.6'
SCENES_PER_LEVEL = 10
MAX_SCENES_PER_LEVEL = 10  # Set 1 for a five-scene smoke test
RUN_LEVELS = ('L1','L2','L3','L4','L5')
BATCH_SEED = 20261125
SKIP_COMPLETED_SCENES = True

PARKING_SCALE = 0.20
ORIGIN_X, ORIGIN_Y, ORIGIN_Z = -1.0, -9.0, 0.0
ANGLE_DEG = 60.0
SLOTS_PER_ROW = 12
SLOT_WIDTH = 2.50          # perpendicular to the direction of parking
SLOT_DEPTH = 5.0          # along the direction of parking
AISLE_WIDTH = 6.0
MAIN_ROAD_WIDTH = 6.0
GROUND_THICKNESS = 0.16
OCCUPANCY_RATE = 0.80
RANDOM_SEED = 46
CREATE_CARS = True
HIDE_OTHER_GENERATED_LOTS = True

# Road topology, authored in unscaled local units.
WEST_ROAD_X, EAST_ROAD_X = -23.0, 23.0
UPPER_AISLE_Y, LOWER_AISLE_Y, CENTER_ROAD_Y = 15.0, -15.0, 0.0
LOT_MIN_X, LOT_MAX_X = -28.0, 28.0
LOT_MIN_Y, LOT_MAX_Y = -27.0, 27.0

# Cameras: low and oblique, capture partial views with overlap.
CAMERA_HEIGHT_WORLD = 3.40
CAMERA_OUTSIDE_MARGIN_WORLD = 0.8
CAMERA_LENS_MM = 24.0
CAMERA_TARGET_FRACTION = 0.43
TOP_CAMERA_MARGIN = 0.06
RESOLUTION_X, RESOLUTION_Y = 1280, 720
RENDER_ALL_CAMERAS = True
SUN_ENERGY, WORLD_STRENGTH, EXPOSURE = 1.8, 0.55, -0.40

assert 0 < ANGLE_DEG < 90
assert PARKING_SCALE > 0 and SLOTS_PER_ROW > 0
assert 0 <= OCCUPANCY_RATE <= 1
random.seed(RANDOM_SEED)

# ========================== 2. COLLECTIONS ==========================
def remove_collection(name):
    old = bpy.data.collections.get(name)
    if old is None:
        return
    for obj in list(old.all_objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(old)

remove_collection(LOT_COLLECTION)
remove_collection(CAMERA_COLLECTION)
lot_collection = bpy.data.collections.new(LOT_COLLECTION)
bpy.context.scene.collection.children.link(lot_collection)
cam_collection = bpy.data.collections.new(CAMERA_COLLECTION)
bpy.context.scene.collection.children.link(cam_collection)
controller = bpy.data.objects.new(CONTROLLER_NAME, None)
lot_collection.objects.link(controller)
controller.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
controller.scale = (PARKING_SCALE,) * 3
controller.empty_display_type = 'CIRCLE'
controller.empty_display_size = 1.5


def add_mesh(name, verts, faces, material):
    mesh = bpy.data.meshes.new(name + '_Mesh')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    lot_collection.objects.link(obj)
    obj.parent = controller
    return obj


def material(name, color, metallic=0.0, roughness=0.82):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = (*color, 1)
        bsdf.inputs['Metallic'].default_value = metallic
        bsdf.inputs['Roughness'].default_value = roughness
    return mat

M = {
    'asphalt': material('V4_Dark_Asphalt', (0.16, 0.19, 0.23)),
    'lane': material('V4_Road_Asphalt', (0.20, 0.24, 0.27)),
    'white': material('V4_White_Line', (0.90, 0.92, 0.89)),
    'yellow': material('V4_Yellow', (0.90, 0.63, 0.10)),
    'grass': material('V4_Grass', (0.24, 0.43, 0.23)),
    'soil': material('V4_Soil', (0.35, 0.26, 0.16)),
    'concrete': material('V4_Concrete', (0.58, 0.59, 0.59)),
    'glass': material('V4_Window_Glass', (0.15, 0.30, 0.40), .2, .25),
    'tire': material('V4_Tire', (0.03, 0.04, 0.05)),
}
CAR_MATS = [
    material('V4_Car_Blue', (0.04, 0.31, 0.59), .15, .35),
    material('V4_Car_Red', (0.65, 0.11, 0.07), .15, .35),
    material('V4_Car_White', (0.82, 0.84, 0.86), .1, .35),
    material('V4_Car_Silver', (0.52, 0.59, 0.64), .2, .35),
]


def box(name, cx, cy, cz, dx, dy, dz, mat, angle_deg=0):
    hx, hy, hz = dx / 2, dy / 2, dz / 2
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    def transform(x, y, z):
        return (cx + ca*x-sa*y, cy + sa*x+ca*y, cz+z)
    verts = [transform(x, y, z) for z in (-hz, hz)
             for y in (-hy, hy) for x in (-hx, hx)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
             (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)]
    return add_mesh(name, verts, faces, mat)


def segment(name, a, b, width, mat, height=.02, z=.205):
    ax, ay = a
    bx, by = b
    dx, dy = bx-ax, by-ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    return box(name, (ax+bx)/2, (ay+by)/2, z,
               length, width, height, mat, math.degrees(math.atan2(dy, dx)))


def arrow(name, x, y, vx, vy, mat=M['yellow']):
    # Direction can be horizontal, vertical or diagonal.
    norm = math.hypot(vx, vy)
    ux, uy = vx/norm, vy/norm
    px, py = -uy, ux
    tip = (x + ux * 1.2, y + uy * 1.2)
    base = (x + ux * 0.35, y + uy * 0.35)
    segment(name+'_Shaft', (x-ux*.9, y-uy*.9), base, .09, mat, .025, .24)
    vertices = [(tip[0], tip[1], .257),
                (base[0] + px*.37, base[1]+py*.37, .257),
                (base[0] - px*.37, base[1]-py*.37, .257)]
    add_mesh(name+'_Head', vertices, [(0, 1, 2)], mat)


def label(name, caption, x, y, size=.8, mat=None):
    font = bpy.data.curves.new(name+'_Font', 'FONT')
    font.body = caption
    font.size = size
    font.extrude = 0.001
    font.materials.append(mat or M['yellow'])
    obj = bpy.data.objects.new(name, font)
    lot_collection.objects.link(obj)
    obj.parent = controller
    obj.location = (x, y, .23)
    return obj


def world_xyz(x, y, z=0):
    return (ORIGIN_X + PARKING_SCALE*x,
            ORIGIN_Y + PARKING_SCALE*y,
            ORIGIN_Z + PARKING_SCALE*z)

# ========================== 3. GROUND / ROADS ==========================
box('V4_Asphalt_Base', 0, 0, 0,
    LOT_MAX_X-LOT_MIN_X, LOT_MAX_Y-LOT_MIN_Y,
    GROUND_THICKNESS, M['asphalt'])

# Dedicated center access road and two one-way angled-parking aisles.
for name, y, width in [('Upper_Aisle_Westbound', UPPER_AISLE_Y, AISLE_WIDTH),
                       ('Lower_Aisle_Eastbound', LOWER_AISLE_Y, AISLE_WIDTH),
                       ('Center_Main_Road_Eastbound', CENTER_ROAD_Y, MAIN_ROAD_WIDTH)]:
    box(name, 0, y, .115, EAST_ROAD_X-WEST_ROAD_X, width, .045, M['lane'])

# West connector: top -> bottom. East connector: bottom -> top.
for name, x in [('West_Connector_Southbound', WEST_ROAD_X),
                ('East_Connector_Northbound', EAST_ROAD_X)]:
    box(name, x, 0, .115, AISLE_WIDTH,
        UPPER_AISLE_Y-LOWER_AISLE_Y+AISLE_WIDTH,
        .045, M['lane'])

# Entry on left side, exit on lower right; supports a directed one-way loop.
box('Entry_Road', -26.0, 0, .115, 4.0, MAIN_ROAD_WIDTH, .045, M['lane'])
box('Exit_Road', EAST_ROAD_X, -23, .115, AISLE_WIDTH, 8.0, .045, M['lane'])
label('Entry_Label', 'ENTRY', -27.4, .3, .65)
label('Exit_Label', 'EXIT', 23.8, -25.8, .65)
arrow('Entry_Arrow', -25.1, 0, 1, 0)
arrow('Exit_Arrow', EAST_ROAD_X, -23.4, 0, -1)

for xx in (-14, -4, 6, 16):
    arrow('Upper_Arrow_'+str(xx), xx, UPPER_AISLE_Y, -1, 0)
    arrow('Lower_Arrow_'+str(xx), xx, LOWER_AISLE_Y, 1, 0)
    arrow('Center_Arrow_'+str(xx), xx, CENTER_ROAD_Y, 1, 0, M['white'])
for y in (-8, 4, 10):
    arrow('West_Down_'+str(y), WEST_ROAD_X, y, 0, -1)
    arrow('East_Up_'+str(y), EAST_ROAD_X, y, 0, 1)

# Crosswalks over the horizontal lanes near their ends.
for yy in (LOWER_AISLE_Y, UPPER_AISLE_Y, CENTER_ROAD_Y):
    for xx in (-20.5, 20.5):
        for k in range(5):
            segment(f'Crosswalk_{int(yy)}_{int(xx)}_{k}',
                    (xx-1.2+k*.55, yy-AISLE_WIDTH*.40),
                    (xx-1.2+k*.55, yy+AISLE_WIDTH*.40),
                    .28, M['white'], .024, .25)

# Landscaping islands away from roads and stalls.
for tag, cy in [('North', 25.4), ('South', -25.4)]:
    box('Landscape_Edge_'+tag, 0, cy, .18, 36, 1.5, .19, M['soil'])
    box('Landscape_Grass_'+tag, 0, cy, .29, 35.5, 1.15, .07, M['grass'])
    for i in range(10):
        xx = -16.5 + i*3.7
        box(f'Shrub_{tag}_{i}', xx, cy, .45, .48, .43, .3, M['grass'])

# ========================== 4. ANGLED STALL POLYGONS ==========================
angle_rad = math.radians(ANGLE_DEG)
# Physical perpendicular width = pitch * sin(angle).
pitch = SLOT_WIDTH / math.sin(angle_rad)
run_x = SLOT_DEPTH * math.cos(angle_rad)
run_y = SLOT_DEPTH * math.sin(angle_rad)
required_width = SLOTS_PER_ROW * pitch + run_x
available_width = (EAST_ROAD_X-AISLE_WIDTH/2) - (WEST_ROAD_X+AISLE_WIDTH/2)
if required_width > available_width:
    raise ValueError(
        f'{SLOTS_PER_ROW} angled stalls require {required_width:.2f} units, '
        f'but only {available_width:.2f} units available. Reduce SLOTS_PER_ROW.'
    )
x_first = -required_width / 2.0

# For each aisle: two rows, one on either side of the aisle.
# The slanted longitudinal edge points from the aisle toward the back of the stall.
row_config = [
    ('A_Outer', UPPER_AISLE_Y, +1, 'A'),
    ('A_Inner', UPPER_AISLE_Y, -1, 'A'),
    ('B_Inner', LOWER_AISLE_Y, +1, 'B'),
    ('B_Outer', LOWER_AISLE_Y, -1, 'B'),
]

slots = []
for row_index, (row_name, aisle_y, toward, zone) in enumerate(row_config, 1):
    front_y = aisle_y + toward * AISLE_WIDTH/2
    back_y = front_y + toward * run_y
    # Sign of slant determines rotation of the parking vehicle and footprint.
    orientation = ANGLE_DEG if toward > 0 else -ANGLE_DEG

    for i in range(SLOTS_PER_ROW):
        start_x = x_first + i*pitch
        p0 = (start_x, front_y)
        p1 = (start_x+pitch, front_y)
        p2 = (start_x+pitch+run_x, back_y)
        p3 = (start_x+run_x, back_y)
        corners = (p0, p1, p2, p3)
        cx = sum(p[0] for p in corners)/4
        cy = sum(p[1] for p in corners)/4
        slot_id = f'R{row_index:02d}_S{i+1:02d}'

        # The 4-point polygon is the actual rotated/angled parking stall.
        for edge_index in range(4):
            segment(f'{slot_id}_Edge_{edge_index}',
                    corners[edge_index], corners[(edge_index+1)%4],
                    .065, M['white'], .022, .247)
        # Lane is accessible from front edge; use center of front edge as access.
        ax = (p0[0]+p1[0])/2
        ay = front_y - toward * .25
        slots.append({
            'slot_id': slot_id,
            'row': row_index,
            'slot': i+1,
            'zone': zone,
            'category': 'standard',
            'angle_deg': orientation,
            'center_x_local': cx,
            'center_y_local': cy,
            'access_x_local': ax,
            'access_y_local': ay,
            'aisle_y_local': aisle_y,
            'corner_points_local': corners,
            'occupied': 0,
        })


# ========================== 5. CAMERA AND LIGHT SETUP ==========================
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = RESOLUTION_X
scene.render.resolution_y = RESOLUTION_Y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False
scene.view_settings.view_transform = 'AgX'
for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
    try:
        scene.view_settings.look = look
        break
    except (TypeError, ValueError):
        continue
scene.view_settings.exposure = EXPOSURE
scene.view_settings.gamma = 1.0

if scene.world is None:
    scene.world = bpy.data.worlds.new('V4_World')
scene.world.use_nodes = True
background = scene.world.node_tree.nodes.get('Background')
if background is None:
    background = scene.world.node_tree.nodes.new('ShaderNodeBackground')
background.inputs['Color'].default_value = (.48, .50, .54, 1.0)
background.inputs['Strength'].default_value = WORLD_STRENGTH

for obj in bpy.data.objects:
    if obj.type == 'LIGHT' and obj.data.type == 'SUN' and obj.name != 'V4_Parking_Sun':
        obj.hide_render = True
sun_data = bpy.data.lights.new('V4_Parking_Sun_Data', 'SUN')
sun = bpy.data.objects.new('V4_Parking_Sun', sun_data)
cam_collection.objects.link(sun)
sun_data.energy = SUN_ENERGY
sun_data.angle = math.radians(8)
sun.rotation_euler = tuple(math.radians(v) for v in (38, -18, 25))

if HIDE_OTHER_GENERATED_LOTS:
    for old_col in bpy.data.collections:
        if old_col != lot_collection and old_col.name.startswith(('Generated_Parking','Python_Parking_Lot')):
            old_col.hide_render = True
            old_col.hide_viewport = True
        if old_col != cam_collection and old_col.name.startswith(('Parking_Cameras', 'Parking_Cam_')):
            old_col.hide_render = True
            old_col.hide_viewport = True

wx0, wy0, _ = world_xyz(LOT_MIN_X, LOT_MIN_Y)
wx1, wy1, _ = world_xyz(LOT_MAX_X, LOT_MAX_Y)
mx, my = (wx0 + wx1)/2, (wy0 + wy1)/2
ground_z = world_xyz(0, 0, GROUND_THICKNESS)[2]
w, h = wx1 - wx0, wy1 - wy0
positions = [
    ('Front_Left', wx0-CAMERA_OUTSIDE_MARGIN_WORLD, wy0-CAMERA_OUTSIDE_MARGIN_WORLD, wx0+CAMERA_TARGET_FRACTION*w, wy0+CAMERA_TARGET_FRACTION*h),
    ('Front', mx, wy0-CAMERA_OUTSIDE_MARGIN_WORLD, mx, wy0+CAMERA_TARGET_FRACTION*h),
    ('Front_Right', wx1+CAMERA_OUTSIDE_MARGIN_WORLD, wy0-CAMERA_OUTSIDE_MARGIN_WORLD, wx1-CAMERA_TARGET_FRACTION*w, wy0+CAMERA_TARGET_FRACTION*h),
    ('Right', wx1+CAMERA_OUTSIDE_MARGIN_WORLD, my, wx1-CAMERA_TARGET_FRACTION*w, my),
    ('Rear_Right', wx1+CAMERA_OUTSIDE_MARGIN_WORLD, wy1+CAMERA_OUTSIDE_MARGIN_WORLD, wx1-CAMERA_TARGET_FRACTION*w, wy1-CAMERA_TARGET_FRACTION*h),
    ('Rear', mx, wy1+CAMERA_OUTSIDE_MARGIN_WORLD, mx, wy1-CAMERA_TARGET_FRACTION*h),
    ('Rear_Left', wx0-CAMERA_OUTSIDE_MARGIN_WORLD, wy1+CAMERA_OUTSIDE_MARGIN_WORLD, wx0+CAMERA_TARGET_FRACTION*w, wy1-CAMERA_TARGET_FRACTION*h),
    ('Left', wx0-CAMERA_OUTSIDE_MARGIN_WORLD, my, wx0+CAMERA_TARGET_FRACTION*w, my),
    ('Top', mx, my, mx, my),
]
assert len(positions) == 9 and len({t for t, _, _, _, _ in positions}) == 9
cameras = []
for tag, x, y, tx, ty in positions:
    name = 'V4_Parking_Cam_' + tag
    data = bpy.data.cameras.new(name + '_Data')
    cam = bpy.data.objects.new(name, data)
    cam_collection.objects.link(cam)
    if tag == 'Top':
        data.type = 'ORTHO'
        data.ortho_scale = max(w, h) * 1.25
        cam.location = (mx, my, ground_z+20)
        target = Vector((mx, my, ground_z))
    else:
        data.type = 'PERSP'
        data.lens = CAMERA_LENS_MM
        cam.location = (x, y, ground_z+CAMERA_HEIGHT_WORLD)
        target = Vector((tx, ty, ground_z))
    data.clip_start = 0.1
    data.clip_end = 500
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    cameras.append((tag, cam, target))

bpy.context.view_layer.update()
top_camera = next(cam for tag, cam, target in cameras if tag == 'Top')
ground_obj = bpy.data.objects['V4_Asphalt_Base']
world_corners = [ground_obj.matrix_world @ Vector(v) for v in ground_obj.bound_box]
for _ in range(15):
    projected = [world_to_camera_view(scene, top_camera, p) for p in world_corners]
    factor = max(
        max(abs(float(p.x)-0.5) for p in projected)/(0.5-TOP_CAMERA_MARGIN),
        max(abs(float(p.y)-0.5) for p in projected)/(0.5-TOP_CAMERA_MARGIN),
    )
    if factor <= 1.00001:
        break
    top_camera.data.ortho_scale *= factor * 1.001
    bpy.context.view_layer.update()
else:
    raise RuntimeError('Top camera cannot fit the full V4 ground')

# ========================== 6. WORLD AND CAMERA GROUND TRUTH ==========================
# Preserve V4's exact parallelogram corners; never replace them by axis-aligned boxes.
# Ground-plane ROI does not model occlusion by cars (occlusion_checked=False).
W, H = RESOLUTION_X, RESOLUTION_Y

def slot_corners_world(rec):
    return [controller.matrix_world @ Vector((x, y, GROUND_THICKNESS))
            for x, y in rec['corner_points_local']]

def polygon_area(poly):
    if len(poly) < 3:
        return 0.0
    return abs(sum(a[0]*b[1]-b[0]*a[1]
                   for a,b in zip(poly,poly[1:]+poly[:1]))*0.5)

def clip_poly(poly, W, H):
    # Sutherland-Hodgman image-boundary clipping in image top-left coordinates.
    edges = [
        (lambda p: p[0]>=0, lambda a,b: (0, a[1]+(b[1]-a[1])*(0-a[0])/(b[0]-a[0]))),
        (lambda p: p[0]<=W, lambda a,b: (W, a[1]+(b[1]-a[1])*(W-a[0])/(b[0]-a[0]))),
        (lambda p: p[1]>=0, lambda a,b: (a[0]+(b[0]-a[0])*(0-a[1])/(b[1]-a[1]),0)),
        (lambda p: p[1]<=H, lambda a,b: (a[0]+(b[0]-a[0])*(H-a[1])/(b[1]-a[1]),H)),
    ]
    result = list(poly)
    for inside, cross in edges:
        output = []
        if not result:
            return []
        previous = result[-1]
        was_inside = inside(previous)
        for current in result:
            now_inside = inside(current)
            if now_inside != was_inside:
                output.append(cross(previous, current))
            if now_inside:
                output.append(current)
            previous, was_inside = current, now_inside
        result = output
    return result

def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))

def round_points(points):
    return [[round(float(x),3),round(float(y),3)] for x,y in points]

# Static geometric projection computed once; labels are updated per scene.
static_world = []
static_camera = []
for rec in slots:
    corners = slot_corners_world(rec)
    cx, cy, _ = world_xyz(rec['center_x_local'], rec['center_y_local'], GROUND_THICKNESS)
    static_world.append({
        'slot_id':rec['slot_id'], 'row':rec['row'], 'slot_index':rec['slot'],
        'center_world_x':round(cx,7), 'center_world_y':round(cy,7),
        'polygon_world_xyz':compact_json([[round(float(q),7) for q in p] for p in corners]),
        'polygon_world_xy':compact_json([[round(float(p.x),7),round(float(p.y),7)] for p in corners]),
        'zone':rec['zone'], 'angle_deg':rec['angle_deg'],
    })

for tag, cam, target in cameras:
    for rec in slots:
        projected = [world_to_camera_view(scene,cam,p) for p in slot_corners_world(rec)]
        front = all(p.z > 0 for p in projected)
        poly = [(float(p.x)*W,(1-float(p.y))*H) for p in projected] if front else []
        clipped = clip_poly(poly,W,H) if front else []
        full_area, visible_area = polygon_area(poly), polygon_area(clipped)
        fraction = min(1.0,max(0.0,visible_area/full_area)) if full_area>1e-9 else 0.0
        status = ('behind_camera' if not front else
                  'outside_frame' if visible_area<=1e-7 else
                  'partial_frame' if fraction<0.999 else 'inside_frame')
        if visible_area>1e-7:
            x1 = max(0,math.floor(min(p[0] for p in clipped)))
            y1 = max(0,math.floor(min(p[1] for p in clipped)))
            x2 = min(W,math.ceil(max(p[0] for p in clipped)))
            y2 = min(H,math.ceil(max(p[1] for p in clipped)))
        else:
            x1=y1=x2=y2=None
        static_camera.append({
            'image':'Parking_Cam_'+tag+'.png','camera':tag,
            'slot_id':rec['slot_id'],'row':rec['row'],'slot_index':rec['slot'],
            'frame_status':status,'in_frame':int(visible_area>1e-7),
            'frame_coverage_fraction':round(fraction,5),
            'roi_suitable_for_labeling':int(fraction>=0.05),
            'occlusion_checked':False,
            'image_width':W,'image_height':H,
            'bbox_xmin':x1,'bbox_ymin':y1,'bbox_xmax':x2,'bbox_ymax':y2,
            'polygon_pixel_unclipped':compact_json(round_points(poly)),
            'polygon_pixel_clipped':compact_json(round_points(clipped)),
            'angle_deg':rec['angle_deg'],
        })

camera_metadata = {
    'scene': 'V4 angled 60 degree parking lot',
    'camera_count':len(cameras),
    'roi_ground_truth_csv':'parking_slot_world_rois.csv',
    'roi_camera_csv':'parking_slot_camera_rois.csv',
    'roi_camera_json':'parking_slot_camera_rois.json',
    'ground_object':'V4_Asphalt_Base',
    'coordinate_system':'Blender world coordinates',
    'ground_world_bounds': {'xmin':wx0,'xmax':wx1,'ymin':wy0,'ymax':wy1},
    'camera_settings': {
        'height_world':CAMERA_HEIGHT_WORLD,
        'outside_margin_x_world':CAMERA_OUTSIDE_MARGIN_WORLD,
        'outside_margin_y_world':CAMERA_OUTSIDE_MARGIN_WORLD,
        'target_fraction_x':CAMERA_TARGET_FRACTION,
        'target_fraction_y':CAMERA_TARGET_FRACTION,
        'lens_mm':CAMERA_LENS_MM,
        'resolution':[W,H],
        'layout':'4 corners + 4 side midpoints + 1 overhead orthographic',
        'top_orthographic_scale':float(top_camera.data.ortho_scale),
    },
    'lighting':{'sun_energy':SUN_ENERGY,'world_strength':WORLD_STRENGTH,'exposure':EXPOSURE},
    'cameras':[],
}
for tag,cam,target in cameras:
    camera_metadata['cameras'].append({
        'tag':tag,'object_name':cam.name,'image':'Parking_Cam_'+tag+'.png',
        'position_world':[round(float(q),7) for q in cam.matrix_world.translation],
        'aim_point_world':[round(float(q),7) for q in target],
        'rotation_euler_radians':[round(float(q),7) for q in cam.rotation_euler],
        'matrix_world_rows':[[round(float(v),7) for v in row] for row in cam.matrix_world],
        'projection_type':cam.data.type,
        'orthographic_scale':float(cam.data.ortho_scale) if tag=='Top' else None,
        'lens_mm':float(cam.data.lens) if tag!='Top' else None,
        'sensor_width_mm':float(cam.data.sensor_width),
        'sensor_height_mm':float(cam.data.sensor_height),
        'sensor_fit':cam.data.sensor_fit,
        'resolution':[W,H],
    })

# ========================== 7. OUTPUT + AUGMENTATION PLAN ==========================
root = (os.path.abspath(os.path.expanduser(OUTPUT_ROOT_OVERRIDE)) if OUTPUT_ROOT_OVERRIDE
        else (os.path.dirname(bpy.data.filepath) if bpy.data.filepath
              else os.path.expanduser('~/Desktop')))
base_out = os.path.join(root, OUTPUT_FOLDER, BATCH_FOLDER_NAME)
os.makedirs(base_out,exist_ok=True)
common_out = os.path.join(base_out,'common')
os.makedirs(common_out,exist_ok=True)

def write_csv(path, rows, fields):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)

def write_json(path, data):
    with open(path,'w',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)

# Ground geometry is independent of occupancy; export a common catalogue.
write_csv(os.path.join(common_out,'parking_slot_geometry.csv'),static_world,list(static_world[0]))
write_json(os.path.join(common_out,'camera_metadata.json'),camera_metadata)
LEVEL_RANGES = (
    ('L1',0.,.2), ('L2',.2,.4), ('L3',.4,.6),
    ('L4',.6,.8), ('L5',.8,1.),
)
assert len(slots)==48, 'The original V4 angled layout must retain its 48 slots.'
assert 1<=MAX_SCENES_PER_LEVEL<=SCENES_PER_LEVEL
assert set(RUN_LEVELS).issubset({l for l,a,b in LEVEL_RANGES})
master_rng=random.Random(BATCH_SEED)
plan=[]
for level,lo,hi in LEVEL_RANGES:
    counts=[n for n in range(len(slots)+1) if (lo<=n/len(slots)<hi) or (level=='L5' and lo<=n/len(slots)<=hi)]
    # With only 48 bays, some 20%-wide intervals have just 9 or 10 distinct
    # achievable counts. If fewer than 10, reuse a count with a fresh layout seed.
    choices=(master_rng.sample(counts,SCENES_PER_LEVEL) if len(counts)>=SCENES_PER_LEVEL
             else [master_rng.choice(counts) for _ in range(SCENES_PER_LEVEL)])
    for index,n in enumerate(choices,1):
        plan.append({'level':level,'scene_id':'scene_%03d'%index,
                     'occupied_count':n,'vacant_count':len(slots)-n,
                     'occupancy_rate':round(n/len(slots),7),
                     'scene_seed':master_rng.randrange(1,2**31),'status':'not_started'})

manifest_fields=['level','scene_id','occupied_count','vacant_count','occupancy_rate',
                 'scene_seed','relative_dir','status']
manifest_path=os.path.join(base_out,'augmentation_manifest.csv')
def write_manifest():
    records=[]
    for r in plan:
        item=dict(r)
        item['relative_dir']=r['level']+'/'+r['scene_id']
        records.append(item)
    write_csv(manifest_path,records,manifest_fields)
write_manifest()

# ========================== 8. CARS FOR EACH SCENE ==========================
def create_cars(selected):
    created=[]
    for idx,rec in enumerate(slots):
        rec['occupied']=int(idx in selected)
        if idx not in selected or not CREATE_CARS:
            continue
        angle=rec['angle_deg']-90.0  # EXACT original V4 vehicle orientation
        cx,cy=rec['center_x_local'],rec['center_y_local']
        mat=CAR_MATS[idx%len(CAR_MATS)]
        created.append(box('Car_'+rec['slot_id']+'_Body',cx,cy,.51,1.7,4.1,.70,mat,angle))
        created.append(box('Car_'+rec['slot_id']+'_Cabin',cx,cy,1.03,1.39,2.2,.50,M['glass'],angle))
        a=math.radians(angle)
        ux,uy=math.cos(a),math.sin(a)
        vx,vy=-math.sin(a),math.cos(a)
        for sx in (-1,1):
            for sy in (-1,1):
                xx=cx+ux*sx*.80+vx*sy*1.22
                yy=cy+uy*sx*.80+vy*sy*1.22
                created.append(box('Car_'+rec['slot_id']+'_Tire_%d_%d'%(sx,sy),
                                   xx,yy,.36,.23,.42,.40,M['tire'],angle))
    bpy.context.view_layer.update()
    return created

def delete_cars(created):
    for ob in created:
        bpy.data.objects.remove(ob,do_unlink=True)
    bpy.context.view_layer.update()

expected_images=['Parking_Cam_'+tag+'.png' for tag,cam,target in cameras]
expected_data=['parking_slot_camera_rois.csv','parking_slot_world_rois.csv',
               'parking_slot_camera_rois.json','parking_slots_expanded_v2.csv',
               'camera_metadata.json','scene_metadata.json']

def is_complete(folder):
    return (os.path.isfile(os.path.join(folder,'completed.marker')) and
            all(os.path.getsize(os.path.join(folder,p))>0
                for p in expected_images+expected_data
                if os.path.isfile(os.path.join(folder,p))) and
            all(os.path.isfile(os.path.join(folder,p))
                for p in expected_images+expected_data))

orig_cam,orig_path=scene.camera,scene.render.filepath
chosen_plan=[r for r in plan if r['level'] in RUN_LEVELS and
             int(r['scene_id'].split('_')[1])<=MAX_SCENES_PER_LEVEL]
try:
    for i,item in enumerate(chosen_plan,1):
        folder=os.path.join(base_out,item['level'],item['scene_id'])
        os.makedirs(folder,exist_ok=True)
        if SKIP_COMPLETED_SCENES and is_complete(folder):
            item['status']='completed'
            write_manifest()
            print('[%d/%d] SKIP %s/%s'% (i,len(chosen_plan),item['level'],item['scene_id']))
            continue
        marker=os.path.join(folder,'completed.marker')
        if os.path.isfile(marker): os.remove(marker)
        item['status']='running';write_manifest()
        r=random.Random(item['scene_seed'])
        selection=set(r.sample(range(len(slots)),item['occupied_count']))
        created=[]
        try:
            created=create_cars(selection)
            occupied={rec['slot_id']:rec['occupied'] for rec in slots}
            world_rows=[]
            for row in static_world:
                x=dict(row)
                x['occupied']=occupied[x['slot_id']]
                x['state']='occupied' if x['occupied'] else 'vacant'
                world_rows.append(x)
            camera_rows=[]
            per_image={tag:[] for tag,cam,target in cameras}
            for row in static_camera:
                x=dict(row)
                x['occupied']=occupied[x['slot_id']]
                x['state']='occupied' if x['occupied'] else 'vacant'
                camera_rows.append(x)
                per_image[x['camera']].append(x)
            write_csv(os.path.join(folder,'parking_slot_world_rois.csv'),world_rows,list(world_rows[0]))
            write_csv(os.path.join(folder,'parking_slot_camera_rois.csv'),camera_rows,list(camera_rows[0]))
            write_json(os.path.join(folder,'parking_slot_camera_rois.json'),{
                'description':'Projected angled V4 bay footprint (no occlusion testing)',
                'pixel_coordinate_origin':'top-left','resolution':[W,H],
                'total_slots':len(slots),'occupied_slots':sum(occupied.values()),
                'camera_count':len(cameras),'cameras':per_image,
            })
            records=[]
            for rec in slots:
                ccx,ccy,_=world_xyz(rec['center_x_local'],rec['center_y_local'])
                records.append({
                    'slot_id':rec['slot_id'],'row':rec['row'],'index':rec['slot'],
                    'category':rec['category'],'occupied':rec['occupied'],
                    'center_x_local':rec['center_x_local'],'center_y_local':rec['center_y_local'],
                    'center_x_world':ccx,'center_y_world':ccy,
                    'width_world':SLOT_WIDTH*PARKING_SCALE,
                    'depth_world':SLOT_DEPTH*PARKING_SCALE,
                    'zone':rec['zone'],'angle_deg':rec['angle_deg'],
                    'polygon_world_xy':world_rows[len(records)]['polygon_world_xy'],
                })
            write_csv(os.path.join(folder,'parking_slots_expanded_v2.csv'),records,list(records[0]))
            write_json(os.path.join(folder,'camera_metadata.json'),camera_metadata)
            write_json(os.path.join(folder,'scene_metadata.json'),{
                'version':VERSION,'layout':'V4 angled 60 degrees',
                'level':item['level'],'scene_id':item['scene_id'],
                'scene_seed':item['scene_seed'],'total_slots':len(slots),
                'occupied_count':item['occupied_count'],'vacant_count':item['vacant_count'],
                'occupancy_rate':item['occupancy_rate'],'camera_count':len(cameras),
                'parking_angle_degrees':ANGLE_DEG,
                'route_planning_removed':True,
            })
            for tag,cam,target in cameras:
                scene.camera=cam
                path=os.path.join(folder,'Parking_Cam_'+tag+'.png')
                scene.render.filepath=path
                bpy.ops.render.render(write_still=True)
                if not os.path.isfile(path) or os.path.getsize(path)==0:
                    raise RuntimeError('Failed to render '+path)
            with open(marker,'w',encoding='utf-8') as f:
                f.write('completed\n')
            item['status']='completed';write_manifest()
            print('[%d/%d] DONE %s/%s : %d/%d occupied' %
                  (i,len(chosen_plan),item['level'],item['scene_id'],
                   item['occupied_count'],len(slots)))
        except Exception:
            item['status']='failed';write_manifest()
            raise
        finally:
            delete_cars(created)
finally:
    scene.camera=orig_cam
    scene.render.filepath=orig_path
    write_manifest()

print('V4 DATASET FINISHED. Scenes:',len(chosen_plan),
      'expected images:',len(chosen_plan)*9,'output:',base_out)
