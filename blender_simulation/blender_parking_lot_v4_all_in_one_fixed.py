# Blender 5.3.0 - Parking Lot V4 FIXED, 60-degree angled parking
# ONE RUN: angled bays + one-way loop + center access road + cars + Dijkstra
#          + four low oblique cameras + four PNGs + CSV/JSON.
# Run from Blender Scripting > Open > Run Script.
# All generated v4 geometry belongs to one collection/controller.
# Existing v2/v3 generated collections are preserved; optionally hidden.

import argparse
import csv
import json
import math
import os
import random
import heapq
import sys
from collections import defaultdict

import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ========================== 1. SETTINGS ==========================
VERSION = 'V4_ANGLED_60'
LOT_COLLECTION = 'Generated_Parking_V4_Angled'
CAMERA_COLLECTION = 'Parking_Cameras_V4_Angled'
CONTROLLER_NAME = 'Parking_Lot_V4_Controller'
OUTPUT_FOLDER = 'parking_v4_outputs'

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
SHOW_EXAMPLE_ROUTE = True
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
RESOLUTION_X, RESOLUTION_Y = 1280, 720
RENDER_ALL_CAMERAS = True
SUN_ENERGY, WORLD_STRENGTH, EXPOSURE = 1.8, 0.55, -0.40

cli = argparse.ArgumentParser(description="Render the angled parking scene and export its layout.")
cli.add_argument("--output-dir")
cli.add_argument("--hide-example-route", action="store_true")
args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
SHOW_EXAMPLE_ROUTE = SHOW_EXAMPLE_ROUTE and not args.hide_example_route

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

# ========================== 5. CARS ==========================
if CREATE_CARS:
    selected = set(random.sample(range(len(slots)), round(len(slots)*OCCUPANCY_RATE)))
    for idx, rec in enumerate(slots):
        if idx not in selected:
            continue
        rec['occupied'] = 1
        angle = rec['angle_deg'] - 90.0  # car long axis aligns with slanted bay edge
        cx, cy = rec['center_x_local'], rec['center_y_local']
        mat = CAR_MATS[idx % len(CAR_MATS)]
        box('Car_'+rec['slot_id']+'_Body', cx, cy, .51,
            1.7, 4.1, .70, mat, angle)
        box('Car_'+rec['slot_id']+'_Cabin', cx, cy, 1.03,
            1.39, 2.2, .50, M['glass'], angle)
        # Four simple tires placed consistently in the rotated vehicle frame.
        a = math.radians(angle)
        ux, uy = math.cos(a), math.sin(a)
        vx, vy = -math.sin(a), math.cos(a)
        for sx in (-1, 1):
            for sy in (-1, 1):
                wx = cx + ux*sx*.80 + vx*sy*1.22
                wy = cy + uy*sx*.80 + vy*sy*1.22
                box(f'Car_{rec["slot_id"]}_Tire_{sx}_{sy}',
                    wx, wy, .36, .23, .42, .40, M['tire'], angle)

# ========================== 6. DIRECTED ROAD GRAPH ==========================
nodes = []
edges = []
node_local = {}

def add_node(node_id, x, y, kind, slot_id=''):
    if node_id in node_local:
        raise ValueError('Duplicate node: '+node_id)
    node_local[node_id] = (x, y)
    wx, wy, wz = world_xyz(x, y)
    nodes.append({'node_id': node_id, 'x_local': round(x,5), 'y_local': round(y,5),
                  'world_x':round(wx,5), 'world_y':round(wy,5), 'world_z':round(wz,5),
                  'node_type': kind, 'slot_id':slot_id})
    return node_id


def add_edge(edge_id, u, v, both=False, kind='driving_lane', slot_id=''):
    def record(a, b, suffix):
        xa, ya = node_local[a]
        xb, yb = node_local[b]
        distance = math.hypot(xb-xa, yb-ya)*PARKING_SCALE
        # Two different junction IDs can represent the same physical intersection.
        # Their connection must NOT be dropped: Dijkstra supports zero-cost edges.
        # Otherwise the center entry road is disconnected from both parking aisles.
        edges.append({'edge_id':edge_id+suffix, 'from_node':a, 'to_node':b,
                      'weight':round(distance,6), 'edge_type':kind, 'slot_id':slot_id})
    record(u, v, '_F')
    if both:
        record(v, u, '_R')


def sample_axis(a, b, step=3.0):
    n = int(math.ceil(abs(b-a)/step))
    return [a+(b-a)*i/n for i in range(n+1)]

# Sample a node at each stall's x-projection; ensures access connectors
# remain on the road rather than crossing unrelated parking stalls.
x_positions = sorted(set([WEST_ROAD_X, EAST_ROAD_X] +
                         [round(rec['access_x_local'],6) for rec in slots]))
upper_ids = [add_node(f'UPPER_{i:03d}', x, UPPER_AISLE_Y, 'lane')
             for i,x in enumerate(x_positions)]
lower_ids = [add_node(f'LOWER_{i:03d}', x, LOWER_AISLE_Y, 'lane')
             for i,x in enumerate(x_positions)]
main_ids = [add_node(f'MAIN_{i:03d}', x, 0.0, 'lane')
            for i,x in enumerate(x_positions)]
for i in range(len(x_positions)-1):
    add_edge(f'UPPER_E{i}', upper_ids[i+1], upper_ids[i])  # westbound
    add_edge(f'LOWER_E{i}', lower_ids[i], lower_ids[i+1])  # eastbound
    add_edge(f'MAIN_E{i}', main_ids[i], main_ids[i+1])    # eastbound

# Connector road: west down, east up. Nodes at upper/main/lower junctions.
west_middle = add_node('WEST_MIDDLE', WEST_ROAD_X, 0, 'junction')
east_middle = add_node('EAST_MIDDLE', EAST_ROAD_X, 0, 'junction')
add_edge('WEST_TOP_TO_MIDDLE', upper_ids[0], west_middle)
add_edge('WEST_MIDDLE_TO_BOTTOM', west_middle, lower_ids[0])
add_edge('EAST_BOTTOM_TO_MIDDLE', lower_ids[-1], east_middle)
add_edge('EAST_MIDDLE_TO_TOP', east_middle, upper_ids[-1])
# Center access road joins to eastern rising connector.
add_edge('MAIN_TO_EAST_CONNECTOR', main_ids[-1], east_middle)

# Entry into center road, exit from east lower connector.
entry_id = add_node('ENTRY', -27.0, 0.0, 'entry')
exit_junction = add_node('EXIT_JUNCTION', EAST_ROAD_X, -22, 'junction')
exit_id = add_node('EXIT', EAST_ROAD_X, -26, 'exit')
add_edge('ENTRY_TO_MAIN', entry_id, main_ids[0], kind='entry')
# Exit spur can be taken while progressing from lower to upper connector.
add_edge('LOWER_TO_EXIT_JUNCTION', lower_ids[-1], exit_junction, kind='exit')
add_edge('EXIT_JUNCTION_TO_EXIT', exit_junction, exit_id, kind='exit')

# Connect both directions between a bay and its driving aisle.
for rec in slots:
    lane_ids = upper_ids if rec['zone'] == 'A' else lower_ids
    lane_id = min(lane_ids,
                  key=lambda nid: abs(node_local[nid][0]-rec['access_x_local']))
    access_id = add_node('ACCESS_'+rec['slot_id'],
                         rec['access_x_local'], rec['access_y_local'],
                         'parking_access', rec['slot_id'])
    bay_id = add_node('SLOT_'+rec['slot_id'],
                      rec['center_x_local'], rec['center_y_local'],
                      'parking_slot', rec['slot_id'])
    add_edge('LANE_ACCESS_'+rec['slot_id'], lane_id, access_id,
             both=True, kind='parking_connector', slot_id=rec['slot_id'])
    add_edge('ACCESS_BAY_'+rec['slot_id'], access_id, bay_id,
             both=True, kind='parking_connector', slot_id=rec['slot_id'])
    rec['access_node_id'] = access_id
    rec['target_node_id'] = bay_id

# Dijkstra: reachable vacant bays from entry, with a realistic directed network.
def dijkstra(source):
    adjacency = defaultdict(list)
    for e in edges:
        adjacency[e['from_node']].append((e['to_node'],e['weight']))
    distances = {source:0.0}
    prev = {}
    queue = [(0.0, source)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > distances.get(node, float('inf')):
            continue
        for nxt, weight in adjacency[node]:
            alt = cost+weight
            if alt < distances.get(nxt, float('inf')):
                distances[nxt] = alt
                prev[nxt] = node
                heapq.heappush(queue, (alt, nxt))
    return distances, prev


def reconstruct(source, target, prev):
    if source == target:
        return [source]
    if target not in prev:
        return []
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return list(reversed(path))

distances, previous = dijkstra('ENTRY')
reachable_slots = [rec for rec in slots if rec['target_node_id'] in distances]
if len(reachable_slots) != len(slots):
    raise RuntimeError(f'Only {len(reachable_slots)}/{len(slots)} bays reachable from ENTRY')
available_slots = [rec for rec in slots if rec['occupied']==0]
example_destination = min(available_slots,
                          key=lambda rec:distances[rec['target_node_id']]) if available_slots else None
example_route = []
if example_destination:
    ids = reconstruct('ENTRY', example_destination['target_node_id'], previous)
    for index,nid in enumerate(ids):
        x,y = node_local[nid]
        wx,wy,wz = world_xyz(x,y)
        example_route.append({'step':index, 'node_id':nid, 'world_x':wx,
                              'world_y':wy, 'world_z':wz})
    if SHOW_EXAMPLE_ROUTE:
        for i in range(len(ids)-1):
            # Mark the route in orange above existing road markings.
            seg = segment('Example_Route_'+str(i), node_local[ids[i]],
                          node_local[ids[i+1]], .18, M['yellow'], .025, .30)

# ========================== 7. OUTPUT CSV / JSON ==========================
blend_path = bpy.data.filepath
base_dir = os.path.dirname(blend_path) if blend_path else os.path.expanduser('~/Desktop')
output_dir = os.path.abspath(args.output_dir or os.path.join(base_dir, OUTPUT_FOLDER))
os.makedirs(output_dir, exist_ok=True)


def write_csv(filename, rows, fieldnames):
    file_path = os.path.join(output_dir, filename)
    with open(file_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return file_path

# Four corners of each angled stall in 2D world coordinates for OpenCV ROI.
export_slots = []
for rec in slots:
    item = {k:rec[k] for k in ('slot_id','row','slot','zone','category',
                               'angle_deg','occupied','center_x_local',
                               'center_y_local','access_x_local','access_y_local',
                               'access_node_id','target_node_id')}
    cx,cy,_ = world_xyz(rec['center_x_local'],rec['center_y_local'])
    item['world_x'] = cx
    item['world_y'] = cy
    for k, (x,y) in enumerate(rec['corner_points_local'], 1):
        wx,wy,_ = world_xyz(x,y)
        item[f'p{k}_world_x'] = wx
        item[f'p{k}_world_y'] = wy
    export_slots.append(item)
write_csv('parking_slots_v4.csv',export_slots,list(export_slots[0].keys()))
write_csv('route_nodes_v4.csv',nodes,list(nodes[0].keys()))
write_csv('route_edges_v4.csv',edges,list(edges[0].keys()))
write_csv('example_route_v4.csv',example_route,
          ['step','node_id','world_x','world_y','world_z'])

# Export the existing planner's results so consumers can apply their own occupancy data.
routes_by_slot = {
    rec['slot_id']: {
        'target_node_id': rec['target_node_id'],
        'distance_world': distances[rec['target_node_id']],
        'node_ids': reconstruct('ENTRY', rec['target_node_id'], previous),
    }
    for rec in reachable_slots
}
with open(os.path.join(output_dir, 'routes_v4.json'), 'w', encoding='utf-8') as f:
    json.dump({'algorithm': 'Dijkstra', 'source_node': 'ENTRY', 'routes': routes_by_slot},
              f, indent=2, allow_nan=False)

# ========================== 8. LOW-ANGLE CAMERA SETUP ==========================
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'   # Blender 5.3
scene.render.resolution_x = RESOLUTION_X
scene.render.resolution_y = RESOLUTION_Y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False
scene.view_settings.view_transform = 'AgX'
for contrast_look in ('AgX - Medium High Contrast','Medium High Contrast'):
    try:
        scene.view_settings.look = contrast_look
        break
    except (TypeError, ValueError):
        continue
scene.view_settings.exposure = EXPOSURE
scene.view_settings.gamma = 1.0

if scene.world is None:
    scene.world = bpy.data.worlds.new('V4_World')
world = scene.world
world.use_nodes = True
background = world.node_tree.nodes.get('Background')
if background is None:
    background = world.node_tree.nodes.new('ShaderNodeBackground')
    out = world.node_tree.nodes.get('World Output')
    if out:
        world.node_tree.links.new(background.outputs['Background'],out.inputs['Surface'])
background.inputs['Color'].default_value = (.48,.50,.54,1)
background.inputs['Strength'].default_value = WORLD_STRENGTH

# Disable previous Sun lights while rendering v4 to avoid washed-out images.
for obj in bpy.data.objects:
    if obj.type == 'LIGHT' and obj.data.type == 'SUN' and obj.name != 'V4_Parking_Sun':
        obj.hide_render = True
sun_data = bpy.data.lights.new('V4_Parking_Sun_Data','SUN')
sun = bpy.data.objects.new('V4_Parking_Sun',sun_data)
cam_collection.objects.link(sun)
sun_data.energy = SUN_ENERGY
sun_data.angle = math.radians(8)
sun.rotation_euler = (math.radians(38),math.radians(-18),math.radians(25))

# Exclude other generated parking environments from both render and viewport.
if HIDE_OTHER_GENERATED_LOTS:
    for old_col in bpy.data.collections:
        if old_col != lot_collection and old_col.name.startswith(('Generated_Parking','Python_Parking_Lot')):
            old_col.hide_render = True
            old_col.hide_viewport = True
        if old_col != cam_collection and old_col.name.startswith(('Parking_Cameras','Parking_Cam_')):
            old_col.hide_render = True
            old_col.hide_viewport = True

# Four geometric corners; aim into each local quadrant instead of at lot center.
world_min_x,world_min_y,_ = world_xyz(LOT_MIN_X,LOT_MIN_Y)
world_max_x,world_max_y,_ = world_xyz(LOT_MAX_X,LOT_MAX_Y)
world_center_x = (world_min_x + world_max_x)/2
world_center_y = (world_min_y + world_max_y)/2
world_ground_z = world_xyz(0,0,GROUND_THICKNESS)[2]
ground_surface_z = world_xyz(0, 0, GROUND_THICKNESS / 2)[2]
ground_world_corners = [
    [world_min_x, world_max_y], [world_max_x, world_max_y],
    [world_max_x, world_min_y], [world_min_x, world_min_y],
]

camera_specs = [
    ('Parking_Cam_Front_Left', world_min_x-CAMERA_OUTSIDE_MARGIN_WORLD,
     world_min_y-CAMERA_OUTSIDE_MARGIN_WORLD),
    ('Parking_Cam_Front_Right', world_max_x+CAMERA_OUTSIDE_MARGIN_WORLD,
     world_min_y-CAMERA_OUTSIDE_MARGIN_WORLD),
    ('Parking_Cam_Rear_Left', world_min_x-CAMERA_OUTSIDE_MARGIN_WORLD,
     world_max_y+CAMERA_OUTSIDE_MARGIN_WORLD),
    ('Parking_Cam_Rear_Right',world_max_x+CAMERA_OUTSIDE_MARGIN_WORLD,
     world_max_y+CAMERA_OUTSIDE_MARGIN_WORLD),
]

cameras = []
for name,x,y in camera_specs:
    cam_data = bpy.data.cameras.new(name+'_Data')
    cam_data.lens = CAMERA_LENS_MM
    cam_data.clip_end = 500.0
    cam = bpy.data.objects.new(name,cam_data)
    cam_collection.objects.link(cam)
    cam.location = (x,y,world_ground_z+CAMERA_HEIGHT_WORLD)
    tx = x + (world_center_x-x)*CAMERA_TARGET_FRACTION
    ty = y + (world_center_y-y)*CAMERA_TARGET_FRACTION
    target = Vector((tx,ty,world_ground_z))
    cam.rotation_euler = (target-cam.location).to_track_quat('-Z','Y').to_euler()
    cameras.append((cam,target))

bpy.context.view_layer.update()
camera_meta = []
for cam,target in cameras:
    image_ground_corners = []
    for x, y in ground_world_corners:
        point = world_to_camera_view(scene, cam, Vector((x, y, ground_surface_z)))
        image_ground_corners.append([point.x * RESOLUTION_X - .5,
                                     (1 - point.y) * RESOLUTION_Y - .5])
    camera_meta.append({
        'name':cam.name,
        'image':cam.name+'.png',
        'position_world':list(cam.location),
        'rotation_euler_rad':list(cam.rotation_euler),
        'target_world':list(target),
        'lens_mm':cam.data.lens,
        'sensor_width_mm':cam.data.sensor_width,
        'matrix_world':[[float(v) for v in row] for row in cam.matrix_world],
        'resolution':[RESOLUTION_X,RESOLUTION_Y],
        'image_ground_corners': image_ground_corners,
    })

with open(os.path.join(output_dir,'camera_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({'version':VERSION,'cameras':camera_meta,
               'ground_world_corners': ground_world_corners,
               'example_route_visible': SHOW_EXAMPLE_ROUTE,
               'camera_height_world':CAMERA_HEIGHT_WORLD,
               'camera_target_fraction':CAMERA_TARGET_FRACTION,
               'rendered':RENDER_ALL_CAMERAS},f,ensure_ascii=False,indent=2)

with open(os.path.join(output_dir,'parking_v4_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({'version':VERSION,'angle_deg':ANGLE_DEG,'total_slots':len(slots),
               'occupied':sum(s['occupied'] for s in slots),
               'zones':['A','B'],'scale':PARKING_SCALE,
               'origin':[ORIGIN_X,ORIGIN_Y,ORIGIN_Z],
               'entry':'ENTRY','exit':'EXIT',
               'route_nodes':len(nodes),'route_edges':len(edges),
               'reachable_slots':len(reachable_slots),
               'example_destination':example_destination['slot_id'] if example_destination else None},
              f,ensure_ascii=False,indent=2)

rendered_paths = []
if RENDER_ALL_CAMERAS:
    for cam,target in cameras:
        scene.camera = cam
        path = os.path.join(output_dir,cam.name+'.png')
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        if not os.path.isfile(path):
            raise RuntimeError('Image not created: '+path)
        rendered_paths.append(path)

# Keep the scene camera set to the first camera for easy inspection.
if cameras:
    scene.camera = cameras[0][0]

print('='*65)
print('PARKING V4 ANGLED (ONE-RUN) FINISHED')
print('Parking angle:',ANGLE_DEG)
print('Spaces:',len(slots),'Occupied:',sum(s['occupied'] for s in slots))
print('Road nodes:',len(nodes),'edges:',len(edges))
print('Reachable slots:',len(reachable_slots))
print('Cameras:',len(cameras),'Rendered PNG:',len(rendered_paths))
print('Output:',output_dir)
if RENDER_ALL_CAMERAS and len(rendered_paths)==4:
    print('SUCCESS: all 4 camera PNGs saved.')
print('='*65)
