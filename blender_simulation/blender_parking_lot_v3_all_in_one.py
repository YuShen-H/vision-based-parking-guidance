# Blender 5.3.0 - Parking Lot V3: Asymmetric Two-Zone Campus Lot
# Single Run Script: map -> vehicles -> route graph + Dijkstra -> CSV ->
# four low-angle overlapping cameras -> daylight -> four PNG + JSON.
# V2.4 / V2.6 collections are preserved but hidden from render/view.
# All camera coordinates, CSV coordinates, and road weights use world coordinates.

import bpy
import csv
import json
import math
import os
import random
import heapq
from collections import defaultdict
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ======================== 1. USER SETTINGS ========================
SCENE_VERSION = 'V3_ASYMMETRIC'
COLLECTION_NAME = 'Generated_Parking_V3_Asymmetric'
CAMERA_COLLECTION_NAME = 'Parking_Cameras_V3_Asymmetric'
CONTROLLER_NAME = 'Parking_Lot_V3_Controller'
OUTPUT_FOLDER = 'parking_v3_outputs'

PARKING_SCALE = 0.20
ORIGIN_X = -1.0
ORIGIN_Y = -9.0
ORIGIN_Z = 0.0
SLOT_WIDTH = 2.50
SLOT_DEPTH = 5.0
AISLE_WIDTH = 6.0
ROAD_WIDTH = 6.0
OCCUPANCY_RATE = 0.80
RANDOM_SEED = 35
CREATE_CARS = True
SHOW_EXAMPLE_ROUTE = True
RENDER_ALL_CAMERAS = True
HIDE_OTHER_GENERATED_LOTS = True

# Asymmetric layout: west has 4 rows x 10 slots, east has 6 rows x 10.
SLOTS_PER_BANK = 10
WEST_AISLES = [-16.0, 16.0]
EAST_AISLES = [-32.0, 0.0, 32.0]
WEST_X_MIN, WEST_X_MAX = -38.0, -13.0
EAST_X_MIN, EAST_X_MAX = 13.0, 38.0
WEST_ROAD_X, CENTRAL_ROAD_X, EAST_ROAD_X = -45.0, 0.0, 45.0
WEST_Y_MIN, WEST_Y_MAX = -29.0, 29.0
EAST_Y_MIN, EAST_Y_MAX = -44.0, 44.0

# Low oblique cameras: deliberately do NOT capture the entire lot.
CAMERA_HEIGHT_WORLD = 3.40
CAMERA_OUTSIDE_MARGIN_X = 0.80
CAMERA_OUTSIDE_MARGIN_Y = 0.80
CAMERA_LENS_MM = 24.0
CAMERA_TARGET_FRACTION = 0.43  # per-axis travel from corner toward center
RESOLUTION_X, RESOLUTION_Y = 1280, 720
SUN_ENERGY, WORLD_STRENGTH, EXPOSURE = 1.8, 0.55, -0.40
FRAME_OVERLAP_GRID = 25  # estimated shared ground coverage, ignoring occlusion

assert 0.0 <= OCCUPANCY_RATE <= 1.0
assert PARKING_SCALE > 0 and SLOTS_PER_BANK > 0
random.seed(RANDOM_SEED)

# ======================== 2. SAFE COLLECTION SETUP ========================
def remove_collection(name):
    old = bpy.data.collections.get(name)
    if old is not None:
        for obj in list(old.all_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(old)

remove_collection(COLLECTION_NAME)
remove_collection(CAMERA_COLLECTION_NAME)
col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(col)
ctrl = bpy.data.objects.new(CONTROLLER_NAME, None)
col.objects.link(ctrl)
ctrl.empty_display_type = 'CIRCLE'
ctrl.empty_display_size = 1.5
ctrl.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
ctrl.scale = (PARKING_SCALE,) * 3


def world_xy(x, y):
    return (ORIGIN_X + PARKING_SCALE * x, ORIGIN_Y + PARKING_SCALE * y)


def world_xyz(x, y, z=0):
    wx, wy = world_xy(x, y)
    return [wx, wy, ORIGIN_Z + PARKING_SCALE * z]


def material(name, color, roughness=0.82):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf:
        bsdf.inputs['Base Color'].default_value = (*color, 1)
        bsdf.inputs['Roughness'].default_value = roughness
    return mat

M = {
    'asphalt': material('V3_Asphalt', (.19, .23, .27)),
    'road': material('V3_Road', (.16, .19, .23)),
    'white': material('V3_White', (.93, .94, .92)),
    'yellow': material('V3_Yellow', (.96, .66, .07)),
    'grass': material('V3_Grass', (.17, .36, .17)),
    'soil': material('V3_Soil', (.26, .19, .12)),
    'curb': material('V3_Concrete', (.51, .55, .56)),
    'shrub': material('V3_Shrub', (.13, .29, .12)),
    'glass': material('V3_Glass', (.075, .15, .21), .25),
    'tire': material('V3_Tire', (.035, .04, .045)),
    'route': material('V3_Route', (1.0, .29, .03)),
    'blue': material('V3_Car_Blue', (.05, .23, .50)),
    'red': material('V3_Car_Red', (.61, .08, .06)),
    'silver': material('V3_Car_Silver', (.65, .70, .73)),
    'white_car': material('V3_Car_White', (.85, .88, .87)),
}
CAR_MATS = [M['blue'], M['red'], M['white_car'], M['silver']]


def mesh_obj(name, verts, faces, mat):
    mesh = bpy.data.meshes.new(name + '_Mesh')
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    col.objects.link(ob)
    ob.parent = ctrl
    return ob


def box(name, x, y, z, dx, dy, dz, mat, bevel=0.0):
    a, b, c = dx / 2, dy / 2, dz / 2
    vertices = [(x-a,y-b,z-c),(x+a,y-b,z-c),(x+a,y+b,z-c),(x-a,y+b,z-c),
                (x-a,y-b,z+c),(x+a,y-b,z+c),(x+a,y+b,z+c),(x-a,y+b,z+c)]
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    ob = mesh_obj(name, vertices, faces, mat)
    if bevel:
        mod = ob.modifiers.new('Rounded_Edges','BEVEL')
        mod.width = bevel
        mod.segments = 2
        ob.modifiers.new('Weighted_Normals','WEIGHTED_NORMAL')
    return ob


def arrow(name, x, y, direction_x, direction_y, mat=None, z=.225, size=1.0):
    mat = mat or M['white']
    dx, dy = direction_x, direction_y
    px, py = -dy, dx
    box(name + '_Shaft', x-dx*.38*size, y-dy*.38*size, z,
        0.075*size if dx == 0 else 1.05*size,
        0.075*size if dy == 0 else 1.05*size, .016, mat)
    tip = (x+dx*.8*size, y+dy*.8*size, z+.012)
    bx, by = x+dx*.05*size, y+dy*.05*size
    verts = [tip, (bx+px*.4*size, by+py*.4*size, z+.012),
             (bx-px*.4*size, by-py*.4*size, z+.012)]
    return mesh_obj(name + '_Tip', verts, [(0,1,2)], mat)


def text_obj(name, body, x, y, z=.24, size=.75, mat=None):
    cu = bpy.data.curves.new(name + '_Text', 'FONT')
    cu.body, cu.size = body, size
    ob = bpy.data.objects.new(name, cu)
    col.objects.link(ob)
    ob.parent = ctrl
    ob.location = (x, y, z)
    cu.materials.append(mat or M['yellow'])
    return ob


def strip_between(name, a, b, width, mat, z=.235):
    ax, ay = a
    bx, by = b
    dx, dy = bx-ax, by-ay
    length = math.hypot(dx, dy)
    # Make the line local to its own origin so rotation does not shift it.
    ob = box(name, 0, 0, z, length, width, .014, mat)
    ob.location = ((ax+bx)/2, (ay+by)/2, 0)
    ob.rotation_euler.z = math.atan2(dy, dx)
    return ob

# ======================== 3. ASYMMETRIC V3 MAP ========================
# Ground uses two different-size pads connected via a main north-south spine.
box('Parking_Asphalt_West_V3', -24.0, 0, -.075, 48, WEST_Y_MAX-WEST_Y_MIN,
    .15, M['asphalt'], .1)
box('Parking_Asphalt_East_V3', 24.0, 0, -.075, 48, EAST_Y_MAX-EAST_Y_MIN,
    .15, M['asphalt'], .1)

# Three vertical corridors. Main central spine joins all five cross aisles.
box('Road_West_Connector', WEST_ROAD_X, 0, .17, ROAD_WIDTH,
    WEST_Y_MAX-WEST_Y_MIN, .04, M['road'])
box('Road_Central_Spine', CENTRAL_ROAD_X, 0, .17, ROAD_WIDTH,
    EAST_Y_MAX-EAST_Y_MIN, .04, M['road'])
box('Road_East_Connector', EAST_ROAD_X, 0, .17, ROAD_WIDTH,
    EAST_Y_MAX-EAST_Y_MIN, .04, M['road'])

for i, y in enumerate(WEST_AISLES):
    box(f'West_Aisle_{i+1}', -22.5, y, .18, 45.0, AISLE_WIDTH, .045, M['road'])
for i, y in enumerate(EAST_AISLES):
    box(f'East_Aisle_{i+1}', 22.5, y, .18, 45.0, AISLE_WIDTH, .045, M['road'])

# Entry from south and exit from north on the central road.
ENTRY_LOCAL = (0.0, -44.0)
EXIT_LOCAL = (0.0, 44.0)
text_obj('V3_ENTRY', 'ENTRY', -2.4, -42.2)
text_obj('V3_EXIT', 'EXIT', 0.9, 41.3)
arrow('Entry_Arrow', 0, -38, 0, 1, M['yellow'])
arrow('Exit_Arrow', 0, 38, 0, 1, M['yellow'])

# Line markings: dashed lane divider, turning arrows and walkways.
for corridor, x, ylo, yhi in [('WEST', WEST_ROAD_X, -27, 27),
                              ('CENTER', 0, -41, 41),
                              ('EAST', EAST_ROAD_X, -41, 41)]:
    for index, y in enumerate(range(ylo + 3, yhi - 2, 6)):
        box(f'{corridor}_Center_Dash_{index}', x, y, .236, .075, 2.0, .012, M['yellow'])
for side, aisles, xa, xb in [('W', WEST_AISLES, -43, -2),
                             ('E', EAST_AISLES, 2, 43)]:
    for ai, y in enumerate(aisles):
        for k, x in enumerate(range(xa + 4, xb - 1, 7)):
            box(f'{side}_Aisle_Dash_{ai}_{k}', x, y, .237, 1.8, .07, .012, M['yellow'])
            arrow(f'{side}_RoadArrow_{ai}_{k}', x, y-1.2,
                  1 if (ai % 2 == 0) else -1, 0, M['white'], size=.7)

# Crosswalks at selected junctions (including T-junctions).
for ix, (x, y) in enumerate([(-45,-16),(-45,16),(0,-32),(0,0),(0,32),
                             (45,-32),(45,0),(45,32)]):
    for i in range(5):
        box(f'Crosswalk_{ix}_{i}', x-1.4+i*.7, y+3.3, .243,
            .34, 2.4, .025, M['white'])

# Parking rows in each zone, all standard (no EV, no accessible slots).
slot_records = []


def add_zone(zone, x_min, aisle_centers):
    global slot_records
    for ai, aisle_y in enumerate(aisle_centers):
        for side in (-1, 1):
            # Two parking banks for each aisle: left/right in Y.
            row_y = aisle_y + side * (AISLE_WIDTH/2 + SLOT_DEPTH/2)
            row_number = ai*2 + (1 if side < 0 else 2)
            facing = 'north' if side < 0 else 'south'
            end_y = row_y + side * (SLOT_DEPTH/2)
            strip_between(f'{zone}_R{row_number}_Back', (x_min, end_y),
                          (x_min+SLOTS_PER_BANK*SLOT_WIDTH, end_y),
                          .045, M['white'])
            for s in range(SLOTS_PER_BANK + 1):
                x = x_min + s*SLOT_WIDTH
                strip_between(f'{zone}_R{row_number}_Div_{s}',
                              (x, row_y-SLOT_DEPTH/2),
                              (x, row_y+SLOT_DEPTH/2), .045, M['white'])
            for s in range(SLOTS_PER_BANK):
                x = x_min + (s+.5)*SLOT_WIDTH
                ident = f'{zone}_R{row_number:02d}_S{s+1:02d}'
                access_y = row_y - side*(SLOT_DEPTH/2 + .8)
                slot_records.append({
                    'slot_id':ident, 'zone':zone, 'row':row_number, 'slot':s+1,
                    'category':'standard', 'facing':facing,
                    'center_x_local':x, 'center_y_local':row_y,
                    'access_x_local':x, 'access_y_local':access_y,
                    'occupied':0, 'target_node_id':'SLOT_'+ident,
                    'access_node_id':'ACCESS_'+ident,
                })

add_zone('WEST', WEST_X_MIN, WEST_AISLES)
add_zone('EAST', EAST_X_MIN, EAST_AISLES)
assert len(slot_records) == 100

# Landscaped divider near the outside of the two zones; not inside driving roads.
for zone, ranges in [
    ('WEST', [(-26.2, -15.0), (15.0, 26.2)]),
    ('EAST', [(-40.8, -32.5), (32.5, 40.8)]),
]:
    # Curbed planted strips away from the parking rows and crossing centerlines.
    cx = -9.0 if zone == 'WEST' else 9.0
    for j, (ya, yb) in enumerate(ranges):
        center_y = (ya+yb)/2
        box(f'{zone}_Green_Bed_{j}', cx, center_y, .13,
            2.0, (yb-ya), .10, M['curb'], .08)
        box(f'{zone}_Green_Soil_{j}', cx, center_y, .205,
            1.7, (yb-ya)-.2, .055, M['grass'], .08)
        for i in range(3):
            yy = ya + (i+1)*(yb-ya)/4
            box(f'{zone}_Shrub_{j}_{i}', cx, yy, .42,
                .8, .8, .38, M['shrub'], .15)

# ======================== 4. RANDOM VEHICLE OCCUPANCY ========================
chosen = list(range(len(slot_records)))
random.shuffle(chosen)
occupied_set = set(chosen[:round(len(chosen)*OCCUPANCY_RATE)]) if CREATE_CARS else set()
for index, rec in enumerate(slot_records):
    if index not in occupied_set:
        continue
    rec['occupied'] = 1
    cx, cy = rec['center_x_local'], rec['center_y_local']
    body_mat = CAR_MATS[index % len(CAR_MATS)]
    box(f"Car_{rec['slot_id']}_Body", cx, cy, .57,
        1.80, 4.30, .76, body_mat, .12)
    box(f"Car_{rec['slot_id']}_Cabin", cx, cy-.10, 1.13,
        1.45, 2.12, .52, M['glass'], .12)
    for wx in (-.86, .86):
        for wy in (-1.33, 1.33):
            box(f"Car_{rec['slot_id']}_Tire_{wx}_{wy}",
                cx+wx, cy+wy, .34, .21, .58, .42, M['tire'], .05)

# ======================== 5. CONNECTED DRIVING GRAPH ========================
# A bidirectional circulation network: vertical roads intersect horizontal aisles.
# Graph includes ALL intersections and intermediate driving nodes.
# Every parking slot connects to its aisle via a parking-access node.
nodes = {}
edges = []
adjacency = defaultdict(list)


def add_node(identifier, x, y, kind, slot_id=''):
    if identifier in nodes:
        return identifier
    wx, wy = world_xy(x, y)
    nodes[identifier] = {
        'node_id':identifier, 'x_local':round(x,4), 'y_local':round(y,4),
        'world_x':round(wx,4), 'world_y':round(wy,4),
        'world_z':ORIGIN_Z, 'node_type':kind, 'slot_id':slot_id,
    }
    return identifier


def add_edge(a, b, kind='driving_lane', both=True, slot_id=''):
    if a == b:
        return
    p, q = nodes[a], nodes[b]
    weight = round(math.hypot(p['world_x']-q['world_x'],
                              p['world_y']-q['world_y']), 5)
    if weight <= 0:
        return
    for src, dst in ([(a,b),(b,a)] if both else [(a,b)]):
        ident = f'E{len(edges)+1:05d}'
        edges.append({'edge_id':ident, 'from_node':src, 'to_node':dst,
                      'weight':weight, 'direction':'forward',
                      'edge_type':kind, 'slot_id':slot_id})
        adjacency[src].append((dst, weight))


def chain(ids):
    for a,b in zip(ids, ids[1:]):
        add_edge(a,b)

# Create a grid of shared junction nodes (use common ID based on coordinates).
coord_ids = {}
def roadway_node(x, y):
    key = (round(x,3), round(y,3))
    if key not in coord_ids:
        ident = f'ROAD_{len(coord_ids)+1:03d}'
        add_node(ident, x, y, 'road')
        coord_ids[key] = ident
    return coord_ids[key]

# Horizontal aisles, with denser 2.5-unit interpolation for parking connectors.
road_by_zone_aisle = {}
for zone, aisles, xlo, xhi in [
    ('WEST', WEST_AISLES, WEST_ROAD_X, CENTRAL_ROAD_X),
    ('EAST', EAST_AISLES, CENTRAL_ROAD_X, EAST_ROAD_X),
]:
    for ai, yy in enumerate(aisles):
        bank_x0 = WEST_X_MIN if zone == 'WEST' else EAST_X_MIN
        xs = {xlo, xhi, 0.0 if zone=='EAST' else WEST_ROAD_X}
        xs |= {round(bank_x0+(s+.5)*SLOT_WIDTH,4) for s in range(SLOTS_PER_BANK)}
        xs = sorted(xs)
        ids = [roadway_node(x, yy) for x in xs]
        chain(ids)
        road_by_zone_aisle[(zone,ai)] = ids

# West and East boundary vertical roads, and central spine, with all junctions.
for x, ylo, yhi, ys in [
    (WEST_ROAD_X, -27, 27, WEST_AISLES),
    (CENTRAL_ROAD_X, -42, 42, sorted(set(WEST_AISLES+EAST_AISLES))),
    (EAST_ROAD_X, -42, 42, EAST_AISLES),
]:
    levels = sorted(set([ylo, yhi] + list(ys)))
    all_y = set(levels)
    for a,b in zip(levels, levels[1:]):
        count = max(1, math.ceil((b-a)/5.0))
        for j in range(count+1):
            all_y.add(round(a+(b-a)*j/count,4))
    chain([roadway_node(x, y) for y in sorted(all_y)])

entry_node = add_node('ENTRY', *ENTRY_LOCAL, 'entry')
exit_node = add_node('EXIT', *EXIT_LOCAL, 'exit')
# Connect south entry and north exit to their central-road endpoints.
add_edge(entry_node, roadway_node(0,-42), 'entry_connector', both=False)
add_edge(roadway_node(0,42), exit_node, 'exit_connector', both=False)

# Connect each bay to the correct aisle centerline. Both directions permitted.
for rec in slot_records:
    ai = (rec['row']-1)//2
    aisle_y = (WEST_AISLES if rec['zone']=='WEST' else EAST_AISLES)[ai]
    road_node = roadway_node(rec['center_x_local'], aisle_y)
    access = rec['access_node_id']
    dest = rec['target_node_id']
    add_node(access, rec['access_x_local'], rec['access_y_local'],
             'parking_access', rec['slot_id'])
    add_node(dest, rec['center_x_local'], rec['center_y_local'],
             'parking_slot', rec['slot_id'])
    add_edge(road_node, access, 'parking_connector', slot_id=rec['slot_id'])
    add_edge(access, dest, 'parking_connector', slot_id=rec['slot_id'])


def shortest_path(start, target):
    best = {start:0.0}
    previous = {}
    queue = [(0.0,start)]
    while queue:
        dist, node_id = heapq.heappop(queue)
        if dist > best.get(node_id, float('inf')):
            continue
        if node_id == target:
            path = [target]
            while path[-1] in previous:
                path.append(previous[path[-1]])
            return list(reversed(path)), round(dist,5)
        for successor, cost in adjacency.get(node_id, []):
            trial = dist + cost
            if trial < best.get(successor, float('inf')):
                best[successor] = trial
                previous[successor] = node_id
                heapq.heappush(queue, (trial, successor))
    return [], None

vacant_slots = [r for r in slot_records if not r['occupied']]
reachable = [r for r in vacant_slots
             if shortest_path('ENTRY', r['target_node_id'])[0]]
assert len(reachable) == len(vacant_slots), 'Graph has unreachable vacant slots.'
example_target = reachable[len(reachable)//2] if reachable else None
example_path, example_cost = (shortest_path('ENTRY', example_target['target_node_id'])
                              if example_target else ([],None))
if SHOW_EXAMPLE_ROUTE and example_path:
    for i, (a,b) in enumerate(zip(example_path, example_path[1:])):
        pa, pb = nodes[a], nodes[b]
        strip_between('V3_Dijkstra_Example_%03d'%i,
                      (pa['x_local'],pa['y_local']),
                      (pb['x_local'],pb['y_local']), .18, M['route'], .27)

# ======================== 6. OUTPUT CSV / METADATA ========================
if bpy.data.filepath:
    root_dir = os.path.dirname(bpy.data.filepath)
else:
    root_dir = os.path.expanduser('~/Desktop')
out_dir = os.path.join(root_dir, OUTPUT_FOLDER)
os.makedirs(out_dir, exist_ok=True)


def export_csv(name, records, columns):
    path = os.path.join(out_dir, name)
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    return path

for rec in slot_records:
    cx, cy = rec['center_x_local'], rec['center_y_local']
    rec['world_x'],rec['world_y'] = world_xy(cx,cy)
    rec['access_world_x'], rec['access_world_y'] = world_xy(
        rec['access_x_local'], rec['access_y_local'])
    rec['world_width'] = SLOT_WIDTH*PARKING_SCALE
    rec['world_depth'] = SLOT_DEPTH*PARKING_SCALE
    for idx,(xx,yy) in enumerate([
        (cx-SLOT_WIDTH/2,cy-SLOT_DEPTH/2),
        (cx+SLOT_WIDTH/2,cy-SLOT_DEPTH/2),
        (cx+SLOT_WIDTH/2,cy+SLOT_DEPTH/2),
        (cx-SLOT_WIDTH/2,cy+SLOT_DEPTH/2),
    ],start=1):
        rec[f'p{idx}_x'],rec[f'p{idx}_y'] = world_xy(xx,yy)

slot_fields = ['slot_id','zone','row','slot','category','facing','occupied',
               'center_x_local','center_y_local','access_x_local','access_y_local',
               'world_x','world_y','access_world_x','access_world_y',
               'world_width','world_depth','access_node_id','target_node_id'] + [
                   f'p{i}_{c}' for i in range(1,5) for c in ('x','y')]
export_csv('parking_slots_v3.csv', slot_records, slot_fields)
export_csv('route_nodes_v3.csv', list(nodes.values()), list(next(iter(nodes.values())).keys()))
export_csv('route_edges_v3.csv', edges, list(edges[0].keys()))
route_records = [{'step':i,'node_id':node_id,
                  'world_x':nodes[node_id]['world_x'],
                  'world_y':nodes[node_id]['world_y']}
                 for i,node_id in enumerate(example_path)]
export_csv('example_route_v3.csv',route_records,['step','node_id','world_x','world_y'])

# ======================== 7. SCENE VISIBILITY ========================
if HIDE_OTHER_GENERATED_LOTS:
    for coll in bpy.data.collections:
        if coll == col:
            continue
        if (coll.name.startswith('Generated_Parking') or
            coll.name.startswith('Parking_Cameras_Expanded') or
            coll.name.startswith('Parking_Cameras_V2')):
            coll.hide_render = True
            coll.hide_viewport = True
    col.hide_render = False
    col.hide_viewport = False

# Hide demonstration route in renders so it does not leak labels to image training.
for ob in col.objects:
    if ob.name.startswith('V3_Dijkstra_Example_'):
        ob.hide_render = True

# ======================== 8. FOUR FUSION CAMERAS ========================
cam_col = bpy.data.collections.new(CAMERA_COLLECTION_NAME)
bpy.context.scene.collection.children.link(cam_col)

# Compute V3 physical bounds from both asphalt pads, not old V2.5 scene objects.
bpy.context.view_layer.update()
lot_ground_names = ('Parking_Asphalt_West_V3','Parking_Asphalt_East_V3')
ground_corners = [ob.matrix_world @ Vector(v)
                  for name in lot_ground_names
                  for ob in [bpy.data.objects[name]]
                  for v in ob.bound_box]
minx,maxx = min(p.x for p in ground_corners),max(p.x for p in ground_corners)
miny,maxy = min(p.y for p in ground_corners),max(p.y for p in ground_corners)
minz,maxz = min(p.z for p in ground_corners),max(p.z for p in ground_corners)

camera_specs = [
    ('Front_Left', minx-CAMERA_OUTSIDE_MARGIN_X, miny-CAMERA_OUTSIDE_MARGIN_Y,
     minx+(maxx-minx)*CAMERA_TARGET_FRACTION,
     miny+(maxy-miny)*CAMERA_TARGET_FRACTION),
    ('Front_Right', maxx+CAMERA_OUTSIDE_MARGIN_X, miny-CAMERA_OUTSIDE_MARGIN_Y,
     maxx-(maxx-minx)*CAMERA_TARGET_FRACTION,
     miny+(maxy-miny)*CAMERA_TARGET_FRACTION),
    ('Rear_Left', minx-CAMERA_OUTSIDE_MARGIN_X, maxy+CAMERA_OUTSIDE_MARGIN_Y,
     minx+(maxx-minx)*CAMERA_TARGET_FRACTION,
     maxy-(maxy-miny)*CAMERA_TARGET_FRACTION),
    ('Rear_Right', maxx+CAMERA_OUTSIDE_MARGIN_X, maxy+CAMERA_OUTSIDE_MARGIN_Y,
     maxx-(maxx-minx)*CAMERA_TARGET_FRACTION,
     maxy-(maxy-miny)*CAMERA_TARGET_FRACTION),
]

cameras = []
for tag,x,y,tx,ty in camera_specs:
    cam_data = bpy.data.cameras.new('V3_Cam_'+tag+'_Data')
    cam_data.lens = CAMERA_LENS_MM
    cam_data.clip_end = 300.0
    obj = bpy.data.objects.new('V3_Cam_'+tag, cam_data)
    cam_col.objects.link(obj)
    obj.location = (x,y,maxz+CAMERA_HEIGHT_WORLD)
    look = Vector((tx,ty,(minz+maxz)/2)) - obj.location
    obj.rotation_euler = look.to_track_quat('-Z','Y').to_euler()
    cameras.append((tag,obj))

# ======================== 9. DAYLIGHT / RENDER SETTINGS ========================
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = RESOLUTION_X
scene.render.resolution_y = RESOLUTION_Y
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.film_transparent = False
sun = bpy.data.objects.get('V3_Parking_Sun')
if sun is None:
    sun_data=bpy.data.lights.new('V3_Parking_Sun_Data','SUN')
    sun=bpy.data.objects.new('V3_Parking_Sun',sun_data)
    bpy.context.scene.collection.objects.link(sun)
sun.data.energy = SUN_ENERGY
sun.data.angle = math.radians(8)
sun.rotation_euler = (math.radians(38),math.radians(-18),math.radians(25))
sun.hide_render = False
# Avoid existing test suns making the scene too bright.
for obj in bpy.data.objects:
    if obj != sun and obj.type == 'LIGHT' and obj.data.type == 'SUN':
        obj.hide_render = True

world = scene.world
if world is None:
    world = bpy.data.worlds.new('V3_Parking_World')
    scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg is None:
    bg = world.node_tree.nodes.new('ShaderNodeBackground')
bg.inputs['Color'].default_value = (.48,.50,.54,1)
bg.inputs['Strength'].default_value = WORLD_STRENGTH
scene.view_settings.view_transform = 'AgX'
for look in ('AgX - Medium High Contrast', 'Medium High Contrast'):
    try:
        scene.view_settings.look = look
        break
    except (TypeError,ValueError):
        continue
scene.view_settings.exposure = EXPOSURE
scene.view_settings.gamma = 1.0

# ======================== 10. CAMERA GEOMETRY METADATA ========================
# The JSON gives calibrated camera extrinsics and intrinsics for CV fusion.
def camera_K(cam, width, height):
    # Sensor fit AUTO on landscape output -> horizontal fit.
    sw = cam.data.sensor_width
    fx = cam.data.lens / sw * width
    fy = fx
    return [[fx,0,width/2],[0,fy,height/2],[0,0,1]]

bpy.context.view_layer.update()
cam_metadata=[]
for tag,cam in cameras:
    mat = cam.matrix_world
    cam_metadata.append({
        'name':cam.name, 'output_name':f'Parking_Cam_{tag}.png',
        'position_world':[round(float(v),6) for v in cam.location],
        'rotation_euler_rad':[round(float(v),8) for v in cam.rotation_euler],
        'camera_to_world_matrix':[[round(float(v),8) for v in row] for row in mat],
        'intrinsic_K_approx':camera_K(cam,RESOLUTION_X,RESOLUTION_Y),
        'sensor_width_mm':float(cam.data.sensor_width),
        'lens_mm':float(cam.data.lens),
    })

# Estimate how many pavement points are seen by 2+ cameras (not occlusion aware).
visible_count=0
shared_count=0
for iy in range(FRAME_OVERLAP_GRID):
    y = miny+(iy+.5)*(maxy-miny)/FRAME_OVERLAP_GRID
    for ix in range(FRAME_OVERLAP_GRID):
        x = minx+(ix+.5)*(maxx-minx)/FRAME_OVERLAP_GRID
        # Approximate L-shaped asphalt footprint excluding missing western tips.
        inside_west = x<=ORIGIN_X and (-29*PARKING_SCALE+ORIGIN_Y)<=y<=(29*PARKING_SCALE+ORIGIN_Y)
        inside_east = x>=ORIGIN_X and miny<=y<=maxy
        if not (inside_west or inside_east):
            continue
        visible_count += 1
        p=Vector((x,y,maxz))
        n=sum(1 for _,cam in cameras
              if (lambda q:q.z>0 and 0<=q.x<=1 and 0<=q.y<=1)(
                  world_to_camera_view(scene,cam,p)))
        if n >= 2:
            shared_count += 1

# ======================== 11. RENDER ALL FOUR PNGS ========================
images=[]
if RENDER_ALL_CAMERAS:
    for tag,cam in cameras:
        scene.camera=cam
        path=os.path.join(out_dir,'Parking_Cam_'+tag+'.png')
        scene.render.filepath=path
        print('[V3] Rendering:',path)
        bpy.ops.render.render(write_still=True)
        if not os.path.isfile(path) or os.path.getsize(path)==0:
            raise RuntimeError('Render did not write image: '+path)
        images.append(path)

metadata={
    'version':SCENE_VERSION, 'collection':COLLECTION_NAME,
    'total_slots':len(slot_records),
    'occupied_slots':sum(r['occupied'] for r in slot_records),
    'vacant_slots':len(vacant_slots),
    'west_slots':40, 'east_slots':60,
    'scale':PARKING_SCALE,
    'origin_world':[ORIGIN_X,ORIGIN_Y,ORIGIN_Z],
    'entry_world':world_xyz(*ENTRY_LOCAL),
    'exit_world':world_xyz(*EXIT_LOCAL),
    'dijkstra_example_slot':example_target['slot_id'] if example_target else None,
    'dijkstra_example_cost_world':example_cost,
    'graph_nodes':len(nodes),'graph_directed_edges':len(edges),
    'camera_count':len(cameras),
    'image_resolution':[RESOLUTION_X,RESOLUTION_Y],
    'lighting':{'sun_energy':SUN_ENERGY,'world_strength':WORLD_STRENGTH,
                'exposure':EXPOSURE},
    'shared_ground_samples_fraction_approx':round(shared_count/max(1,visible_count),4),
    'shared_ground_samples':'only ground plane; ignores obstacles and occlusion',
    'cameras':cam_metadata,
    'image_files':images,
}
with open(os.path.join(out_dir,'camera_metadata.json'),'w',encoding='utf-8') as f:
    json.dump(metadata,f,indent=2)
with open(os.path.join(out_dir,'parking_v3_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({k:v for k,v in metadata.items() if k!='cameras'},f,indent=2)

bpy.ops.object.select_all(action='DESELECT')
ctrl.select_set(True)
bpy.context.view_layer.objects.active=ctrl
print('========================================================')
print('V3 ASYMMETRIC ALL-IN-ONE COMPLETE')
print('Parking slots:',len(slot_records),'occupied:',len(occupied_set))
print('Directed graph:',len(nodes),'nodes,',len(edges),'edges')
print('Cameras:',len(cameras),'PNG images verified:',len(images))
print('Output:',out_dir)
print('========================================================')
