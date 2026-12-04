# blender_parking_lot_v5_courtyard_loop_augmentation_9cams.py
# Blender 5.3.0 | 80-slot courtyard-loop parking lot; 50 occupancy scenes x 9 cameras
# Run in Blender Scripting: build one static map, change car occupancy for each scene,
# render 450 PNGs with scene-specific GT and unchanged route-network topology.
# Base layout: blender_parking_lot_v2.5.py
# Camera framing: blender_four_corner_cameras_v2_5_fusion.py
# All dimensions and coordinates remain in their original coordinate systems.
# Note: Re-running regenerates the v2.5 parking collection and camera collection.
# Does not delete your v2.4 geometry, but v2.4 may be hidden from render.

# ======================== PART A: PARKING LOT + ROUTE CSV ========================
# Blender 5.3.0 — Parking environment V2 (independent from existing V1)
# 80 standard bays around a courtyard loop, route graph and nine V2 cameras.
# Open existing .blend in Blender > Scripting > Open this .py > Run Script.
# No original building, V1 parking or V1 cameras are deleted.
import bpy
import csv
import json
import math
import os
import random
import heapq
from collections import defaultdict
from mathutils import Vector

# ==================== USER SETTINGS ====================
SLOTS_PER_ROW = 12               # Horizontal-row slots (V5: 4 horizontal rows of 12)
NUM_ROWS = 8                    # Four horizontal rows + four vertical rows
SLOT_WIDTH = 2.50               # Generator-local dimensions
SLOT_DEPTH = 5.00
AISLE_WIDTH = 6.00
CROSS_ROAD_WIDTH = 6.00
PARKING_SCALE = 0.20             # Same Blender scale as finalized first layout
ORIGIN_X = -1.00
ORIGIN_Y = -8.10                # Keep expanded lot in front of building (+Y side)
ORIGIN_Z = 0.00
OCCUPANCY_RATE = 0.0            # Base map has no cars; batch loop populates each scene
RANDOM_SEED = 24
CREATE_CARS = True
ADD_GREENERY = True
SHOW_EXAMPLE_ROUTE = False
EXAMPLE_TARGET_SLOT = 'R02_S05'  # Occupied -> auto choose first free target
SHOW_ONLY_VERSION_2 = True      # Hide V1 collections, reversible in Outliner
OUTPUT_DIRECTORY_NAME = 'output'
# Batch augmentation: reproducible occupancy counts and slot selections.
BATCH_FOLDER_NAME = 'augmentation'
BATCH_SEED = 20261125
SCENES_PER_LEVEL = 10
MAX_SCENES_PER_LEVEL = 10     # Change to 1 for a 5-scene / 45-image smoke test
RUN_LEVELS = ('L1', 'L2', 'L3', 'L4', 'L5')
SKIP_COMPLETED_SCENES = True
# Optional: absolute path for outputs; leave empty to use the .blend file folder.
OUTPUT_ROOT_OVERRIDE = '/Users/0409ernestgmail.com/Desktop/NCU/115-1/Computer Vision/Project Proposal/Blender/parking_lot_uf/blender_parking_lot_v5'
COLLECTION_NAME = 'Generated_Parking_V5_Courtyard_Loop'
CONTROLLER_NAME = 'Parking_Lot_V5_Controller'
CAMERA_COLLECTION_NAME = 'Parking_Cameras_V5_Loop'

# ==================== VALIDATE SETTINGS ====================
assert NUM_ROWS == 8, 'V5 has eight parking banks.'
assert SLOTS_PER_ROW >= 4 and SLOTS_PER_ROW % 2 == 0
assert 0.0 <= OCCUPANCY_RATE <= 1.0
assert PARKING_SCALE > 0
random.seed(RANDOM_SEED)

# ==================== MATERIALS ====================
def material(name, rgb, roughness=0.82):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    node = m.node_tree.nodes.get('Principled BSDF')
    if node:
        node.inputs['Base Color'].default_value = (*rgb, 1)
        node.inputs['Roughness'].default_value = roughness
    return m

M = {
    'asphalt': material('V5_Courtyard_Asphalt', (.23, .26, .29)),
    'road': material('V5_Courtyard_Road', (.19, .22, .25)),
    'white': material('V5_Courtyard_White', (.94, .94, .89)),
    'yellow': material('V5_Courtyard_Yellow', (.95, .65, .07)),
    'curb': material('V5_Courtyard_Concrete', (.51, .52, .52)),
    'grass': material('V5_Courtyard_Grass', (.17, .36, .16)),
    'soil': material('V5_Courtyard_Soil', (.26, .18, .11)),
    'shrub': material('V5_Courtyard_Shrub', (.12, .30, .09)),
    'glass': material('V5_Courtyard_Glass', (.07, .13, .18), .25),
    'tire': material('V5_Courtyard_Tire', (.04, .045, .05)),
    'route': material('V5_Courtyard_Example_Route', (1, .36, .015)),
    'car1': material('V5_Courtyard_Car_Blue', (.05, .22, .48)),
    'car2': material('V5_Courtyard_Car_Red', (.57, .08, .05)),
    'car3': material('V5_Courtyard_Car_Silver', (.65, .69, .72)),
    'car4': material('V5_Courtyard_Car_White', (.85, .86, .84)),
}

# ==================== SAFE REGENERATION ====================
def remove_collection(name):
    collection = bpy.data.collections.get(name)
    if not collection:
        return
    for obj in list(collection.all_objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(collection)

remove_collection(COLLECTION_NAME)
remove_collection(CAMERA_COLLECTION_NAME)
col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(col)
ctrl = bpy.data.objects.new(CONTROLLER_NAME, None)
col.objects.link(ctrl)
ctrl.empty_display_type = 'CIRCLE'
ctrl.empty_display_size = 2
ctrl.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
ctrl.scale = (PARKING_SCALE,) * 3

def add_mesh(name, verts, faces, mat):
    mesh = bpy.data.meshes.new(name + '_Mesh')
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    col.objects.link(ob)
    ob.parent = ctrl
    return ob

def box(name, cx, cy, cz, dx, dy, dz, mat, bevel=0):
    x, y, z = dx/2, dy/2, dz/2
    vs = [(cx+a*x, cy+b*y, cz+c*z) for a,b,c in
          [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
           (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    fs = [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
    ob = add_mesh(name,vs,fs,mat)
    if bevel:
        mod=ob.modifiers.new('Soft bevel','BEVEL')
        mod.width=bevel
        mod.segments=2
        ob.modifiers.new('Weighted normals','WEIGHTED_NORMAL')
    return ob

def label(name, text, x, y, size=.8, mat=None):
    curve = bpy.data.curves.new(name + '_Text', 'FONT')
    curve.body = text
    curve.size = size
    ob = bpy.data.objects.new(name, curve)
    col.objects.link(ob)
    ob.parent=ctrl
    ob.location=(x,y,.19)
    curve.materials.append(mat or M['white'])
    return ob

def arrow(name,x,y,dx,dy,mat=None,scale=1.):
    mat=mat or M['white']
    ux,uy = dx,dy
    vx,vy = -dy,dx
    length=1.9*scale
    head=0.65*scale
    width=.65*scale
    center=(x,y)
    # Shaft + wide triangular head; flat upper-facing mesh
    shaft_start=(x-ux*length*.5,y-uy*length*.5)
    shaft_end=(x+ux*(length*.5-head),y+uy*(length*.5-head))
    ps=[(shaft_start[0]-vx*.07,shaft_start[1]-vy*.07),
        (shaft_end[0]-vx*.07,shaft_end[1]-vy*.07),
        (shaft_end[0]-vx*width*.5,shaft_end[1]-vy*width*.5),
        (x+ux*length*.5,y+uy*length*.5),
        (shaft_end[0]+vx*width*.5,shaft_end[1]+vy*width*.5),
        (shaft_end[0]+vx*.07,shaft_end[1]+vy*.07),
        (shaft_start[0]+vx*.07,shaft_start[1]+vy*.07)]
    add_mesh(name,[(a,b,.205) for a,b in ps],[tuple(range(len(ps)))],mat)

def line(name,a,b,width,mat,z=.205):
    ax,ay=a; bx,by=b
    dx,dy=bx-ax,by-ay
    dist=math.hypot(dx,dy)
    if dist<1e-7: return
    nx,ny=-dy/dist*width/2,dx/dist*width/2
    pts=[(ax+nx,ay+ny,z),(ax-nx,ay-ny,z),
         (bx-nx,by-ny,z),(bx+nx,by+ny,z)]
    add_mesh(name,pts,[(0,1,2,3)],mat)

# ==================== V5 COURTYARD LOOP LAYOUT ====================
# Preserve v2.6 materials, dimensions, car meshes, rendering and GT format.
# Change ONLY the bay arrangement and circulation network:
#   north and south double rows + west/east double rows, central garden,
#   perimeter rectangular ring and two internal transverse links.
# Each pair of rows faces the adjoining driving aisle.

X_LIMIT = 39.0
Y_LIMIT = 37.0
WEST_X, EAST_X = -27.0, 27.0
SOUTH_Y, NORTH_Y = -24.0, 24.0
INNER_LINK_Y = (-13.0, 13.0)
ROAD_WIDTH = 6.0
ROWS = list(range(1, 9))
SLOTS = []

def make_bay(row, idx, cx, cy, angle_deg, aisle_coordinate, category='standard'):
    # angle_deg=0: car long axis points along Y; 90: along X.
    # Ground-truth polygon and vehicle body use EXACTLY the same heading.
    side = 1 if ((cy - aisle_coordinate) if angle_deg == 0 else (cx - aisle_coordinate)) > 0 else -1
    SLOTS.append(dict(slot_id=f'R{row:02d}_S{idx:02d}', row=row, index=idx,
                      cx=float(cx), cy=float(cy), angle_deg=int(angle_deg),
                      aisle_y=float(aisle_coordinate) if angle_deg == 0 else None,
                      aisle_x=float(aisle_coordinate) if angle_deg == 90 else None,
                      side=side, category=category, occupied=0))

# Horizontal banks: 4 x 12 = 48 spaces. Two rows per north/south aisle.
for j in range(SLOTS_PER_ROW):
    x = (j - (SLOTS_PER_ROW - 1) / 2.0) * SLOT_WIDTH
    make_bay(1, j+1, x, 29.5, 0, NORTH_Y)  # north outer
    make_bay(2, j+1, x, 18.5, 0, NORTH_Y)  # north inner
    make_bay(3, j+1, x, -18.5, 0, SOUTH_Y) # south inner
    make_bay(4, j+1, x, -29.5, 0, SOUTH_Y) # south outer

# Vertical banks: 4 x 8 = 32 spaces; all are ordinary perpendicular bays.
for j in range(8):
    y = (j - 3.5) * SLOT_WIDTH
    make_bay(5, j+1, -32.5, y, 90, WEST_X)  # west outer
    make_bay(6, j+1, -21.5, y, 90, WEST_X)  # west inner
    make_bay(7, j+1,  21.5, y, 90, EAST_X)  # east inner
    make_bay(8, j+1,  32.5, y, 90, EAST_X)  # east outer

assert len(SLOTS) == 80
assert len({s['slot_id'] for s in SLOTS}) == len(SLOTS)
SLOTS.sort(key=lambda s: (s['row'], s['index']))

# Base asphalt and four-sided loop circulation.
box('Parking_Asphalt_Base_V5_Loop', 0, 0, 0,
    2*X_LIMIT, 2*Y_LIMIT, .16, M['asphalt'], .08)
for name, cy in [('North', NORTH_Y), ('South', SOUTH_Y),
                 ('Inner_North', INNER_LINK_Y[1]), ('Inner_South', INNER_LINK_Y[0])]:
    box('Horizontal_Aisle_'+name, 0, cy, .09,
        2*abs(EAST_X)+ROAD_WIDTH, ROAD_WIDTH, .035, M['road'], .04)
for name, cx in [('West', WEST_X), ('East', EAST_X)]:
    box('Vertical_Aisle_'+name, cx, 0, .09, ROAD_WIDTH,
        NORTH_Y-SOUTH_Y+ROAD_WIDTH, .035, M['road'], .04)

# Southern ENTRY/EXIT approach roads connect directly into the perimeter loop.
ENTRY = (WEST_X, -Y_LIMIT + .9)
EXIT = (EAST_X, -Y_LIMIT + .9)
for name, cx in [('Entry', WEST_X), ('Exit', EAST_X)]:
    road_y = (SOUTH_Y - Y_LIMIT) / 2
    box(name+'_Access_Road', cx, road_y, .10, ROAD_WIDTH,
        SOUTH_Y+Y_LIMIT, .045, M['road'], .04)
    label(name+'_Label', name.upper(), cx-1.1, -Y_LIMIT+1.0, .75, M['yellow'])
    arrow(name+'_Direction', cx, -Y_LIMIT+3.0, 0,
          1 if name == 'Entry' else -1, M['yellow'])

# Draw all 80 exact rectangular bay footprints.
def slot_polygon_local(rec, z=.205):
    cx, cy = rec['cx'], rec['cy']
    hw, hd = SLOT_WIDTH*.5, SLOT_DEPTH*.5
    coords = [(-hw,-hd),(hw,-hd),(hw,hd),(-hw,hd)]
    if rec['angle_deg'] == 90:
        coords = [(-dy,dx) for dx,dy in coords]
    return [(cx+dx,cy+dy,z) for dx,dy in coords]

for s in SLOTS:
    poly = slot_polygon_local(s)
    for edge_i in range(4):
        a = poly[edge_i]
        b = poly[(edge_i+1)%4]
        line('Parking_Bay_'+s['slot_id']+'_'+str(edge_i),
             (a[0],a[1]), (b[0],b[1]), .045, M['white'])

# Road direction markings: eastbound north edge, westbound south edge;
# side aisles two-way; inner links provide shortcuts around the courtyard.
for i,x in enumerate([-19.,-8.,8.,19.]):
    arrow('North_Flow_'+str(i), x, NORTH_Y, 1,0, M['white'])
    arrow('South_Flow_'+str(i), x, SOUTH_Y, -1,0, M['white'])
    arrow('InnerNorth_Flow_'+str(i), x, INNER_LINK_Y[1], -1,0, M['yellow'])
    arrow('InnerSouth_Flow_'+str(i), x, INNER_LINK_Y[0], 1,0, M['yellow'])
for cx,name in [(WEST_X,'West'),(EAST_X,'East')]:
    for yy in [-17.,-5.,5.,17.]:
        arrow(name+'_North_'+str(yy),cx-.95, yy, 0,1,M['white'],.60)
        arrow(name+'_South_'+str(yy),cx+.95, yy, 0,-1,M['white'],.60)

# Crosswalks at eight road junctions, kept clear of parked cars.
for yindex, yy in enumerate((SOUTH_Y, INNER_LINK_Y[0], INNER_LINK_Y[1], NORTH_Y)):
    for xindex, xx in enumerate((WEST_X,EAST_X)):
        for k in range(5):
            box(f'Crosswalk_{yindex}_{xindex}_{k}', xx-1.25+k*.625, yy,
                .21,.27,ROAD_WIDTH-.65,.016,M['white'])

# Central courtyard and small islands, using exactly v2.6 greenery materials.
if ADD_GREENERY:
    box('Courtyard_Soil',0,0,.16,27.0,12.0,.13,M['soil'],.08)
    box('Courtyard_Grass',0,0,.25,26.7,11.7,.055,M['grass'],.06)
    for i in range(7):
        x=-11.0+i*3.65
        box('Courtyard_Shrub_'+str(i),x,0,.42,.7,.6,.36,M['shrub'],.12)
    for side_name, yy in [('North',35.0),('South',-35.0)]:
        box('Perimeter_Soil_'+side_name,0,yy,.16,32.0,1.6,.13,M['soil'],.08)
        box('Perimeter_Grass_'+side_name,0,yy,.25,31.7,1.3,.055,M['grass'],.06)
        for j in range(5):
            box('Perimeter_Shrub_'+side_name+'_'+str(j),-12+j*6,yy,.42,
                .7,.6,.36,M['shrub'],.12)

# No vehicles are created in the static map: each configuration constructs
# fresh, matching meshes and labels inside the augmentation loop below.
for slot in SLOTS:
    slot['occupied'] = 0

# ==================== NEW V5 ROUTE GRAPH ====================
# Graph retained for v2.6-compatible CSVs. No example route is drawn by default.
node_data={}
edge_data=[]
adj=defaultdict(list)
coordinate_ids={}

def node(nid,x,y,kind,slot_id=''):
    if nid in node_data: raise ValueError('Duplicate node ID: '+nid)
    node_data[nid]={'node_id':nid,'x_local':x,'y_local':y,
                    'x_world':ORIGIN_X+x*PARKING_SCALE,
                    'y_world':ORIGIN_Y+y*PARKING_SCALE,
                    'kind':kind,'slot_id':slot_id}
    return nid

def junction(x,y):
    xy=(round(x,5),round(y,5))
    if xy not in coordinate_ids:
        coordinate_ids[xy]=node('ROAD_'+str(len(coordinate_ids)+1).zfill(3),x,y,'road')
    return coordinate_ids[xy]

def edge(a,b,kind='road',both=False):
    ax,ay=node_data[a]['x_local'],node_data[a]['y_local']
    bx,by=node_data[b]['x_local'],node_data[b]['y_local']
    weight=math.hypot(bx-ax,by-ay)*PARKING_SCALE
    def emit(u,v):
        edge_data.append({'edge_id':f'E{len(edge_data)+1:05d}',
            'from_node':u,'to_node':v,'weight':round(weight,6),'kind':kind})
        adj[u].append((v,weight))
    emit(a,b)
    if both: emit(b,a)

# Intersections shared by the 4 horizontal routes and 2 vertical routes.
x_sample=sorted(set([WEST_X,EAST_X]+[s['cx'] for s in SLOTS if s['angle_deg']==0]))
y_sample=sorted(set([SOUTH_Y,INNER_LINK_Y[0],INNER_LINK_Y[1],NORTH_Y]+
                    [s['cy'] for s in SLOTS if s['angle_deg']==90]))
for y in (SOUTH_Y,INNER_LINK_Y[0],INNER_LINK_Y[1],NORTH_Y):
    ids=[junction(x,y) for x in x_sample]
    for a,b in zip(ids,ids[1:]): edge(a,b,both=True)
for x in (WEST_X,EAST_X):
    ids=[junction(x,y) for y in y_sample]
    for a,b in zip(ids,ids[1:]): edge(a,b,both=True)

node('ENTRY',*ENTRY,'entry')
node('EXIT',*EXIT,'exit')
edge('ENTRY',junction(WEST_X,SOUTH_Y),'entrance',both=True)
edge(junction(EAST_X,SOUTH_Y),'EXIT','exit',both=True)
for s in SLOTS:
    if s['angle_deg']==0:
        lane_node=junction(s['cx'],s['aisle_y'])
        access=(s['cx'],s['aisle_y']+3.15*s['side'])
    else:
        lane_node=junction(s['aisle_x'],s['cy'])
        access=(s['aisle_x']+3.15*s['side'],s['cy'])
    aid=node('ACCESS_'+s['slot_id'],*access,'access',s['slot_id'])
    sid=node('SLOT_'+s['slot_id'],s['cx'],s['cy'],'slot',s['slot_id'])
    edge(lane_node,aid,'parking_access',both=True)
    edge(aid,sid,'parking_entry',both=True)
    s['access_node_id']=aid
    s['slot_node_id']=sid

# Dijkstra only for an optional example route / validity; by default visual
# paths are OFF. This preserves the existing v2.6 route CSV interface.
def shortest_path(start,goal):
    pq=[(0.0,start)]
    best={start:0.0}
    parents={}
    while pq:
        d,u=heapq.heappop(pq)
        if d>best[u]+1e-9: continue
        if u==goal: break
        for v,w in adj[u]:
            nd=d+w
            if nd<best.get(v,float('inf')):
                best[v]=nd; parents[v]=u
                heapq.heappush(pq,(nd,v))
    if goal not in best:return [],float('inf')
    route=[goal]
    while route[-1]!=start:route.append(parents[route[-1]])
    return list(reversed(route)),best[goal]

unreachable=[s['slot_id'] for s in SLOTS if not shortest_path('ENTRY',s['slot_node_id'])[0]]
if unreachable: raise RuntimeError('V5 unreachable bays: '+', '.join(unreachable))
by_slot={s['slot_id']:s for s in SLOTS}
target=by_slot.get(EXAMPLE_TARGET_SLOT)
if target is None or target['occupied']:
    target=next((s for s in SLOTS if not s['occupied']),None)
route_path,route_dist=(shortest_path('ENTRY',target['slot_node_id']) if target else ([],0.0))
if SHOW_EXAMPLE_ROUTE:
    for i,(a,b) in enumerate(zip(route_path,route_path[1:])):
        aa,bb=node_data[a],node_data[b]
        line(f'Example_Route_{i:03d}',(aa['x_local'],aa['y_local']),
             (bb['x_local'],bb['y_local']),.18,M['route'],.26)
# ==================== OUTPUT FILES: SAME v2.6 NAMES ====================
if OUTPUT_ROOT_OVERRIDE:
    root=os.path.abspath(os.path.expanduser(OUTPUT_ROOT_OVERRIDE))
elif not bpy.data.filepath:
    root=os.path.join(os.path.expanduser('~'),'Desktop')
else:
    root=os.path.dirname(bpy.data.filepath)
output_dir=os.path.join(root,OUTPUT_DIRECTORY_NAME,BATCH_FOLDER_NAME,'common')
os.makedirs(output_dir,exist_ok=True)

def export_csv(file_name,records,fields):
    path=os.path.join(output_dir,file_name)
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return path

slot_csv=[]
for s in SLOTS:
    slot_csv.append({'slot_id':s['slot_id'],'row':s['row'],'index':s['index'],
                     'category':'standard','occupied':s['occupied'],
                     'center_x_local':s['cx'],'center_y_local':s['cy'],
                     'center_x_world':ORIGIN_X+s['cx']*PARKING_SCALE,
                     'center_y_world':ORIGIN_Y+s['cy']*PARKING_SCALE,
                     'width_world':SLOT_WIDTH*PARKING_SCALE,
                     'depth_world':SLOT_DEPTH*PARKING_SCALE,
                     'angle_deg':s['angle_deg'],
                     'access_node_id':s['access_node_id'],
                     'target_node_id':s['slot_node_id']})
export_csv('parking_slots_expanded_v2.csv',slot_csv,list(slot_csv[0]))
export_csv('route_nodes_expanded_v2.csv',list(node_data.values()),list(next(iter(node_data.values()))))
export_csv('route_edges_expanded_v2.csv',edge_data,list(edge_data[0]))
route_rows=[{'order':i,'node_id':nid,'x_world':node_data[nid]['x_world'],
             'y_world':node_data[nid]['y_world']} for i,nid in enumerate(route_path)]
export_csv('example_route_expanded_v2.csv',route_rows,['order','node_id','x_world','y_world'])

with open(os.path.join(output_dir,'expanded_v2_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({'version':'V5_Courtyard_Loop','scale':PARKING_SCALE,
               'origin':[ORIGIN_X,ORIGIN_Y,ORIGIN_Z],
               'ground_width_world':2*X_LIMIT*PARKING_SCALE,
               'ground_depth_world':2*Y_LIMIT*PARKING_SCALE,
               'num_slots':len(SLOTS),'num_occupied':sum(s['occupied'] for s in SLOTS),
               'graph_nodes':len(node_data),'graph_edges':len(edge_data),
               'unreachable_slots':unreachable,
               'example_destination':target['slot_id'] if target else None,
               'example_distance_world_units':route_dist},f,indent=2)

# Hide other map versions while keeping their objects intact.
for old in bpy.data.collections:
    if old != col and old.name.startswith(('Generated_Parking','Python_Parking_Lot')):
        old.hide_render=True
        old.hide_viewport=True
    if old.name == col.name:
        old.hide_render=False
        old.hide_viewport=False

bpy.ops.object.select_all(action='DESELECT')
ctrl.select_set(True)
bpy.context.view_layer.objects.active=ctrl
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.overlay.show_relationship_lines=False

print('V5 courtyard-loop geometry:',len(SLOTS),'slots,',sum(s['occupied'] for s in SLOTS),'occupied')
print('V5 graph:',len(node_data),'nodes,',len(edge_data),'edges; reachable',len(SLOTS)-len(unreachable))
print('Files:',output_dir)

# ======================== PART B: FUSION CAMERAS + LIGHT + PNG ========================
import bpy
import json
import math
import os
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

# ========================== USER SETTINGS ==========================
GROUND_NAME = 'Parking_Asphalt_Base_V5_Loop'
PARKING_COLLECTION = 'Generated_Parking_V5_Courtyard_Loop'
CAMERA_COLLECTION = 'Parking_Cameras_V5_Loop'
CONTROLLER_NAME = 'Parking_Lot_V5_Controller'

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

RENDER_ALL_CAMERAS = True  # Build 8 angled cameras + 1 true overhead camera, render 9 PNGs
RESOLUTION_X = 1280
RESOLUTION_Y = 720
OUTPUT_FOLDER = 'output'  # Nine PNGs and CSVs together
TOP_CAMERA_MARGIN = 0.06  # Keep >=6% padding in the overhead image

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

# Nine viewpoints: four corners + four side midpoints + one overhead.
# Front = -Y, Rear = +Y, Left = -X, Right = +X.
# They all look inward toward a partial lot region (not forced to see whole lot).
mid_x = (xmin + xmax) / 2.0
mid_y = (ymin + ymax) / 2.0
positions = [
    ('Front_Left',  xmin - OUTSIDE_MARGIN_X, ymin - OUTSIDE_MARGIN_Y,
     xmin + TARGET_FRACTION_X * width, ymin + TARGET_FRACTION_Y * depth),
    ('Front',       mid_x, ymin - OUTSIDE_MARGIN_Y,
     mid_x, ymin + TARGET_FRACTION_Y * depth),
    ('Front_Right', xmax + OUTSIDE_MARGIN_X, ymin - OUTSIDE_MARGIN_Y,
     xmax - TARGET_FRACTION_X * width, ymin + TARGET_FRACTION_Y * depth),
    ('Right',       xmax + OUTSIDE_MARGIN_X, mid_y,
     xmax - TARGET_FRACTION_X * width, mid_y),
    ('Rear_Right',  xmax + OUTSIDE_MARGIN_X, ymax + OUTSIDE_MARGIN_Y,
     xmax - TARGET_FRACTION_X * width, ymax - TARGET_FRACTION_Y * depth),
    ('Rear',        mid_x, ymax + OUTSIDE_MARGIN_Y,
     mid_x, ymax - TARGET_FRACTION_Y * depth),
    ('Rear_Left',   xmin - OUTSIDE_MARGIN_X, ymax + OUTSIDE_MARGIN_Y,
     xmin + TARGET_FRACTION_X * width, ymax - TARGET_FRACTION_Y * depth),
    ('Left',        xmin - OUTSIDE_MARGIN_X, mid_y,
     xmin + TARGET_FRACTION_X * width, mid_y),
    # Ninth view: orthographic camera directly above the center.
    ('Top',         mid_x, mid_y, mid_x, mid_y),
]
assert len(positions) == 9 and len({p[0] for p in positions}) == 9

camera_pairs = []
for tag, cx, cy, tx, ty in positions:
    name = 'V5_Cam_' + tag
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
    if tag == 'Top':
        # True nadir/orthographic view, with +Y pointing toward the top of image.
        # Automatic scale calibration below ensures the WHOLE parking ground fits.
        cam.data.type = 'ORTHO'
        cam.location = (mid_x, mid_y, zmax + 20.0)
        cam.data.ortho_scale = max(width, depth) * 1.25
        aim_point = Vector((mid_x, mid_y, zmax))
    else:
        cam.data.type = 'PERSP'
        cam.location = (cx, cy, zmax + CAMERA_HEIGHT)
        cam.data.lens = CAMERA_LENS_MM
        aim_point = Vector((tx + AIM_OFFSET_X, ty + AIM_OFFSET_Y,
                            zmax + TARGET_Z_ABOVE_GROUND))
    cam.data.clip_start = 0.1
    cam.data.clip_end = 500.0
    aim_camera(cam, aim_point)
    camera_pairs.append((tag, cam))

# Fit the top camera to the whole ground at the CURRENT render aspect ratio.
# Uses Blender's projection instead of guessing ortho_scale axis conventions.
bpy.context.view_layer.update()
top_camera = dict(camera_pairs)['Top']
ground_corners = [ground.matrix_world @ Vector(p) for p in ground.bound_box]
for _ in range(12):
    projected_corners = [world_to_camera_view(scene, top_camera, p) for p in ground_corners]
    max_x_offset = max(abs(float(q.x) - .5) for q in projected_corners)
    max_y_offset = max(abs(float(q.y) - .5) for q in projected_corners)
    allowed = .5 - TOP_CAMERA_MARGIN
    factor = max(max_x_offset / allowed, max_y_offset / allowed)
    if factor <= 1.00001:
        break
    top_camera.data.ortho_scale *= factor * 1.001
    bpy.context.view_layer.update()
else:
    raise RuntimeError('Could not fit the complete parking lot in the overhead camera.')
print('Top camera calibrated: ortho_scale=', round(top_camera.data.ortho_scale, 5))
coverage = grid_overlap_report(scene, camera_pairs, bounds, zmax + 0.015)

# ============================= RENDER =============================
# Save beside the existing .blend file (or on Desktop for unsaved .blend).
base_dir = root  # Same output directory as Part A: route/slot CSV and world GT
output_dir = os.path.join(base_dir, OUTPUT_FOLDER, BATCH_FOLDER_NAME, 'common')
os.makedirs(output_dir, exist_ok=True)


# ==================== PARKING SLOT ROI GROUND TRUTH ====================
# Slot 3-D polygon -> camera image polygon. Image origin is top-left.
# A valid projected ROI does NOT mean it is unoccluded by a vehicle.
EXPORT_SLOT_ROIS = True
ROI_SURFACE_Z_LOCAL = 0.16  # top surface of the asphalt base, controller-local units
ROI_MIN_VISIBLE_FRACTION = 0.05  # useful threshold, not a full-visibility guarantee


def slot_world_vertices(slot):
    """Counter-clockwise XY bay corners, transformed through the controller."""
    return [ctrl.matrix_world @ Vector((x, y, ROI_SURFACE_Z_LOCAL))
            for x, y, _ in slot_polygon_local(slot, ROI_SURFACE_Z_LOCAL)]


def polygon_area_xy(vertices):
    return abs(sum(vertices[i][0] * vertices[(i+1) % len(vertices)][1]
                   - vertices[(i+1) % len(vertices)][0] * vertices[i][1]
                   for i in range(len(vertices))) * 0.5) if len(vertices) >= 3 else 0.0


def clip_poly_to_image(vertices, W, H):
    """Sutherland-Hodgman clip in top-left-origin image pixel coordinates."""
    poly = list(vertices)
    boundaries = (
        (lambda p: p[0] >= 0, lambda a,b: (0.0, a[1] + (b[1]-a[1]) * (0-a[0])/(b[0]-a[0]))),
        (lambda p: p[0] <= W, lambda a,b: (float(W), a[1] + (b[1]-a[1]) * (W-a[0])/(b[0]-a[0]))),
        (lambda p: p[1] >= 0, lambda a,b: (a[0] + (b[0]-a[0]) * (0-a[1])/(b[1]-a[1]), 0.0)),
        (lambda p: p[1] <= H, lambda a,b: (a[0] + (b[0]-a[0]) * (H-a[1])/(b[1]-a[1]), float(H))),
    )
    for inside, intersect in boundaries:
        if not poly:
            break
        output = []
        start = poly[-1]
        start_in = inside(start)
        for end in poly:
            end_in = inside(end)
            if end_in != start_in:
                output.append(intersect(start, end))
            if end_in:
                output.append(end)
            start, start_in = end, end_in
        poly = output
    return poly


def export_parking_roi_ground_truth():
    bpy.context.view_layer.update()
    W = round(scene.render.resolution_x * scene.render.resolution_percentage / 100)
    H = round(scene.render.resolution_y * scene.render.resolution_percentage / 100)
    world_rows = []
    image_rows = []
    per_image = {}

    for s in SLOTS:
        world = slot_world_vertices(s)
        xy = [(float(p.x), float(p.y)) for p in world]
        world_rows.append({
            'slot_id': s['slot_id'], 'row': s['row'], 'slot_index': s['index'],
            'angle_deg': s['angle_deg'],
            'occupied': int(s['occupied']),
            'state': 'occupied' if s['occupied'] else 'vacant',
            'center_world_x': round(sum(p.x for p in world)/4, 7),
            'center_world_y': round(sum(p.y for p in world)/4, 7),
            'polygon_world_xyz': json.dumps([[round(float(v), 7) for v in p] for p in world]),
            'polygon_world_xy': json.dumps([[round(a, 7), round(b, 7)] for a,b in xy]),
        })

    for tag, camera in camera_pairs:
        image_name = 'Parking_Cam_' + tag + '.png'
        per_image[tag] = []
        for s in SLOTS:
            world_points = slot_world_vertices(s)
            projected = [world_to_camera_view(scene, camera, p) for p in world_points]
            front = all(p.z > 0 for p in projected)
            px_poly = [(float(p.x * W), float((1 - p.y) * H)) for p in projected] if front else []
            clipped = clip_poly_to_image(px_poly, W, H) if front else []
            full_area = polygon_area_xy(px_poly) if front else 0.0
            clipped_area = polygon_area_xy(clipped)
            fraction = clipped_area / full_area if full_area > 1e-9 else 0.0
            fraction = max(0.0, min(1.0, fraction))
            if not front:
                status = 'behind_camera'
            elif clipped_area <= 1e-7:
                status = 'outside_frame'
            elif fraction < 0.999:
                status = 'partial_frame'
            else:
                status = 'inside_frame'
            if clipped:
                bx0, by0 = min(p[0] for p in clipped), min(p[1] for p in clipped)
                bx1, by1 = max(p[0] for p in clipped), max(p[1] for p in clipped)
                x1, y1 = max(0, math.floor(bx0)), max(0, math.floor(by0))
                x2, y2 = min(W, math.ceil(bx1)), min(H, math.ceil(by1))
            else:
                x1 = y1 = x2 = y2 = None
            item = {
                'image': image_name, 'camera': tag, 'slot_id': s['slot_id'],
                'row': s['row'], 'slot_index': s['index'],
                'occupied': int(s['occupied']),
                'state': 'occupied' if s['occupied'] else 'vacant',
                'frame_status': status,
                'in_frame': int(clipped_area > 1e-7),
                'frame_coverage_fraction': round(fraction, 5),
                'roi_suitable_for_labeling': int(fraction >= ROI_MIN_VISIBLE_FRACTION),
                'occlusion_checked': False,
                'image_width': W, 'image_height': H,
                'bbox_xmin': x1, 'bbox_ymin': y1, 'bbox_xmax': x2, 'bbox_ymax': y2,
                'polygon_pixel_unclipped': json.dumps([[round(x, 3), round(y, 3)] for x,y in px_poly]),
                'polygon_pixel_clipped': json.dumps([[round(x, 3), round(y, 3)] for x,y in clipped]),
            }
            image_rows.append(item)
            per_image[tag].append(item)

    world_path = export_csv('parking_slot_world_rois.csv', world_rows, list(world_rows[0]))
    image_path = export_csv('parking_slot_camera_rois.csv', image_rows, list(image_rows[0]))
    json_path = os.path.join(output_dir, 'parking_slot_camera_rois.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'description': 'Projected bay footprint in each camera (not a vehicle mask; does not assess occlusion)',
            'pixel_coordinate_origin': 'top-left',
            'pixel_polygon_corner_order': 'local (-x,-y), (+x,-y), (+x,+y), (-x,+y)',
            'resolution': [W, H],
            'total_slots': len(SLOTS),
            'occupied_slots': sum(int(s['occupied']) for s in SLOTS),
            'camera_count': len(camera_pairs),
    'roi_ground_truth_csv': 'parking_slot_world_rois.csv',
    'roi_camera_csv': 'parking_slot_camera_rois.csv',
    'roi_camera_json': 'parking_slot_camera_rois.json',
            'cameras': per_image,
        }, f, indent=2, ensure_ascii=False)
    print('ROI ground truth:', world_path)
    print('Camera pixel ROIs:', image_path)
    print('Camera pixel ROIs JSON:', json_path)
    print(f'ROI records: {len(image_rows)} ({len(camera_pairs)} cameras x {len(SLOTS)} slots)')
    return world_path, image_path, json_path


metadata = {
    'scene': 'blender_parking_lot_v5_courtyard_loop_9cams.py',
    'camera_count': len(camera_pairs),
    'roi_ground_truth_csv': 'parking_slot_world_rois.csv',
    'roi_camera_csv': 'parking_slot_camera_rois.csv',
    'roi_camera_json': 'parking_slot_camera_rois.json',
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
        'layout': '4 corners + 4 side midpoints + 1 overhead orthographic',
        'top_orthographic_scale': float(top_camera.data.ortho_scale),
    },
    'lighting': {
        'sun_energy': SUN_ENERGY, 'world_strength': WORLD_STRENGTH,
        'exposure': EXPOSURE, 'view_transform': scene.view_settings.view_transform,
        'look': scene.view_settings.look,
    },
    'coverage_estimate': coverage,
    'cameras': [],
}


# ==================== V5 OCCUPANCY AUGMENTATION (80 SLOTS) ====================
# Same directory and CSV/JSON structure as the V2.6 augmentation dataset.
# The geometry, road graph, lighting, camera transforms, and slot IDs stay fixed.
# Only actual car meshes and occupancy flags change between scenes.
import copy
import shutil

LEVEL_RANGES = (
    ('L1', 0.00, 0.20),
    ('L2', 0.20, 0.40),
    ('L3', 0.40, 0.60),
    ('L4', 0.60, 0.80),
    ('L5', 0.80, 1.00),
)
assert len(camera_pairs) == 9
assert len(SLOTS) == 80
assert 1 <= SCENES_PER_LEVEL <= 16
assert 1 <= MAX_SCENES_PER_LEVEL <= SCENES_PER_LEVEL
assert set(RUN_LEVELS).issubset({rec[0] for rec in LEVEL_RANGES})

batch_root = os.path.join(root, OUTPUT_DIRECTORY_NAME, BATCH_FOLDER_NAME)
common_dir = os.path.join(batch_root, 'common')
os.makedirs(common_dir, exist_ok=True)

# Scene plan samples different integer vehicle counts inside each band, not
# five fixed percentages. At 80 stalls there are 16 counts per 20% interval.
master_rng = random.Random(BATCH_SEED)
scene_plan = []
for level, low, high in LEVEL_RANGES:
    counts = [k for k in range(len(SLOTS) + 1)
              if (low <= k / len(SLOTS) < high)
              or (level == 'L5' and low <= k / len(SLOTS) <= high)]
    if len(counts) < SCENES_PER_LEVEL:
        raise RuntimeError('Insufficient unique occupied counts for '+level)
    chosen_counts = master_rng.sample(counts, SCENES_PER_LEVEL)
    for scene_index, k in enumerate(chosen_counts, 1):
        scene_plan.append({
            'level': level, 'scene_id': 'scene_%03d' % scene_index,
            'occupied_count': k, 'vacant_count': len(SLOTS)-k,
            'occupancy_rate': k/len(SLOTS),
            'scene_seed': master_rng.randrange(1, 2**31),
            'status':'not_started'
        })

manifest_path = os.path.join(batch_root,'augmentation_manifest.csv')
manifest_fields = ['level','scene_id','occupied_count','vacant_count',
                   'occupancy_rate','scene_seed','relative_dir','status']

def write_manifest():
    with open(manifest_path,'w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        for item in scene_plan:
            writer.writerow({**item,
                             'relative_dir':item['level']+'/'+item['scene_id']})

# Preserve progress on rerun instead of resetting completed rows to not_started.
write_manifest()

# Camera data identical across all configurations (same perspective and ROI geometry).
static_metadata=copy.deepcopy(metadata)
static_metadata['scene'] = 'blender_parking_lot_v5_courtyard_loop_augmentation_9cams.py'
static_metadata['cameras'] = []
for tag, cam in camera_pairs:
    setting = next(pos for pos in positions if pos[0] == tag)
    aim = ([float(mid_x), float(mid_y), float(zmax)] if tag=='Top'
           else [float(setting[3]+AIM_OFFSET_X), float(setting[4]+AIM_OFFSET_Y),
                 float(zmax+TARGET_Z_ABOVE_GROUND)])
    static_metadata['cameras'].append({
        'tag':tag,'object_name':cam.name,'image':'Parking_Cam_'+tag+'.png',
        'position_world':[round(float(x),7) for x in cam.matrix_world.translation],
        'aim_point_world':[round(x,7) for x in aim],
        'rotation_euler_radians':[round(float(x),7) for x in cam.rotation_euler],
        'matrix_world_rows':[[round(float(x),7) for x in row] for row in cam.matrix_world],
        'projection_type':cam.data.type,
        'orthographic_scale':float(cam.data.ortho_scale) if cam.data.type=='ORTHO' else None,
        'lens_mm':float(cam.data.lens) if cam.data.type=='PERSP' else None,
        'sensor_width_mm':float(cam.data.sensor_width),
        'sensor_height_mm':float(cam.data.sensor_height),
        'sensor_fit':cam.data.sensor_fit,
        'resolution':[RESOLUTION_X,RESOLUTION_Y]
    })

original_camera=scene.camera
original_render_path=scene.render.filepath
original_output_dir=output_dir
expected_images=['Parking_Cam_'+tag+'.png' for tag,_ in camera_pairs]
expected_data=['parking_slot_camera_rois.csv', 'parking_slot_world_rois.csv',
               'parking_slot_camera_rois.json','parking_slots_expanded_v2.csv',
               'camera_metadata.json','scene_metadata.json',
               'route_nodes_expanded_v2.csv','route_edges_expanded_v2.csv',
               'example_route_expanded_v2.csv','expanded_v2_metadata.json']

# V2.6 body/cabin/wheel dimensions, with 90-degree horizontal vehicles
# for rows 5-8 to match EXACTLY the previously validated courtyard layout.
def create_vehicles_for_scene(chosen_indices):
    objects=[]
    for i, slot in enumerate(SLOTS):
        occupied = i in chosen_indices
        slot['occupied'] = int(occupied)
        if not occupied or not CREATE_CARS:
            continue
        x,y=slot['cx'],slot['cy']
        mat=M['car%d'%(1+i%4)]
        sid=slot['slot_id']
        if slot['angle_deg']==0:
            objects.append(box('Car_'+sid+'_Body',x,y,.57,1.75,4.1,.66,mat,.12))
            objects.append(box('Car_'+sid+'_Cabin',x,y,.99,1.45,2.18,.39,M['glass'],.1))
            for sx in (-1,1):
                for sy in (-1,1):
                    objects.append(box(f'Car_{sid}_Wheel_{sx}_{sy}',
                                       x+sx*.86,y+sy*1.26,.34,.20,.59,.43,M['tire'],.04))
        elif slot['angle_deg']==90:
            objects.append(box('Car_'+sid+'_Body',x,y,.57,4.1,1.75,.66,mat,.12))
            objects.append(box('Car_'+sid+'_Cabin',x,y,.99,2.18,1.45,.39,M['glass'],.1))
            for sx in (-1,1):
                for sy in (-1,1):
                    objects.append(box(f'Car_{sid}_Wheel_{sx}_{sy}',
                                       x+sx*1.26,y+sy*.86,.34,.59,.20,.43,M['tire'],.04))
        else:
            raise RuntimeError('Unexpected heading for '+sid)
    bpy.context.view_layer.update()
    return objects

def clear_vehicles(objects):
    for ob in objects:
        bpy.data.objects.remove(ob,do_unlink=True)
    bpy.context.view_layer.update()

def write_scene_tables(item):
    rows=[]
    for s in SLOTS:
        rows.append({
            'slot_id':s['slot_id'],'row':s['row'],'index':s['index'],
            'category':'standard','occupied':int(s['occupied']),
            'center_x_local':s['cx'],'center_y_local':s['cy'],
            'center_x_world':ORIGIN_X+s['cx']*PARKING_SCALE,
            'center_y_world':ORIGIN_Y+s['cy']*PARKING_SCALE,
            'width_world':SLOT_WIDTH*PARKING_SCALE,
            'depth_world':SLOT_DEPTH*PARKING_SCALE,
            'angle_deg':s['angle_deg'],
            'access_node_id':s['access_node_id'],
            'target_node_id':s['slot_node_id']
        })
    export_csv('parking_slots_expanded_v2.csv',rows,list(rows[0]))
    for fname in ('route_nodes_expanded_v2.csv','route_edges_expanded_v2.csv'):
        shutil.copy2(os.path.join(common_dir,fname),os.path.join(output_dir,fname))
    dest=next((s for s in SLOTS if not s['occupied'] and s['slot_id']==EXAMPLE_TARGET_SLOT),None)
    if dest is None:
        dest=next((s for s in SLOTS if not s['occupied']),None)
    path_ids, dist=shortest_path('ENTRY',dest['slot_node_id']) if dest else ([],0.0)
    route_rows=[{'order':j,'node_id':nid,
                 'x_world':node_data[nid]['x_world'],
                 'y_world':node_data[nid]['y_world']}
                for j,nid in enumerate(path_ids)]
    export_csv('example_route_expanded_v2.csv',route_rows,
               ['order','node_id','x_world','y_world'])
    with open(os.path.join(output_dir,'expanded_v2_metadata.json'),'w',encoding='utf-8') as f:
        json.dump({
            'version':'V5_Courtyard_Loop_Augmentation',
            'level':item['level'],'scene_id':item['scene_id'],
            'scale':PARKING_SCALE,'origin':[ORIGIN_X,ORIGIN_Y,ORIGIN_Z],
            'ground_width_world':2*X_LIMIT*PARKING_SCALE,
            'ground_depth_world':2*Y_LIMIT*PARKING_SCALE,
            'num_slots':len(SLOTS),'num_occupied':item['occupied_count'],
            'occupancy_rate':item['occupancy_rate'],
            'graph_nodes':len(node_data),'graph_edges':len(edge_data),
            'unreachable_slots':unreachable,
            'example_destination':dest['slot_id'] if dest else None,
            'example_distance_world_units':dist,
        },f,ensure_ascii=False,indent=2)

def scene_complete(folder):
    return (os.path.isfile(os.path.join(folder,'completed.marker')) and
            all(os.path.isfile(os.path.join(folder,f)) and
                os.path.getsize(os.path.join(folder,f))>0
                for f in expected_images+expected_data))

planned=[item for item in scene_plan
         if item['level'] in RUN_LEVELS and
         int(item['scene_id'].split('_')[1])<=MAX_SCENES_PER_LEVEL]
print('START V5 COURTYARD AUGMENTATION',len(planned),'scenes /',len(camera_pairs),'cameras')
print('Output:',batch_root)

try:
    for scene_number,item in enumerate(planned,1):
        level,scene_id=item['level'],item['scene_id']
        scene_dir=os.path.join(batch_root,level,scene_id)
        os.makedirs(scene_dir,exist_ok=True)
        if SKIP_COMPLETED_SCENES and scene_complete(scene_dir):
            item['status']='complete'
            write_manifest()
            print(f'[{scene_number}/{len(planned)}] SKIP {level}/{scene_id}')
            continue
        output_dir=scene_dir
        marker=os.path.join(scene_dir,'completed.marker')
        if os.path.isfile(marker):
            os.remove(marker)
        rng=random.Random(item['scene_seed'])
        indices=set(rng.sample(range(len(SLOTS)),item['occupied_count']))
        created=[]
        try:
            created=create_vehicles_for_scene(indices)
            assert sum(s['occupied'] for s in SLOTS)==item['occupied_count']
            print(f'[{scene_number}/{len(planned)}] {level}/{scene_id} '
                  f'{item["occupied_count"]}/80 ({item["occupancy_rate"]*100:.2f}%)',flush=True)
            write_scene_tables(item)
            if EXPORT_SLOT_ROIS:
                export_parking_roi_ground_truth()
            scene_meta={**item,
                'map_version':'V5_Courtyard_Loop','slot_count':len(SLOTS),
                'camera_count':len(camera_pairs),
                'camera_names':[tag for tag,_ in camera_pairs],
                'image_resolution':[RESOLUTION_X,RESOLUTION_Y],
                'occupancy_rate_percent':round(item['occupancy_rate']*100,6),
                'ground_truth_reference':'parking_slot_camera_rois.csv',
                'description':'80-slot exact occupancy. Image ROI is the projected ground polygon; occlusion is not assessed.'}
            with open(os.path.join(output_dir,'scene_metadata.json'),'w',encoding='utf-8') as f:
                json.dump(scene_meta,f,ensure_ascii=False,indent=2)
            camera_meta=copy.deepcopy(static_metadata)
            camera_meta.update({'level':level,'scene_id':scene_id,
                                'num_slots':len(SLOTS),
                                'num_occupied':item['occupied_count'],
                                'occupancy_rate':item['occupancy_rate']})
            with open(os.path.join(output_dir,'camera_metadata.json'),'w',encoding='utf-8') as f:
                json.dump(camera_meta,f,ensure_ascii=False,indent=2)
            if RENDER_ALL_CAMERAS:
                for tag,cam in camera_pairs:
                    png_path=os.path.join(output_dir,'Parking_Cam_'+tag+'.png')
                    scene.camera=cam
                    scene.render.filepath=png_path
                    bpy.ops.render.render(write_still=True)
                    if not os.path.isfile(png_path) or os.path.getsize(png_path)==0:
                        raise RuntimeError('PNG was not written: '+png_path)
                with open(marker,'w',encoding='utf-8') as f:
                    f.write('complete\n')
                item['status']='complete'
            else:
                item['status']='metadata_only'
            write_manifest()
        except Exception:
            item['status']='failed'
            write_manifest()
            raise
        finally:
            clear_vehicles(created)
finally:
    scene.camera=original_camera
    scene.render.filepath=original_render_path
    output_dir=original_output_dir
    write_manifest()

print('V5 AUGMENTATION FINISHED; manifest:',manifest_path)
print('Expected camera PNG count:',len(planned)*9)
