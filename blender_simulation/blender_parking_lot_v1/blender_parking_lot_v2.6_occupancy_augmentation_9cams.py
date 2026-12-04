# blender_parking_lot_v2.6_all_in_one.py
# Blender 5.3.0 | 84-slot parking lot + 8 oblique cameras + 1 overhead camera + ROI ground truth
# Run ONCE in Blender Scripting: builds map, generates CSV and Dijkstra routes,
# configures lighting, creates eight directional cameras + one overhead camera and renders nine PNGs.
# Base layout: blender_parking_lot_v2.5.py
# Camera framing: blender_four_corner_cameras_v2_5_fusion.py
# All dimensions and coordinates remain in their original coordinate systems.
# Note: Re-running regenerates the v2.5 parking collection and camera collection.
# Does not delete your v2.4 geometry, but v2.4 may be hidden from render.

# ======================== PART A: PARKING LOT + ROUTE CSV ========================
# Blender 5.3.0 — Parking environment V2 (independent from existing V1)
# 84 identical parking bays, 3x3 road network, route graph and nine V2 cameras.
# Open existing .blend in Blender > Scripting > Open this .py > Run Script.
# No original building, V1 parking or V1 cameras are deleted.
import bpy
import csv
import json
import math
import os
import random
import heapq
from mathutils import Vector

# ==================== USER SETTINGS ====================
SLOTS_PER_ROW = 14               # Even number: half to each side of central road
NUM_ROWS = 6                    # Exactly two parking rows around each driving aisle
SLOT_WIDTH = 2.50               # Generator-local dimensions
SLOT_DEPTH = 5.00
AISLE_WIDTH = 6.00
CROSS_ROAD_WIDTH = 6.00
PARKING_SCALE = 0.20             # Same Blender scale as finalized first layout
ORIGIN_X = -1.00
ORIGIN_Y = -8.10                # Keep expanded lot in front of building (+Y side)
ORIGIN_Z = 0.00
OCCUPANCY_RATE = 0.0            # Base geometry only; batch runner adds cars scene by scene
RANDOM_SEED = 24
CREATE_CARS = True
ADD_GREENERY = True
SHOW_EXAMPLE_ROUTE = False   # Route lines must not appear in training pictures
EXAMPLE_TARGET_SLOT = 'R05_S10'  # Occupied -> auto choose first free target
SHOW_ONLY_VERSION_2 = True      # Hide V1 collections, reversible in Outliner
OUTPUT_DIRECTORY_NAME = 'output'
# Batch dataset lives at output/augmentation; existing output images are untouched.
BATCH_FOLDER_NAME = 'augmentation'
BATCH_SEED = 20261125
SCENES_PER_LEVEL = 10
RUN_LEVELS = ('L1', 'L2', 'L3', 'L4', 'L5')
MAX_SCENES_PER_LEVEL = 10      # Set to 1 to test 5 scenes first, then restore 10
SKIP_COMPLETED_SCENES = True   # Requires completed.marker and all expected files

# Optional: absolute path for outputs; leave empty to use the .blend file folder.
OUTPUT_ROOT_OVERRIDE = '/Users/0409ernestgmail.com/Desktop/NCU/115-1/Computer Vision/Project Proposal/Blender/parking_lot_uf/blender_parking_lot_v2.6'
COLLECTION_NAME = 'Generated_Parking_Expanded_V2'
CONTROLLER_NAME = 'Parking_Lot_Expanded_V2_Controller'
CAMERA_COLLECTION_NAME = 'Parking_Cameras_Expanded_V2'

# ==================== VALIDATE SETTINGS ====================
assert NUM_ROWS == 6, 'This version supports exactly six rows.'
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
    'asphalt': material('V2_Expanded_Asphalt', (.23, .26, .29)),
    'road': material('V2_Expanded_Road', (.19, .22, .25)),
    'white': material('V2_Expanded_White', (.94, .94, .89)),
    'yellow': material('V2_Expanded_Yellow', (.95, .65, .07)),
    'curb': material('V2_Expanded_Concrete', (.51, .52, .52)),
    'grass': material('V2_Expanded_Grass', (.17, .36, .16)),
    'soil': material('V2_Expanded_Soil', (.26, .18, .11)),
    'shrub': material('V2_Expanded_Shrub', (.12, .30, .09)),
    'glass': material('V2_Expanded_Glass', (.07, .13, .18), .25),
    'tire': material('V2_Expanded_Tire', (.04, .045, .05)),
    'route': material('V2_Expanded_Example_Route', (1, .36, .015)),
    'car1': material('V2_Expanded_Car_Blue', (.05, .22, .48)),
    'car2': material('V2_Expanded_Car_Red', (.57, .08, .05)),
    'car3': material('V2_Expanded_Car_Silver', (.65, .69, .72)),
    'car4': material('V2_Expanded_Car_White', (.85, .86, .84)),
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

# ==================== LAYOUT GEOMETRY ====================
HALF_COUNT = SLOTS_PER_ROW//2
BANK_W = HALF_COUNT*SLOT_WIDTH
CENTRAL_X = 0.
LEFT_BANK_RIGHT = -CROSS_ROAD_WIDTH/2
LEFT_BANK_LEFT = LEFT_BANK_RIGHT - BANK_W
RIGHT_BANK_LEFT = CROSS_ROAD_WIDTH/2
RIGHT_BANK_RIGHT = RIGHT_BANK_LEFT + BANK_W
WEST_X = LEFT_BANK_LEFT - CROSS_ROAD_WIDTH/2
EAST_X = RIGHT_BANK_RIGHT + CROSS_ROAD_WIDTH/2
X_LIMIT = EAST_X + CROSS_ROAD_WIDTH/2 + 1.0
AISLES = [-26.,0.,26.]
ROW_GAP = AISLE_WIDTH/2 + SLOT_DEPTH/2
ROWS = [AISLES[0]-ROW_GAP, AISLES[0]+ROW_GAP,
        AISLES[1]-ROW_GAP, AISLES[1]+ROW_GAP,
        AISLES[2]-ROW_GAP, AISLES[2]+ROW_GAP]
Y_LIMIT = AISLES[-1] + AISLE_WIDTH/2 + SLOT_DEPTH + 1.5
SLOTS = []
for row,cy in enumerate(ROWS,1):
    aisle_y = AISLES[(row-1)//2]
    side=1 if cy>aisle_y else -1
    for j in range(SLOTS_PER_ROW):
        if j<HALF_COUNT:
            x=LEFT_BANK_LEFT+(j+.5)*SLOT_WIDTH
        else:
            x=RIGHT_BANK_LEFT+(j-HALF_COUNT+.5)*SLOT_WIDTH
        SLOTS.append(dict(slot_id=f'R{row:02d}_S{j+1:02d}',row=row,index=j+1,
                          cx=x,cy=cy,aisle_y=aisle_y,side=side,
                          occupied=0,category='standard'))

# Base covers parking and roads, with thin road-surface overlays.
box('Parking_Asphalt_Base_V2_Expanded',0,0,0,2*X_LIMIT,2*Y_LIMIT,.16,M['asphalt'],.08)
for i,ay in enumerate(AISLES,1):
    box(f'Horizontal_Aisle_{i}',0,ay,.09,2*(EAST_X+CROSS_ROAD_WIDTH/2),AISLE_WIDTH,.035,M['road'],.04)
for name,x in [('West',WEST_X),('Middle',0.),('East',EAST_X)]:
    box(f'North_South_Connector_{name}',x,0,.09,CROSS_ROAD_WIDTH,
        AISLES[-1]-AISLES[0]+AISLE_WIDTH,.035,M['road'],.04)

# Main entrance and exit are on south edge; both link into lower aisle.
ENTRY=(WEST_X,-Y_LIMIT+.9)
EXIT=(EAST_X,-Y_LIMIT+.9)
for name,x in [('Entry',WEST_X),('Exit',EAST_X)]:
    bot=(AISLES[0] - Y_LIMIT)/2
    box(name+'_Access_Road',x,bot,.10,CROSS_ROAD_WIDTH,
        AISLES[0]-(-Y_LIMIT),.045,M['road'],.04)
    label(name+'_Label',name.upper(),x-1.05,-Y_LIMIT+1.0,.75,M['yellow'])
    arrow(name+'_Direction',x,-Y_LIMIT+3.0,0,1 if name=='Entry' else -1,M['yellow'])

# Parking bay dividers, end-lines, 4 bank sections per 2-row block.
for row,cy in enumerate(ROWS,1):
    for bank_index,(left,right) in enumerate([(LEFT_BANK_LEFT,LEFT_BANK_RIGHT),
                                              (RIGHT_BANK_LEFT,RIGHT_BANK_RIGHT)],1):
        for i in range(HALF_COUNT+1):
            x=left+i*SLOT_WIDTH
            line(f'Parking_Bay_Line_R{row}_B{bank_index}_{i}',
                 (x,cy-SLOT_DEPTH/2),(x,cy+SLOT_DEPTH/2),.045,M['white'])
        aisle_y=AISLES[(row-1)//2]
        outer_y=cy+(SLOT_DEPTH/2 if cy>aisle_y else -SLOT_DEPTH/2)
        line(f'Parking_Back_R{row}_B{bank_index}',(left,outer_y),(right,outer_y),.045,M['white'])

# Distinct one-way direction for each horizontal lane. North/south connectors
# are two-way, so the road graph provides multiple legitimate route choices.
for ai,ay in enumerate(AISLES):
    direction=1 if ai in (0,2) else -1
    for xx in [-BANK_W/2-3,-BANK_W/2+3,BANK_W/2-3,BANK_W/2+3]:
        arrow(f'Aisle{ai+1}_Arrow_{xx}',xx,ay,direction,0,
              M['yellow'] if ai==1 else M['white'])
    for j in range(8):
        xx=-X_LIMIT+2+j*(2*X_LIMIT-4)/7
        line(f'Aisle_{ai}_Center_Dash_{j}',(xx-.45,ay),(xx+.45,ay),.055,M['white'])
for xname,xx in [('West',WEST_X),('Center',0.),('East',EAST_X)]:
    for yi in [-18.,-8.,8.,18.]:
        arrow(f'Connector_{xname}_North_{yi}',xx-.9,yi,0,1,M['white'],.6)
        arrow(f'Connector_{xname}_South_{yi}',xx+.9,yi,0,-1,M['white'],.6)

# Crosswalks near road intersections; do not place landscaping in roads.
for ai,ay in enumerate(AISLES):
    for xname,xx in [('W',WEST_X),('C',0.),('E',EAST_X)]:
        for k in range(5):
            x=xx-1.5+k*.75
            box(f'Crosswalk_{ai}_{xname}_{k}',x,ay,.21,.28,AISLE_WIDTH-.7,.016,M['white'])

# Landscaped strips are only in the free buffer between parking blocks.
if ADD_GREENERY:
    for yi,yy in enumerate([-13.,13.]):
        for bi,(left,right) in enumerate([(LEFT_BANK_LEFT,LEFT_BANK_RIGHT),
                                          (RIGHT_BANK_LEFT,RIGHT_BANK_RIGHT)]):
            w=right-left-1.0
            mid=(left+right)/2
            box(f'Green_Soil_{yi}_{bi}',mid,yy,.16,w,3.0,.13,M['soil'],.08)
            box(f'Green_Grass_{yi}_{bi}',mid,yy,.25,w-.2,2.7,.055,M['grass'],.06)
            for j in range(4):
                sx=left+1.4+j*(w-2.8)/3
                box(f'Shrub_{yi}_{bi}_{j}',sx,yy,.42,.7,.6,.36,M['shrub'],.12)

# Cars: exact rounded 80% occupancy, random stable positions.
selected=set(random.sample(range(len(SLOTS)),round(OCCUPANCY_RATE*len(SLOTS))))
for i,s in enumerate(SLOTS):
    s['occupied']=int(i in selected)
    if not CREATE_CARS or not s['occupied']:
        continue
    x,y=s['cx'],s['cy']
    cmat=M[f'car{1+i%4}']
    box(f"Car_{s['slot_id']}_Body",x,y,.57,1.75,4.1,.66,cmat,.12)
    box(f"Car_{s['slot_id']}_Cabin",x,y,.99,1.45,2.18,.39,M['glass'],.1)
    for side in (-1,1):
        for end in (-1,1):
            box(f"Car_{s['slot_id']}_Wheel_{side}_{end}",x+side*.86,y+end*1.26,.34,
                .20,.59,.43,M['tire'],.04)

# ==================== DIRECTED ROAD NETWORK ====================
# Junctions at three vertical roads x three horizontal aisles.
# Each horizontal aisle is sampled at ALL slot x positions to ensure
# every parking entrance is exactly located on a navigable edge.
node_data={}
edge_data=[]
adj={}

def node(node_id,x,y,kind,slot_id=''):
    node_data[node_id]={'node_id':node_id,'x_local':x,'y_local':y,
                        'x_world':ORIGIN_X+x*PARKING_SCALE,
                        'y_world':ORIGIN_Y+y*PARKING_SCALE,
                        'kind':kind,'slot_id':slot_id}
    adj[node_id]=[]
    return node_id

def edge(a,b,kind='road',both=False):
    ax,ay=node_data[a]['x_local'],node_data[a]['y_local']
    bx,by=node_data[b]['x_local'],node_data[b]['y_local']
    w=math.hypot(bx-ax,by-ay)*PARKING_SCALE
    def emit(u,v):
        edge_data.append({'edge_id':f'E{len(edge_data)+1:05d}',
                          'from_node':u,'to_node':v,'weight':round(w,6),'kind':kind})
        adj[u].append((v,w))
    emit(a,b)
    if both: emit(b,a)

all_x=sorted(set([WEST_X,0.,EAST_X]+[s['cx'] for s in SLOTS]))
# Horizontal rows: alternate directions to exercise route planning.
horiz={}
for aidx,ay in enumerate(AISLES):
    ids=[node(f'A{aidx}_{k:03d}',x,ay,'road') for k,x in enumerate(all_x)]
    horiz[aidx]=dict(zip(all_x,ids))
    for i in range(len(ids)-1):
        if aidx==1:
            edge(ids[i+1],ids[i])  # middle road westbound
        else:
            edge(ids[i],ids[i+1])  # lower / upper roads eastbound

# Vertical roads two-way; intersection nodes reused (no disconnected joins).
for j,x in enumerate([WEST_X,0.,EAST_X]):
    for a in range(len(AISLES)-1):
        y0,y1=AISLES[a],AISLES[a+1]
        prev=horiz[a][x]
        divisions=5
        for t in range(1,divisions):
            iy=y0+(y1-y0)*t/divisions
            curr=node(f'V{j}_{a}_{t}',x,iy,'road')
            edge(prev,curr,both=True)
            prev=curr
        edge(prev,horiz[a+1][x],both=True)

# Entrances and parking bay connectors, bidirectional into parking spots.
node('ENTRY',*ENTRY,'entry')
node('EXIT',*EXIT,'exit')
edge('ENTRY',horiz[0][WEST_X],'entrance')
edge(horiz[0][EAST_X],'EXIT','exit')
for s in SLOTS:
    aidx=(s['row']-1)//2
    x=s['cx']; ay=s['aisle_y']
    access_y=ay+3.25*s['side']
    aid='ACCESS_'+s['slot_id']
    tid='SLOT_'+s['slot_id']
    node(aid,x,access_y,'access',s['slot_id'])
    node(tid,x,s['cy'],'slot',s['slot_id'])
    edge(horiz[aidx][x],aid,'parking_access',both=True)
    edge(aid,tid,'parking_entry',both=True)
    s['access_node_id']=aid
    s['slot_node_id']=tid

# Dijkstra reachability + sample path, optional visible route geometry.
def shortest_path(start,goal):
    pq=[(0.0,start)]
    best={start:0.0}
    parent={}
    while pq:
        dist,u=heapq.heappop(pq)
        if dist>best[u]+1e-9: continue
        if u==goal: break
        for v,w in adj[u]:
            nd=dist+w
            if nd < best.get(v,float('inf')):
                best[v]=nd; parent[v]=u
                heapq.heappush(pq,(nd,v))
    if goal not in best: return [],float('inf')
    path=[goal]
    while path[-1]!=start: path.append(parent[path[-1]])
    return list(reversed(path)),best[goal]

unreachable=[s['slot_id'] for s in SLOTS if
             not shortest_path('ENTRY',s['slot_node_id'])[0]]
if unreachable:
    raise RuntimeError('Unreachable parking spots: '+', '.join(unreachable))

by_slot={s['slot_id']:s for s in SLOTS}
target=by_slot.get(EXAMPLE_TARGET_SLOT)
if target is None or target['occupied']:
    target=next((s for s in SLOTS if not s['occupied']),None)
route_path=[]; route_dist=0.
if target:
    route_path,route_dist=shortest_path('ENTRY',target['slot_node_id'])
    if SHOW_EXAMPLE_ROUTE:
        for i,(a,b) in enumerate(zip(route_path,route_path[1:])):
            aa=node_data[a]; bb=node_data[b]
            line(f'Example_Route_{i:03d}',(aa['x_local'],aa['y_local']),
                 (bb['x_local'],bb['y_local']),.18,M['route'],.26)
        label('Selected_Target_Label','TARGET',target['cx']-.85,target['cy']+.9,.48,M['route'])

# ==================== OUTPUT FILES ====================
if OUTPUT_ROOT_OVERRIDE:
    root = os.path.abspath(os.path.expanduser(OUTPUT_ROOT_OVERRIDE))
elif not bpy.data.filepath:
    root = os.path.join(os.path.expanduser('~'), 'Desktop')
else:
    root = os.path.dirname(bpy.data.filepath)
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
                     'access_node_id':s['access_node_id'],
                     'target_node_id':s['slot_node_id']})
slot_path=export_csv('parking_slots_expanded_v2.csv',slot_csv,list(slot_csv[0]))
node_path=export_csv('route_nodes_expanded_v2.csv',list(node_data.values()),
                     list(next(iter(node_data.values()))))
edge_path=export_csv('route_edges_expanded_v2.csv',edge_data,list(edge_data[0]))
path_rows=[{'order':i,'node_id':nid,
            'x_world':node_data[nid]['x_world'],
            'y_world':node_data[nid]['y_world']}
           for i,nid in enumerate(route_path)]
path_csv=export_csv('example_route_expanded_v2.csv',path_rows,
                    ['order','node_id','x_world','y_world'])

# ==================== CAMERA GENERATION IS HANDLED BELOW ====================
# Single four-camera pipeline: Part B. No duplicate camera creation.
camera_metadata = []

with open(os.path.join(output_dir,'expanded_v2_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({'scale':PARKING_SCALE,'origin':[ORIGIN_X,ORIGIN_Y,ORIGIN_Z],
               'ground_width_world':2*X_LIMIT*PARKING_SCALE,
               'ground_depth_world':2*Y_LIMIT*PARKING_SCALE,
               'num_slots':len(SLOTS),'num_occupied':sum(s['occupied'] for s in SLOTS),
               'graph_nodes':len(node_data),'graph_edges':len(edge_data),
               'unreachable_slots':unreachable,
               'example_destination':target['slot_id'] if target else None,
               'example_distance_world_units':route_dist,
               'cameras':camera_metadata},f,indent=2)

# ==================== SCENE VISIBILITY ====================
if SHOW_ONLY_VERSION_2:
    for name in ('Generated_Parking_V2_4','Generated_Parking_V2_3',
                 'Generated_Parking_V3','Generated_Parking','Python_Parking_Lot'):
        old=bpy.data.collections.get(name)
        if old and old!=col:
            old.hide_viewport=True
            old.hide_render=True

bpy.ops.object.select_all(action='DESELECT')
ctrl.select_set(True)
bpy.context.view_layer.objects.active=ctrl
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            area.spaces.active.overlay.show_relationship_lines=False

print('\n========== EXPANDED PARKING VERSION 2 ==========')
print('Scale:',PARKING_SCALE,' Origin:',tuple(ctrl.location))
print('Slots:',len(SLOTS),' Occupied:',sum(s['occupied'] for s in SLOTS))
print('Dimensions in Blender world units:',round(2*X_LIMIT*PARKING_SCALE,2),
      'x',round(2*Y_LIMIT*PARKING_SCALE,2))
print('Graph nodes / directed edges:',len(node_data),len(edge_data))
print('All parking spaces accessible by route graph:',not unreachable)
print('Example path:',target['slot_id'] if target else 'none')
print('Files saved in:',output_dir)
print('===============================================\n')


# ======================== PART B: FUSION CAMERAS + LIGHT + PNG ========================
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
    x, y = slot['cx'], slot['cy']
    w, d = SLOT_WIDTH * 0.5, SLOT_DEPTH * 0.5
    local_points = ((x-w,y-d), (x+w,y-d), (x+w,y+d), (x-w,y+d))
    return [ctrl.matrix_world @ Vector((xx, yy, ROI_SURFACE_Z_LOCAL))
            for xx, yy in local_points]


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
    'scene': 'blender_parking_lot_v2.6_nine_cameras_with_roi.py',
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

# ==================== AUGMENTATION: 5 LEVELS x 10 CONFIGURATIONS x 9 VIEWS ====================
# Scene-specific output layout:
# output/augmentation/L1/scene_001/{9 PNG, parking_slot_camera_rois.csv,
# parking_slot_world_rois.csv, parking_slot_camera_rois.json, slot/route CSV,
# camera_metadata.json, scene_metadata.json, completed.marker}
# The original 9-camera image projection/ROI exporter above is reused unchanged.
import shutil
import copy

LEVEL_RANGES = (
    ('L1', 0.00, 0.20),
    ('L2', 0.20, 0.40),
    ('L3', 0.40, 0.60),
    ('L4', 0.60, 0.80),
    ('L5', 0.80, 1.00),
)

assert len(camera_pairs) == 9, 'Nine cameras (including Top) are required.'
assert len(SLOTS) == 84, 'This dataset is designed for the 84-slot V2.6 lot.'
assert 1 <= SCENES_PER_LEVEL <= 17
assert 1 <= MAX_SCENES_PER_LEVEL <= SCENES_PER_LEVEL
assert set(RUN_LEVELS).issubset({name for name, _, _ in LEVEL_RANGES})

# Generate 10 distinct integer occupied counts per level from the requested
# percentage interval. Sampling discrete counts ensures exactly 0..84 cars
# and the *reported* percentage always matches the rendered occupancy.
master_rng = random.Random(BATCH_SEED)
scene_plan = []
for level, low, high in LEVEL_RANGES:
    allowed_counts = [k for k in range(len(SLOTS) + 1)
                      if (low <= k / len(SLOTS) < high)
                      or (level == 'L5' and low <= k / len(SLOTS) <= high)]
    if len(allowed_counts) < SCENES_PER_LEVEL:
        raise RuntimeError('Not enough unique occupancy counts for ' + level)
    counts = master_rng.sample(allowed_counts, SCENES_PER_LEVEL)
    for index, occupied_count in enumerate(counts, 1):
        scene_id = 'scene_%03d' % index
        scene_seed = master_rng.randrange(1, 2**31)
        scene_plan.append({
            'level': level,
            'scene_id': scene_id,
            'occupied_count': occupied_count,
            'vacant_count': len(SLOTS) - occupied_count,
            'occupancy_rate': occupied_count / len(SLOTS),
            'scene_seed': scene_seed,
        })

batch_root = os.path.join(root, OUTPUT_DIRECTORY_NAME, BATCH_FOLDER_NAME)
common_dir = os.path.join(batch_root, 'common')
os.makedirs(batch_root, exist_ok=True)

# Save full reproducible scene plan before any rendering.
plan_csv_path = os.path.join(batch_root, 'augmentation_manifest.csv')
manifest_fields = ['level','scene_id','occupied_count','vacant_count',
                   'occupancy_rate','scene_seed','relative_dir','status']

def write_manifest():
    manifest = []
    for item in scene_plan:
        r = dict(item)
        r['relative_dir'] = '%s/%s' % (r['level'], r['scene_id'])
        r['status'] = r.get('status', 'not_started')
        manifest.append(r)
    with open(plan_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=manifest_fields, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(manifest)

write_manifest()

# Camera layout stays fixed across scenes. Record it once, then include it
# inside every scene's camera_metadata.json for compatibility.
static_metadata = copy.deepcopy(metadata)
static_metadata['cameras'] = []
for tag, cam in camera_pairs:
    pos = next((p for p in positions if p[0] == tag))
    aim = [float(mid_x), float(mid_y), float(zmax)] if tag == 'Top' else [
        float(pos[3] + AIM_OFFSET_X), float(pos[4] + AIM_OFFSET_Y),
        float(zmax + TARGET_Z_ABOVE_GROUND)]
    static_metadata['cameras'].append({
        'tag': tag,
        'object_name': cam.name,
        'image': 'Parking_Cam_' + tag + '.png',
        'position_world': [round(float(v), 7) for v in cam.matrix_world.translation],
        'aim_point_world': [round(float(v), 7) for v in aim],
        'rotation_euler_radians': [round(float(v), 7) for v in cam.rotation_euler],
        'matrix_world_rows': [[round(float(v), 7) for v in row] for row in cam.matrix_world],
        'projection_type': cam.data.type,
        'orthographic_scale': (float(cam.data.ortho_scale) if cam.data.type == 'ORTHO' else None),
        'lens_mm': (float(cam.data.lens) if cam.data.type == 'PERSP' else None),
        'sensor_width_mm': float(cam.data.sensor_width),
        'sensor_height_mm': float(cam.data.sensor_height),
        'sensor_fit': cam.data.sensor_fit,
        'resolution': [RESOLUTION_X, RESOLUTION_Y],
    })

original_camera = scene.camera
original_render_path = scene.render.filepath
original_output_dir = output_dir
expected_images = ['Parking_Cam_' + tag + '.png' for tag, cam in camera_pairs]
expected_data = ['parking_slot_camera_rois.csv', 'parking_slot_world_rois.csv',
                 'parking_slot_camera_rois.json', 'parking_slots_expanded_v2.csv',
                 'camera_metadata.json', 'scene_metadata.json']

# Real mesh objects are created/destroyed between configurations. The parking
# layout, road graph, camera transforms, illumination, and Slot IDs stay fixed.
def create_vehicles_for_scene(chosen_indices):
    created = []
    for i, slot in enumerate(SLOTS):
        is_occupied = i in chosen_indices
        slot['occupied'] = int(is_occupied)
        if not is_occupied:
            continue
        x, y = slot['cx'], slot['cy']
        car_mat = M['car%d' % (1 + i % 4)]
        sid = slot['slot_id']
        created.append(box('Car_%s_Body' % sid, x, y, .57,
                           1.75, 4.1, .66, car_mat, .12))
        created.append(box('Car_%s_Cabin' % sid, x, y, .99,
                           1.45, 2.18, .39, M['glass'], .1))
        for side in (-1, 1):
            for end in (-1, 1):
                created.append(box('Car_%s_Wheel_%d_%d' % (sid, side, end),
                                   x + side*.86, y + end*1.26, .34,
                                   .20, .59, .43, M['tire'], .04))
    bpy.context.view_layer.update()
    return created

def clear_scene_vehicles(created):
    for ob in created:
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.context.view_layer.update()

def write_scene_tables(item):
    slot_rows = []
    for s in SLOTS:
        slot_rows.append({
            'slot_id': s['slot_id'], 'row': s['row'], 'index': s['index'],
            'category': 'standard', 'occupied': int(s['occupied']),
            'center_x_local': s['cx'], 'center_y_local': s['cy'],
            'center_x_world': ORIGIN_X+s['cx']*PARKING_SCALE,
            'center_y_world': ORIGIN_Y+s['cy']*PARKING_SCALE,
            'width_world': SLOT_WIDTH*PARKING_SCALE,
            'depth_world': SLOT_DEPTH*PARKING_SCALE,
            'access_node_id': s['access_node_id'],
            'target_node_id': s['slot_node_id'],
        })
    export_csv('parking_slots_expanded_v2.csv', slot_rows, list(slot_rows[0]))
    for file_name in ('route_nodes_expanded_v2.csv', 'route_edges_expanded_v2.csv'):
        shutil.copy2(os.path.join(common_dir, file_name),
                     os.path.join(output_dir, file_name))
    dest = next((s for s in SLOTS if not s['occupied'] and
                 s['slot_id'] == EXAMPLE_TARGET_SLOT), None)
    if dest is None:
        dest = next((s for s in SLOTS if not s['occupied']), None)
    path_ids, path_distance = shortest_path('ENTRY', dest['slot_node_id']) if dest else ([], 0.0)
    path_rows = [dict(order=j, node_id=nid,
                      x_world=node_data[nid]['x_world'],
                      y_world=node_data[nid]['y_world'])
                 for j, nid in enumerate(path_ids)]
    export_csv('example_route_expanded_v2.csv', path_rows,
               ['order', 'node_id', 'x_world', 'y_world'])
    with open(os.path.join(output_dir, 'expanded_v2_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'level': item['level'], 'scene_id': item['scene_id'],
            'scale': PARKING_SCALE,
            'origin': [ORIGIN_X, ORIGIN_Y, ORIGIN_Z],
            'num_slots': len(SLOTS),
            'num_occupied': item['occupied_count'],
            'occupancy_rate': item['occupancy_rate'],
            'graph_nodes': len(node_data),
            'graph_edges': len(edge_data),
            'unreachable_slots': unreachable,
            'example_destination': dest['slot_id'] if dest else None,
            'example_distance_world_units': path_distance,
        }, f, indent=2, ensure_ascii=False)

def scene_complete(folder):
    marker = os.path.join(folder, 'completed.marker')
    return os.path.isfile(marker) and all(os.path.isfile(os.path.join(folder, n))
                                          for n in expected_images + expected_data)

planned_to_render = [it for it in scene_plan if it['level'] in RUN_LEVELS and
                     int(it['scene_id'].split('_')[1]) <= MAX_SCENES_PER_LEVEL]
print('=== START PARKING DATA AUGMENTATION ===')
print('Scenes selected:', len(planned_to_render), '| Cameras:', len(camera_pairs))
print('Output:', batch_root)

try:
    for number, item in enumerate(planned_to_render, 1):
        level, scene_id = item['level'], item['scene_id']
        scene_dir = os.path.join(batch_root, level, scene_id)
        os.makedirs(scene_dir, exist_ok=True)
        if SKIP_COMPLETED_SCENES and scene_complete(scene_dir):
            item['status'] = 'complete'
            write_manifest()
            print('[%d/%d] SKIP completed %s/%s' %
                  (number, len(planned_to_render), level, scene_id))
            continue

        output_dir = scene_dir  # Used by ORIGINAL export_csv() and ROI exporter
        marker = os.path.join(scene_dir, 'completed.marker')
        if os.path.exists(marker):
            os.remove(marker)
        rng = random.Random(item['scene_seed'])
        chosen = set(rng.sample(range(len(SLOTS)), item['occupied_count']))
        created = []
        try:
            created = create_vehicles_for_scene(chosen)
            assert sum(s['occupied'] for s in SLOTS) == item['occupied_count']
            print('[%d/%d] %s/%s, occupancy=%d/84 (%.2f%%)' %
                  (number, len(planned_to_render), level, scene_id,
                   item['occupied_count'], item['occupancy_rate']*100), flush=True)
            write_scene_tables(item)
            if EXPORT_SLOT_ROIS:
                export_parking_roi_ground_truth()  # 84 world + 756 camera ROI records

            scene_meta = dict(item)
            scene_meta.update({
                'slot_count': len(SLOTS),
                'camera_count': len(camera_pairs),
                'camera_names': [tag for tag, _ in camera_pairs],
                'image_resolution': [RESOLUTION_X, RESOLUTION_Y],
                'ground_truth_reference': 'parking_slot_camera_rois.csv',
                'occupancy_rate_percent': round(item['occupancy_rate'] * 100, 6),
                'description': 'Actual discrete occupied cars / 84 slots; ground-plane ROI does not measure occlusion.',
            })
            with open(os.path.join(scene_dir, 'scene_metadata.json'), 'w', encoding='utf-8') as f:
                json.dump(scene_meta, f, ensure_ascii=False, indent=2)
            camera_meta = copy.deepcopy(static_metadata)
            camera_meta.update({'level':level, 'scene_id':scene_id,
                                'num_slots': len(SLOTS),
                                'num_occupied':item['occupied_count'],
                                'occupancy_rate':item['occupancy_rate']})
            with open(os.path.join(scene_dir, 'camera_metadata.json'), 'w', encoding='utf-8') as f:
                json.dump(camera_meta, f, ensure_ascii=False, indent=2)

            if RENDER_ALL_CAMERAS:
                for tag, camera in camera_pairs:
                    image_path = os.path.join(scene_dir, 'Parking_Cam_' + tag + '.png')
                    scene.camera = camera
                    scene.render.filepath = image_path
                    bpy.ops.render.render(write_still=True)
                    if not os.path.isfile(image_path):
                        raise RuntimeError('Missing camera PNG: ' + image_path)
            else:
                print('WARNING: RENDER_ALL_CAMERAS=False; no PNGs generated.')

            if RENDER_ALL_CAMERAS:
                with open(marker, 'w', encoding='utf-8') as f:
                    f.write('complete\n')
                item['status'] = 'complete'
            else:
                item['status'] = 'metadata_only'
            write_manifest()
        except Exception as exc:
            item['status'] = 'failed'
            write_manifest()
            print('FAILED:', level, scene_id, str(exc), flush=True)
            raise
        finally:
            clear_scene_vehicles(created)
finally:
    scene.camera = original_camera
    scene.render.filepath = original_render_path
    output_dir = original_output_dir
    write_manifest()

print('=== BATCH DATASET COMPLETE ===')
print('Manifest:', plan_csv_path)
print('Expected completed scene PNGs:', len(planned_to_render) * 9)
print('The base map, original output folder and team project files are not deleted.')
