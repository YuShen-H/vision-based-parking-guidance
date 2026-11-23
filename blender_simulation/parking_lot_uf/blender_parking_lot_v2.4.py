# Blender 5.3.0 - Procedural Parking Lot Generator v2.4
# Multi-zone one-way loop parking lot with a route-planning graph.
#
# Run: Blender > Scripting > Open this file > Run Script
#
# Main design:
#   - 4 parking rows x 12 spaces = 48 spaces
#   - Two parallel one-way driving aisles
#   - Side connector roads form a continuous circulation loop
#   - Separate entry and exit spurs
#   - Accessible / EV-marked spaces, pedestrian crossings, landscaped islands
#   - Exports parking_slots, route_nodes and route_edges CSV files
#
# All generated geometry is parented to one Empty controller.
# Existing building and scene objects are not deleted or moved.

import bpy
import csv
import math
import os
import random
from mathutils import Vector

# ============================================================
# 1. USER SETTINGS
# ============================================================

# Parking layout
SLOTS_PER_ROW = 12
SLOT_WIDTH = 2.50
SLOT_DEPTH = 5.00
NUM_PARKING_ROWS = 4

# Driving network
AISLE_WIDTH = 6.00
SIDE_ROAD_WIDTH = 6.00
CENTERLINE_NODE_SPACING = 4.0

# Scale and placement (preserve the previously selected scale)
PARKING_SCALE = 0.2
ORIGIN_X = -1.00
ORIGIN_Y = -2.00       # More negative moves the lot farther from a building on +Y
ORIGIN_Z = 0.0

# Road / ground appearance
GROUND_THICKNESS = 0.16
CURB_WIDTH = 0.22
CURB_HEIGHT = 0.12
LINE_WIDTH = 0.045
LINE_HEIGHT = 0.018
SIDE_MARGIN = 1.50
END_MARGIN = 1.50

# Vehicle population
CREATE_CARS = True
OCCUPANCY_RATE = 0.9
RANDOM_SEED = 24
CAR_WIDTH = 1.82
CAR_LENGTH = 4.35
CAR_HEIGHT = 1.42

# Special spaces
ACCESSIBLE_SPACES_PER_ROW = 0
EV_SPACES_PER_ROW = 0

# Landscaping / pedestrian details
ADD_LANDSCAPING = True
ADD_PEDESTRIAN_CROSSINGS = True
ADD_SPEED_BUMPS = True

# Output
COLLECTION_NAME = "Generated_Parking_V2_4"
CONTROLLER_NAME = "Parking_Lot_Controller_V2_4"
SLOT_CSV = "parking_slots_v2_4.csv"
NODE_CSV = "route_nodes_v2_4.csv"
EDGE_CSV = "route_edges_v2_4.csv"

# ============================================================
# 2. MATERIALS
# ============================================================

def mat(name, color, roughness=0.82, metallic=0.0):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return m

ASPHALT = mat("V24_Asphalt", (0.16, 0.19, 0.22))
ASPHALT_PATCH = mat("V24_Road_Surface", (0.20, 0.22, 0.24))
WHITE = mat("V24_White_Marking", (0.94, 0.94, 0.87))
YELLOW = mat("V24_Traffic_Yellow", (0.98, 0.67, 0.06))
BLUE = mat("V24_Accessible_Blue", (0.06, 0.30, 0.68))
GREEN = mat("V24_EV_Green", (0.10, 0.48, 0.22))
CONCRETE = mat("V24_Concrete", (0.52, 0.55, 0.56))
GRASS = mat("V24_Grass", (0.15, 0.31, 0.13))
SOIL = mat("V24_Soil", (0.22, 0.14, 0.08))
SHRUB = mat("V24_Shrub", (0.10, 0.25, 0.08))
DARK = mat("V24_Dark_Metal", (0.045, 0.055, 0.06), 0.5, 0.25)
GLASS = mat("V24_Glass", (0.025, 0.075, 0.11), 0.22, 0.2)
CAR_MATS = [
    mat("V24_Car_Blue", (0.025, 0.18, 0.42), 0.32, 0.25),
    mat("V24_Car_Red", (0.52, 0.055, 0.035), 0.32, 0.2),
    mat("V24_Car_Silver", (0.56, 0.61, 0.64), 0.3, 0.35),
    mat("V24_Car_White", (0.82, 0.84, 0.82), 0.32, 0.12),
]
TIRE = mat("V24_Tire", (0.018, 0.02, 0.022))

# ============================================================
# 3. COLLECTION AND CONTROLLER
# ============================================================

old = bpy.data.collections.get(COLLECTION_NAME)
if old:
    for ob in list(old.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.collections.remove(old)

col = bpy.data.collections.new(COLLECTION_NAME)
bpy.context.scene.collection.children.link(col)

controller = bpy.data.objects.new(CONTROLLER_NAME, None)
col.objects.link(controller)
controller.empty_display_type = 'CIRCLE'
controller.empty_display_size = 2.0
controller.location = (ORIGIN_X, ORIGIN_Y, ORIGIN_Z)
controller.scale = (PARKING_SCALE, PARKING_SCALE, PARKING_SCALE)
controller.show_in_front = True

def add_obj(obj):
    col.objects.link(obj)
    obj.parent = controller
    obj.matrix_parent_inverse.identity()
    return obj

# ============================================================
# 4. GEOMETRY HELPERS
# ============================================================

def box(name, loc, dims, material, bevel=0.0):
    x, y, z = loc
    dx, dy, dz = [v/2 for v in dims]
    verts = [
        (x-dx,y-dy,z-dz),(x+dx,y-dy,z-dz),
        (x+dx,y+dy,z-dz),(x-dx,y+dy,z-dz),
        (x-dx,y-dy,z+dz),(x+dx,y-dy,z+dz),
        (x+dx,y+dy,z+dz),(x-dx,y+dy,z+dz)
    ]
    faces = [(0,1,2,3),(4,7,6,5),(0,4,5,1),
             (1,5,6,2),(2,6,7,3),(3,7,4,0)]
    mesh = bpy.data.meshes.new(name+"_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    add_obj(ob)
    if bevel:
        b = ob.modifiers.new("Edge_Rounding", 'BEVEL')
        b.width = bevel
        b.segments = 2
        ob.modifiers.new("Weighted_Normals", 'WEIGHTED_NORMAL')
    return ob

def text_obj(name, body, loc, size, material, rotation=0):
    cu = bpy.data.curves.new(name+"_Font", 'FONT')
    cu.body = body
    cu.size = size
    cu.extrude = 0.002
    ob = bpy.data.objects.new(name, cu)
    add_obj(ob)
    ob.location = loc
    ob.rotation_euler[2] = rotation
    cu.materials.append(material)
    return ob

def arrow_triangle(name, tip, direction, length, width, z, material):
    dx, dy = direction
    px, py = -dy, dx
    bx, by = tip[0]-dx*length, tip[1]-dy*length
    verts = [(tip[0],tip[1],z),
             (bx+px*width/2,by+py*width/2,z),
             (bx-px*width/2,by-py*width/2,z)]
    mesh = bpy.data.meshes.new(name+"_Mesh")
    mesh.from_pydata(verts, [], [(0,1,2)])
    mesh.materials.append(material)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    add_obj(ob)
    return ob

def ico(name, loc, scale, material):
    # Build a small octahedral shrub without context-sensitive bpy.ops.
    x,y,z = loc
    sx,sy,sz = scale
    verts = [(x,y,z+sz),(x,y,z-sz),(x+sx,y,z),(x-sx,y,z),
             (x,y+sy,z),(x,y-sy,z)]
    faces = [(0,2,4),(0,4,3),(0,3,5),(0,5,2),
             (1,4,2),(1,3,4),(1,5,3),(1,2,5)]
    mesh = bpy.data.meshes.new(name+"_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    add_obj(ob)
    return ob

def cylinder(name, loc, radius, depth, material, vertices=12, rotate_y=0):
    verts, faces = [], []
    for z in (-depth/2, depth/2):
        for i in range(vertices):
            a = 2*math.pi*i/vertices
            verts.append((radius*math.cos(a), radius*math.sin(a), z))
    faces.extend([tuple(range(vertices-1,-1,-1)),
                  tuple(range(vertices,2*vertices))])
    for i in range(vertices):
        j = (i+1)%vertices
        faces.append((i,j,vertices+j,vertices+i))
    mesh = bpy.data.meshes.new(name+"_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    add_obj(ob)
    ob.location = loc
    ob.rotation_euler[1] = rotate_y
    return ob

# ============================================================
# 5. LAYOUT COORDINATES
# ============================================================

BANK_LENGTH = SLOTS_PER_ROW * SLOT_WIDTH
x0 = -BANK_LENGTH/2
x1 = BANK_LENGTH/2

# Two driving aisles form the long sides of a one-way circulation loop.
AISLE_Y = 10.5
lower_aisle_y = -AISLE_Y
upper_aisle_y = AISLE_Y

# Four parking rows, two facing each aisle.
ROW_CENTERS = [16.5, 4.5, -4.5, -16.5]
ROW_FACING = ["south", "north", "south", "north"]

side_x_left = x0 - SIDE_ROAD_WIDTH/2
side_x_right = x1 + SIDE_ROAD_WIDTH/2

x_min = side_x_left - SIDE_ROAD_WIDTH/2
x_max = side_x_right + SIDE_ROAD_WIDTH/2
y_min = -20.0
y_max = 20.0
z_ground = GROUND_THICKNESS/2
z_mark = GROUND_THICKNESS + LINE_HEIGHT/2 + 0.012
z_top = GROUND_THICKNESS + 0.02

# Overall asphalt pad.
box("Parking_Asphalt_Base_V24", ((x_min+x_max)/2,(y_min+y_max)/2,0),
    (x_max-x_min,y_max-y_min,GROUND_THICKNESS), ASPHALT, 0.12)

# ============================================================
# 6. ROAD NETWORK GEOMETRY
# ============================================================

# Upper and lower horizontal aisles.
box("Driving_Aisle_Upper", ((side_x_left+side_x_right)/2,upper_aisle_y,z_top),
    (side_x_right-side_x_left,AISLE_WIDTH,0.035), ASPHALT_PATCH, 0.08)
box("Driving_Aisle_Lower", ((side_x_left+side_x_right)/2,lower_aisle_y,z_top),
    (side_x_right-side_x_left,AISLE_WIDTH,0.035), ASPHALT_PATCH, 0.08)

# Left and right vertical connectors join the two aisles into a loop.
connector_len = upper_aisle_y-lower_aisle_y
for label, xx in (("West",side_x_left),("East",side_x_right)):
    box(f"Side_Connector_{label}", (xx,0,z_top),
        (SIDE_ROAD_WIDTH,connector_len+AISLE_WIDTH,0.04),
        ASPHALT_PATCH, 0.08)

# Separate access spurs from the lower edge to the loop.
box("Entry_Access_Road", (side_x_left,(y_min+lower_aisle_y)/2,z_top),
    (SIDE_ROAD_WIDTH,abs(y_min-lower_aisle_y),0.04), ASPHALT_PATCH, 0.08)
box("Exit_Access_Road", (side_x_right,(y_min+lower_aisle_y)/2,z_top),
    (SIDE_ROAD_WIDTH,abs(y_min-lower_aisle_y),0.04), ASPHALT_PATCH, 0.08)

# Edge guide lines around the aisles.
for yy, tag in ((upper_aisle_y,"Upper"),(lower_aisle_y,"Lower")):
    for sign in (-1,1):
        box(f"{tag}_Aisle_Edge_{sign}",
            ((side_x_left+side_x_right)/2,yy+sign*(AISLE_WIDTH/2-0.16),z_mark),
            (side_x_right-side_x_left-0.5,0.055,0.018),YELLOW)

# One-way arrows: lower aisle eastbound; upper aisle westbound.
arrow_positions = [x0-1.0 + i*6.0 for i in range(int(BANK_LENGTH/6)+1)]
for i, xx in enumerate(arrow_positions):
    box(f"Lower_Route_Shaft_{i}",(xx,lower_aisle_y,z_mark+0.012),
        (1.75,0.075,0.018),WHITE)
    arrow_triangle(f"Lower_Route_Arrow_{i}",(xx+1.05,lower_aisle_y),(1,0),
                   0.85,0.68,z_mark+0.025,WHITE)
    box(f"Upper_Route_Shaft_{i}",(xx,upper_aisle_y,z_mark+0.012),
        (1.75,0.075,0.018),YELLOW)
    arrow_triangle(f"Upper_Route_Arrow_{i}",(xx-1.05,upper_aisle_y),(-1,0),
                   0.85,0.68,z_mark+0.025,YELLOW)

# Vertical direction arrows on the side connectors.
for xx, direction, label in (
    (side_x_right,(0,1),"East_Northbound"),
    (side_x_left,(0,-1),"West_Southbound")
):
    for j, yy in enumerate([-4.0,4.0]):
        box(f"{label}_Shaft_{j}",(xx,yy,z_mark+0.012),(0.075,1.65,0.018),YELLOW)
        arrow_triangle(f"{label}_Arrow_{j}",
                       (xx,yy+(0.95 if direction[1]>0 else -0.95)),
                       direction,0.85,0.68,z_mark+0.025,YELLOW)

# Entry and exit labels / lane markings.
text_obj("ENTRY_Label","ENTRY",(side_x_left-1.1,y_min+1.0,z_mark+0.04),0.72,YELLOW)
text_obj("EXIT_Label","EXIT",(side_x_right-0.9,y_min+1.0,z_mark+0.04),0.72,YELLOW)
arrow_triangle("Entry_Arrow",(side_x_left,y_min+3.1),(0,1),1.2,0.9,z_mark+0.04,YELLOW)
arrow_triangle("Exit_Arrow",(side_x_right,y_min+3.1),(0,-1),1.2,0.9,z_mark+0.04,YELLOW)

# Stop bars at access points.
for label, xx in (("Entry",side_x_left),("Exit",side_x_right)):
    box(f"{label}_Stop_Bar",(xx,y_min+5.0,z_mark+0.01),(SIDE_ROAD_WIDTH-0.6,0.16,0.025),WHITE)

# ============================================================
# 7. PARKING BAYS AND SPECIAL SPACE TYPES
# ============================================================

slot_records = []
for row_idx, cy in enumerate(ROW_CENTERS, start=1):
    facing = ROW_FACING[row_idx-1]
    aisle_y = upper_aisle_y if row_idx in (1,2) else lower_aisle_y

    # Bay boundary lines.
    for i in range(SLOTS_PER_ROW+1):
        xx = x0+i*SLOT_WIDTH
        box(f"R{row_idx}_Divider_{i+1:02d}",
            (xx,cy,z_mark),(LINE_WIDTH,SLOT_DEPTH,LINE_HEIGHT),WHITE)

    # Rear boundary line.
    back_y = cy + (SLOT_DEPTH/2 if facing=="south" else -SLOT_DEPTH/2)
    box(f"R{row_idx}_Back_Line",(0,back_y,z_mark),
        (BANK_LENGTH,LINE_WIDTH,LINE_HEIGHT),WHITE)

    for s in range(SLOTS_PER_ROW):
        cx = x0+(s+0.5)*SLOT_WIDTH
        slot_id = f"R{row_idx:02d}_S{s+1:02d}"

        # Reserve first slot for accessible parking and next two for EV charging.
        if s < ACCESSIBLE_SPACES_PER_ROW:
            category = "accessible"
        elif s < ACCESSIBLE_SPACES_PER_ROW+EV_SPACES_PER_ROW:
            category = "EV"
        else:
            category = "standard"

        # Coloured head strip identifies special spaces.
        aisle_edge_y = cy - (SLOT_DEPTH/2 if facing=="south" else -SLOT_DEPTH/2)
        strip_mat = BLUE if category=="accessible" else GREEN if category=="EV" else None
        if strip_mat:
            box(f"{slot_id}_{category}_Marker",
                (cx,aisle_edge_y-(0.22 if facing=="south" else -0.22),z_mark+0.012),
                (SLOT_WIDTH-0.18,0.34,0.025),strip_mat)
            label = "P" if category=="accessible" else "EV"
            text_obj(f"{slot_id}_{category}_Text",label,
                     (cx-0.25,cy-0.18,z_mark+0.04),0.42,WHITE)

        # Slot access point on the aisle-facing boundary.
        access_y = aisle_edge_y + (0.65 if facing=="north" else -0.65)
        slot_records.append({
            "slot_id":slot_id,
            "row":row_idx,
            "slot":s+1,
            "category":category,
            "center_x_local":cx,
            "center_y_local":cy,
            "access_x_local":cx,
            "access_y_local":access_y,
            "facing":facing,
            "occupied":0
        })

# ============================================================
# 8. PEDESTRIAN CROSSINGS AND WALKWAYS
# ============================================================

if ADD_PEDESTRIAN_CROSSINGS:
    # Crosswalks at both ends of each aisle and near the central median.
    for yy, aisle_name in ((upper_aisle_y,"Upper"),(lower_aisle_y,"Lower")):
        for xx, side in ((side_x_left,"West"),(side_x_right,"East")):
            for k in range(5):
                box(f"Crosswalk_{aisle_name}_{side}_{k}",
                    (xx-1.0+k*0.5,yy,z_mark+0.02),
                    (0.22,AISLE_WIDTH-0.55,0.025),WHITE)

    # Pedestrian path along the outer north and south edges.
    for yy, name in ((19.0,"North"),(-19.0,"South")):
        box(f"Pedestrian_Walkway_{name}",(0,yy,z_top+0.02),
            (BANK_LENGTH+2.0,0.85,0.045),CONCRETE,0.04)
        for k in range(SLOTS_PER_ROW):
            xx=x0+(k+0.5)*SLOT_WIDTH
            box(f"Walkway_Dash_{name}_{k}",(xx,yy,z_mark+0.04),
                (0.06,0.55,0.018),WHITE)

if ADD_SPEED_BUMPS:
    for xx, label in ((side_x_left,"Entry"),(side_x_right,"Exit")):
        for k in range(3):
            box(f"Speed_Bump_{label}_{k}",
                (xx-1.0+k,lower_aisle_y-4.3,z_mark+0.025),
                (0.55,0.28,0.07),YELLOW,0.035)

# ============================================================
# 9. LANDSCAPED ISLANDS
# ============================================================

if ADD_LANDSCAPING:
    # Central planted island between the two circulation aisles.
    island_y = 0.0
    island_len = BANK_LENGTH-2.0
    box("Central_Landscape_Soil",(0,island_y,z_top+0.02),
        (island_len,2.2,0.12),SOIL,0.12)
    box("Central_Landscape_Grass",(0,island_y,z_top+0.09),
        (island_len-0.25,1.85,0.06),GRASS,0.10)
    for i in range(max(4,int(island_len/3.0))):
        xx=-island_len/2+1.5+i*(island_len-3.0)/max(1,(max(4,int(island_len/3.0))-1))
        ico(f"Central_Shrub_{i}",(xx,island_y,z_top+0.34),(0.42,0.38,0.30),SHRUB)


# ============================================================
# 10. PARKED VEHICLE PROXIES
# ============================================================

if CREATE_CARS:
    random.seed(RANDOM_SEED)
    eligible = [i for i,r in enumerate(slot_records) if r["category"]=="standard"]
    random.shuffle(eligible)
    occupied = set(eligible[:round(len(eligible)*OCCUPANCY_RATE)])

    for idx, rec in enumerate(slot_records):
        if idx not in occupied:
            continue
        rec["occupied"] = 1
        cx,cy=rec["center_x_local"],rec["center_y_local"]
        cw=min(CAR_WIDTH,SLOT_WIDTH-0.32)
        cl=min(CAR_LENGTH,SLOT_DEPTH-0.40)
        body_z=GROUND_THICKNESS+CAR_HEIGHT*0.24
        body_mat=CAR_MATS[idx%len(CAR_MATS)]

        box(f"Car_{rec['slot_id']}_Body",(cx,cy,body_z),
            (cw,cl,CAR_HEIGHT*0.48),body_mat,0.15)
        box(f"Car_{rec['slot_id']}_Cabin",(cx,cy-0.10,body_z+CAR_HEIGHT*0.50),
            (cw*0.78,cl*0.48,CAR_HEIGHT*0.38),GLASS,0.12)

        wheel_z=GROUND_THICKNESS+0.26
        for side in (-1,1):
            for end in (-1,1):
                cylinder(f"Car_{rec['slot_id']}_Wheel_{side}_{end}",
                         (cx+side*(cw/2-0.02),cy+end*(cl*0.30),wheel_z),
                         0.26,0.15,TIRE,12,math.pi/2)

# ============================================================
# 11. ROUTE GRAPH FOR DIJKSTRA / A*
# ============================================================

nodes = []
edges = []
node_lookup = {}

def world_xy(x,y):
    return (ORIGIN_X+PARKING_SCALE*x, ORIGIN_Y+PARKING_SCALE*y)

def add_node(node_id, x, y, node_type, slot_id=""):
    wx,wy=world_xy(x,y)
    rec={
        "node_id":node_id,
        "x_local":round(x,4),
        "y_local":round(y,4),
        "world_x":round(wx,4),
        "world_y":round(wy,4),
        "world_z":round(ORIGIN_Z,4),
        "node_type":node_type,
        "slot_id":slot_id
    }
    nodes.append(rec)
    node_lookup[node_id]=(x,y)
    return node_id

def add_edge(edge_id, a, b, direction="both", edge_type="road", slot_id=""):
    ax,ay=node_lookup[a]
    bx,by=node_lookup[b]
    # Edge weights use Blender scene/world units after global scaling.
    length=math.hypot((bx-ax)*PARKING_SCALE,(by-ay)*PARKING_SCALE)
    if direction in ("both","forward"):
        edges.append({
            "edge_id":edge_id+"_F","from_node":a,"to_node":b,
            "weight":round(length,5),"direction":"forward",
            "edge_type":edge_type,"slot_id":slot_id
        })
    if direction in ("both","reverse"):
        edges.append({
            "edge_id":edge_id+"_R","from_node":b,"to_node":a,
            "weight":round(length,5),"direction":"reverse",
            "edge_type":edge_type,"slot_id":slot_id
        })

def make_path_nodes(prefix, points, direction):
    ids=[]
    for i,(x,y) in enumerate(points):
        ids.append(add_node(f"{prefix}_{i:03d}",x,y,"intersection" if i in (0,len(points)-1) else "lane"))
    for i in range(len(ids)-1):
        add_edge(f"{prefix}_E{i:03d}",ids[i],ids[i+1],direction,"driving_lane")
    return ids

# Centerline sampled along the two horizontal aisles.
def sample_x(a,b,spacing):
    n=max(1,math.ceil(abs(b-a)/spacing))
    return [a+(b-a)*i/n for i in range(n+1)]

xs=sample_x(side_x_left,side_x_right,CENTERLINE_NODE_SPACING)

# Lower aisle flows eastbound.
lower_points=[(x,lower_aisle_y) for x in xs]
lower_ids=make_path_nodes("LOWER_AISLE",lower_points,"forward")

# Upper aisle flows westbound: points are authored right-to-left.
upper_points=[(x,upper_aisle_y) for x in reversed(xs)]
upper_ids=make_path_nodes("UPPER_AISLE",upper_points,"forward")

# Side connectors close the one-way loop.
west_points=[(side_x_left,y) for y in sample_x(lower_aisle_y,upper_aisle_y,CENTERLINE_NODE_SPACING)]
west_ids=make_path_nodes("WEST_CONNECTOR",west_points,"reverse")
east_points=[(side_x_right,y) for y in sample_x(lower_aisle_y,upper_aisle_y,CENTERLINE_NODE_SPACING)]
east_ids=make_path_nodes("EAST_CONNECTOR",east_points,"forward")

# Join the aisle endpoints to the side connector endpoints.
# Lower aisle eastbound: west -> east. Upper aisle westbound: east -> west.
add_edge("JOIN_LOWER_WEST",west_ids[0],lower_ids[0],"forward","junction")
add_edge("JOIN_LOWER_EAST",lower_ids[-1],east_ids[0],"forward","junction")
add_edge("JOIN_UPPER_EAST",east_ids[-1],upper_ids[0],"forward","junction")
add_edge("JOIN_UPPER_WEST",upper_ids[-1],west_ids[-1],"forward","junction")

# Entry spur joins the lower-left loop node; exit spur branches from lower-right.
entry_node=add_node("ENTRY",side_x_left,y_min+1.0,"entry")
exit_node=add_node("EXIT",side_x_right,y_min+1.0,"exit")
add_edge("ENTRY_TO_LOOP",entry_node,lower_ids[0],"forward","entry")
add_edge("LOOP_TO_EXIT",lower_ids[-1],exit_node,"forward","exit")

# Parking access connectors: aisle node -> slot access -> slot destination.
# Slot can also return to the aisle via the same connector.
def nearest_node_id(ids,x,y):
    return min(ids,key=lambda nid:(node_lookup[nid][0]-x)**2+(node_lookup[nid][1]-y)**2)

for rec in slot_records:
    row=rec["row"]
    aisle_ids=upper_ids if row in (1,2) else lower_ids
    aisle_node=nearest_node_id(aisle_ids,rec["access_x_local"],
                               upper_aisle_y if row in (1,2) else lower_aisle_y)
    access_id=add_node("ACCESS_"+rec["slot_id"],
                       rec["access_x_local"],rec["access_y_local"],
                       "parking_access",rec["slot_id"])
    target_id=add_node("SLOT_"+rec["slot_id"],
                       rec["center_x_local"],rec["center_y_local"],
                       "parking_slot",rec["slot_id"])
    # Both directions on the short parking-bay connector.
    add_edge("AISLE_TO_ACCESS_"+rec["slot_id"],aisle_node,access_id,
             "both","parking_connector",rec["slot_id"])
    add_edge("ACCESS_TO_SLOT_"+rec["slot_id"],access_id,target_id,
             "both","parking_connector",rec["slot_id"])
    rec["access_node_id"]=access_id
    rec["target_node_id"]=target_id

# ============================================================
# 12. EXPORT CSV FILES
# ============================================================

for rec in slot_records:
    cx,cy=world_xy(rec["center_x_local"],rec["center_y_local"])
    ax,ay=world_xy(rec["access_x_local"],rec["access_y_local"])
    rec["world_x"],rec["world_y"]=round(cx,4),round(cy,4)
    rec["access_world_x"],rec["access_world_y"]=round(ax,4),round(ay,4)
    rec["world_width"]=round(SLOT_WIDTH*PARKING_SCALE,4)
    rec["world_depth"]=round(SLOT_DEPTH*PARKING_SCALE,4)

out_dir=bpy.path.abspath("//")
def write_csv(filename, records, fields):
    path=os.path.join(out_dir,filename)
    with open(path,"w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return path

slot_path=write_csv(SLOT_CSV,slot_records,[
    "slot_id","row","slot","category","center_x_local","center_y_local",
    "access_x_local","access_y_local","facing","world_x","world_y",
    "access_world_x","access_world_y","world_width","world_depth",
    "occupied","access_node_id","target_node_id"
])
node_path=write_csv(NODE_CSV,nodes,[
    "node_id","x_local","y_local","world_x","world_y","world_z",
    "node_type","slot_id"
])
edge_path=write_csv(EDGE_CSV,edges,[
    "edge_id","from_node","to_node","weight","direction","edge_type","slot_id"
])

# ============================================================
# 13. HIDE OLD GENERATED PARKING VERSIONS
# ============================================================

for old_name in (
    "Generated_Parking",
    "Generated_Parking_V3",
    "Generated_Parking_V2",
    "Generated_Parking_V2_3",
    "Python_Parking_Lot",
):
    old_col=bpy.data.collections.get(old_name)
    if old_col and old_col != col:
        old_col.hide_viewport=True
        old_col.hide_render=True

# Reduce viewport clutter from parent relationship lines.
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.overlay.show_relationship_lines=False

# Select the single controller.
bpy.ops.object.select_all(action='DESELECT')
controller.select_set(True)
bpy.context.view_layer.objects.active=controller

# ============================================================
# 14. SUMMARY
# ============================================================

print("======================================================")
print("PARKING LOT GENERATOR v2.4 COMPLETE")
print(f"Collection: {COLLECTION_NAME}")
print(f"Controller: {CONTROLLER_NAME}")
print(f"Parking spaces: {len(slot_records)}")
print(f"Occupied spaces: {sum(r['occupied'] for r in slot_records)}")
print(f"Accessible spaces: {sum(r['category']=='accessible' for r in slot_records)}")
print(f"EV spaces: {sum(r['category']=='EV' for r in slot_records)}")
print(f"Route graph nodes: {len(nodes)}")
print(f"Route graph directed edges: {len(edges)}")
print(f"Scale: {PARKING_SCALE}")
print(f"Origin: ({ORIGIN_X}, {ORIGIN_Y}, {ORIGIN_Z})")
print("CSV outputs:")
print(slot_path)
print(node_path)
print(edge_path)
print("Dijkstra: use ENTRY as source and SLOT_Rxx_Sxx as destination.")
print("======================================================")
