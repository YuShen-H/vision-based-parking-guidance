# Blender 5.3.0 procedural parking lot generator
# Keep building; hide legacy parking/roads/vegetation/cars; create a new
# two-row parking lot and export parking_slots_ground_truth.csv.
#
# Run in Blender: Scripting workspace > open this file > Run Script (Alt/Option+P).

import bpy, csv, os, random
from mathutils import Vector

# ---------------- USER SETTINGS ----------------
SLOTS_PER_ROW = 4
NUM_ROWS = 2
SLOT_WIDTH = 2.50       # meters
SLOT_DEPTH = 5.00       # meters
AISLE_WIDTH = 6.00      # meters
OCCUPANCY_RATE = 0.35
RANDOM_SEED = 21

BUILDING_NAME_KEY = "innovatehubbuilding"
BUILDING_FRONT_GAP = 1.50
FLOWER_BED_WIDTH = 0.80
FLOWER_BED_MARGIN = 0.25
GROUND_THICKNESS = 0.12
LINE_WIDTH = 0.045
CREATE_SIMPLE_CARS = True
HIDE_LEGACY_PARKING = True
GENERATED_COLLECTION_NAME = "Generated_Parking"
CONTROLLER_NAME = "Generated_Parking_Controller"

CAR_WIDTH, CAR_LENGTH, CAR_HEIGHT = 1.80, 4.30, 1.45

# ---------------- HELPERS ----------------
def log(s):
    print("[Parking Generator]", s)

def material(name, color, roughness=0.85):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = roughness
    return m

def box(name, loc, dims, mat, col, bevel=0):
    x, y, z = (d / 2 for d in dims)
    verts = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
             (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    faces = [(0,1,2,3),(4,7,6,5),(0,4,5,1),
             (1,5,6,2),(2,6,7,3),(4,0,3,7)]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.location = loc
    if bevel:
        mod = obj.modifiers.new("Soft_Edges", "BEVEL")
        mod.width, mod.segments = bevel, 2
        obj.modifiers.new("Weighted_Normals", "WEIGHTED_NORMAL")
    return obj

def bounds(mesh_objects):
    pts = [obj.matrix_world @ Vector(c)
           for obj in mesh_objects if obj.type == 'MESH'
           for c in obj.bound_box]
    if not pts:
        return None
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))

def building_bounds():
    meshes = [o for o in bpy.context.scene.objects
              if o.type == 'MESH' and BUILDING_NAME_KEY in o.name.lower()]
    b = bounds(meshes)
    if b is None:
        raise RuntimeError("Building meshes not found. Check BUILDING_NAME_KEY.")
    return b

def fresh_collection(name):
    old = bpy.data.collections.get(name)
    if old:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for child in list(old.children):
            old.children.unlink(child)
        for parent in list(bpy.data.collections):
            if old.name in parent.children:
                parent.children.unlink(old)
        bpy.data.collections.remove(old)
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col

def hide_old():
    if not HIDE_LEGACY_PARKING:
        return
    keys = ("parkinglot", "parking_lot", "pave", "vegetation", "car_", "car.", "cars")
    hidden = []
    for obj in bpy.context.scene.objects:
        if any(k in obj.name.lower() for k in keys):
            if any(c.name == GENERATED_COLLECTION_NAME for c in obj.users_collection):
                continue
            obj.hide_set(True)
            obj.hide_render = True
            hidden.append(obj.name)
    log("Hidden legacy objects: %d" % len(hidden))

# ---------------- VALIDATE / FIND BUILDING ----------------
if NUM_ROWS != 2:
    raise ValueError("NUM_ROWS must be 2 for this layout.")
if SLOTS_PER_ROW < 1 or SLOT_WIDTH <= 0 or SLOT_DEPTH <= 0 or AISLE_WIDTH <= 0:
    raise ValueError("Slot count and dimensions must be positive.")
if not 0 <= OCCUPANCY_RATE <= 1:
    raise ValueError("OCCUPANCY_RATE must be between 0 and 1.")

bmin, bmax = building_bounds()
building_width = bmax.x - bmin.x
building_depth = bmax.y - bmin.y
center_x = (bmin.x + bmax.x) / 2
lot_width = SLOTS_PER_ROW * SLOT_WIDTH
lot_depth = 2 * SLOT_DEPTH + AISLE_WIDTH
lot_max_y = bmin.y - BUILDING_FRONT_GAP
lot_min_y = lot_max_y - lot_depth
center_y = (lot_min_y + lot_max_y) / 2
min_x, max_x = center_x - lot_width / 2, center_x + lot_width / 2
base_z = bmin.z - 0.02

log("Building bounds: MIN=%s MAX=%s" % (tuple(round(v,3) for v in bmin),
                                        tuple(round(v,3) for v in bmax)))
log("Building width %.2fm; generated lot %.2fm x %.2fm" %
    (building_width, lot_width, lot_depth))
if lot_width > building_width * 2:
    log("WARNING: Lot is >2x building width. 12 spaces x 2.5m = 30m.")
    log("Reduce SLOTS_PER_ROW if that is not the intended physical scale.")

# ---------------- MATERIALS / COLLECTION ----------------
asphalt = material("Parking_Asphalt", (0.105,0.12,0.14))
white = material("Parking_White_Marking", (0.92,0.92,0.86))
soil = material("Flower_Bed_Soil", (0.20,0.12,0.07))
green = material("Flower_Bed_Green", (0.12,0.28,0.10))
glass = material("Car_Glass", (0.045,0.10,0.14), 0.3)
car_mats = [material("Car_Blue",(0.035,0.16,0.32)),
            material("Car_White",(0.78,0.80,0.82)),
            material("Car_Red",(0.45,0.045,0.035)),
            material("Car_Dark",(0.035,0.045,0.055)),
            material("Car_Silver",(0.42,0.46,0.49))]

col = fresh_collection(GENERATED_COLLECTION_NAME)
hide_old()

# ---------------- PARKING BASE ----------------
box("Parking_Asphalt_Base", (center_x,center_y,base_z-0.06),
    (lot_width,lot_depth,GROUND_THICKNESS), asphalt,col,0.04)

row_y_values = (center_y-(AISLE_WIDTH/2+SLOT_DEPTH/2),
                center_y+(AISLE_WIDTH/2+SLOT_DEPTH/2))
line_z = base_z + 0.012

# Slot dividers and row-end lines.
for r, row_y in enumerate(row_y_values, 1):
    for i in range(SLOTS_PER_ROW+1):
        x = min_x + i*SLOT_WIDTH
        box("Parking_Line_R%d_%02d"%(r,i),(x,row_y,line_z),
            (LINE_WIDTH,SLOT_DEPTH,0.012),white,col)
    for y in (row_y-SLOT_DEPTH/2,row_y+SLOT_DEPTH/2):
        box("Parking_Row_End_R%d_%02d"%(r,0 if y<row_y else 1),
            (center_x,y,line_z),(lot_width,LINE_WIDTH,0.012),white,col)

# Aisle boundary markings.
for y in (center_y-AISLE_WIDTH/2,center_y+AISLE_WIDTH/2):
    box("Aisle_Boundary_%0.2f"%y,(center_x,y,line_z),
        (lot_width,LINE_WIDTH,0.012),white,col)

# ---------------- FLOWER BEDS BOTH SIDES ----------------
bed_offset = lot_width/2 + FLOWER_BED_MARGIN + FLOWER_BED_WIDTH/2
for side, sign in (("Left",-1),("Right",1)):
    bx = center_x + sign*bed_offset
    box("Flower_Bed_"+side,(bx,center_y,base_z+0.06),
        (FLOWER_BED_WIDTH,lot_depth,0.12),soil,col,0.04)
    box("Flower_Bed_Green_"+side,(bx,center_y,base_z+0.135),
        (FLOWER_BED_WIDTH*0.92,lot_depth*0.96,0.025),green,col,0.03)

# ---------------- CARS + GROUND TRUTH ----------------
def create_car(slot_id, x, y, z):
    root = bpy.data.objects.new("Car_"+slot_id,None)
    col.objects.link(root)
    root.location = (x,y,z)
    body = box("CarBody_"+slot_id,(x,y,z+CAR_HEIGHT*0.36),
               (CAR_WIDTH,CAR_LENGTH,CAR_HEIGHT*0.48),
               random.choice(car_mats),col,0.16)
    cabin = box("CarCabin_"+slot_id,(x,y,z+CAR_HEIGHT*0.70),
                (CAR_WIDTH*0.78,CAR_LENGTH*0.48,CAR_HEIGHT*0.42),
                glass,col,0.13)
    for child in (body,cabin):
        child.parent = root
        child.matrix_parent_inverse = root.matrix_world.inverted()

random.seed(RANDOM_SEED)
records, occupied_count = [], 0
for r, row_y in enumerate(row_y_values,1):
    for i in range(SLOTS_PER_ROW):
        slot_id = "R%d_S%02d"%(r,i+1)
        sx = min_x + (i+0.5)*SLOT_WIDTH
        occupied = random.random() < OCCUPANCY_RATE
        if occupied:
            occupied_count += 1
            if CREATE_SIMPLE_CARS:
                create_car(slot_id,sx,row_y,base_z-0.174)
        records.append({
            "slot_id":slot_id,"row":r,"index":i+1,
            "center_x":round(sx,4),"center_y":round(row_y,4),
            "center_z":round(base_z,4),
            "width":SLOT_WIDTH,"depth":SLOT_DEPTH,
            "occupied":int(occupied)
        })

# ---------------- CONTROLLER METADATA ----------------
controller = bpy.data.objects.new(CONTROLLER_NAME,None)
col.objects.link(controller)
controller.empty_display_type = 'CUBE'
controller.empty_display_size = 0.5
controller.location = (center_x,center_y,base_z)
for key,value in {
    "slots_per_row":SLOTS_PER_ROW,"num_rows":NUM_ROWS,
    "total_slots":NUM_ROWS*SLOTS_PER_ROW,
    "slot_width_m":SLOT_WIDTH,"slot_depth_m":SLOT_DEPTH,
    "aisle_width_m":AISLE_WIDTH,"lot_width_m":lot_width,
    "lot_depth_m":lot_depth,"building_width_m":building_width,
    "building_depth_m":building_depth,"occupancy_rate":OCCUPANCY_RATE
}.items():
    controller[key] = value

# ---------------- CSV EXPORT ----------------
out_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else os.path.expanduser("~/Desktop")
os.makedirs(out_dir,exist_ok=True)
csv_path = os.path.join(out_dir,"parking_slots_ground_truth.csv")
fields = ["slot_id","row","index","center_x","center_y","center_z","width","depth","occupied"]
with open(csv_path,"w",newline="",encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

# ---------------- FINISH ----------------
bpy.ops.object.select_all(action='DESELECT')
controller.select_set(True)
bpy.context.view_layer.objects.active = controller
bpy.context.scene.cursor.location = (center_x,center_y,base_z)

log("========== COMPLETE ==========")
log("Rows: %d | spaces per row: %d | total: %d" %
    (NUM_ROWS,SLOTS_PER_ROW,len(records)))
log("Occupied: %d | lot size: %.2f x %.2f m" %
    (occupied_count,lot_width,lot_depth))
log("CSV: "+csv_path)

if bpy.data.filepath:
    bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
    log("Saved current .blend file.")
else:
    log("Save the .blend manually with File > Save As.")
