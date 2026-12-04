"""Repair the lower right seam using an empty RGB plate and one complete source per bay."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes

from run_edge_view_selection import EXPERIMENT, WORK
from run_sena_bev import project


@dataclass(frozen=True)
class Camera:
    pixels: np.ndarray
    foreground: np.ndarray
    homography: np.ndarray
    center: np.ndarray


@dataclass
class Patch:
    camera: str
    score: float
    rgb: np.ndarray
    silhouette: np.ndarray
    center: tuple
    bounds: tuple
    area: int
    margin: float
    fraction: float


def foreground(rgb, empty):
    difference = np.abs(rgb.astype(np.int16)-empty.astype(np.int16))
    strong = (difference.max(axis=2) >= 28) & (difference.mean(axis=2) >= 17)
    weak = (difference.max(axis=2) >= 16) & (difference.mean(axis=2) >= 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    strong = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    weak = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak)
    accepted = np.bincount(labels[strong], minlength=n) >= 9
    accepted &= stats[:, cv2.CC_STAT_AREA] >= 35
    accepted[0] = False
    return accepted[labels].astype(np.uint8)


def make_camera(rgb, empty, model, shape):
    center = (np.array(shape[::-1])-1)/2
    ground = np.array([[.01, 0., -.01*center[0]], [0., -.01, .01*center[1]], [0.,0.,1.]])
    h = model.matrix @ np.column_stack((model.rotation[:, :2], model.offset)) @ ground
    return Camera(rgb, foreground(rgb, empty), h, model.center[:2]*[100, -100]+center)


def reproject(camera, grid, fraction):
    plane = grid + (grid-camera.center)*fraction
    coords = project(plane, camera.homography).astype(np.float32)
    x, y = np.moveaxis(coords, -1, 0)
    h, w = camera.pixels.shape[:2]
    margin = np.minimum.reduce((x, y, w-1-x, h-1-y))
    z = plane @ camera.homography[2,:2]+camera.homography[2,2]
    quality = abs(np.linalg.det(camera.homography))/np.maximum(z,.01)**3
    quality *= np.clip(margin/18, 0, 1)*(z>0)
    return coords, margin, quality


def grid_at(box):
    x0, y0, x1, y1 = box
    y, x = np.mgrid[y0:y1, x0:x1]
    return np.stack((x,y), axis=-1).astype(np.float32)


def clean_row(cameras, empty, grid, initial, anchor_name):
    plate = initial.copy()
    strongest = np.zeros(grid.shape[:2], dtype=np.float32)
    for tag, cam in cameras.items():
        coords, _, quality = reproject(cam, grid, 0.)
        take = quality > strongest
        pixels = cv2.remap(empty[tag], coords, None, cv2.INTER_LINEAR)
        plate[take] = pixels[take]
        strongest[take] = quality[take]
    # Use one continuous exposure wherever it covers the priority row.
    coords, margin, quality = reproject(cameras[anchor_name], grid, 0.)
    continuous = (quality > 0) & (margin >= 2)
    pixels = cv2.remap(empty[anchor_name], coords, None, cv2.INTER_LINEAR)
    plate[continuous] = pixels[continuous]
    return plate, strongest > 0


def visible_groups(name, cam, view_region, grid, fraction):
    coords, margin, quality = reproject(cam, grid, fraction)
    valid = (margin >= 1) & (quality > 0)
    raw = cv2.remap(cam.foreground, coords, None, cv2.INTER_NEAREST) > 0
    mask = cv2.morphologyEx((raw & valid).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3,3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    rgb = cv2.remap(cam.pixels, coords, None, cv2.INTER_LINEAR)
    for idx in range(1,count):
        x,y,width,height,area = map(int,stats[idx])
        if not (16 <= width <= 240 and 40 <= height <= 170 and area >= 450
                and area/(width*height) >= .42):
            continue
        cx,cy = centers[idx]+np.array(view_region[:2])
        crop = np.s_[y:y+height,x:x+width]
        shape = labels[crop] == idx
        edge = float(np.percentile(margin[crop][shape],10))
        if edge < 4:
            continue
        q = float(np.median(quality[crop][shape]))
        clipped = float(np.mean(margin[crop][shape] <= 4))
        score = .031*min(edge,85.) + 2*min(np.log1p(q),1.7) - 12*min(clipped/.10,1.) - .39*height
        yield Patch(name,float(score),rgb[crop].copy(),binary_fill_holes(shape)&valid[crop],
                    (float(cx),float(cy)),(x+view_region[0],y+view_region[1],width,height),area,edge,fraction)


def choose_groups(cameras, view_region, bays, anchor_name):
    grid = grid_at(view_region)
    # The opposite end camera is close to perpendicular to the row.
    # Use its horizontal footprint for placement, then compare RGB donors.
    anchors = list(visible_groups(anchor_name,cameras[anchor_name],view_region,grid,.040))
    alternatives = [p for name,cam in cameras.items() for height in (.035,.043,.051)
                    for p in visible_groups(name,cam,view_region,grid,height)]
    reserved = set()
    result = []
    top,bottom = bays[0][1],bays[0][3]
    ymin,ymax = (top-19,bottom-10) if anchor_name == 'Rear' else (top+10,bottom+19)
    for anchor in sorted(anchors,key=lambda patch:-patch.area):
        if not (bays[0][0]-5 <= anchor.center[0] <= bays[-1][2]+2 and ymin <= anchor.center[1] <= ymax):
            continue
        length = max(1, min(len(bays), round(anchor.bounds[2]/42)))
        starts = [i for i in range(len(bays)-length+1)
                  if not any(index in reserved for index in range(i,i+length))]
        if not starts:
            continue
        start = min(starts,key=lambda i:abs(anchor.center[0]-(bays[i][0]+bays[i+length-1][2])/2))
        claimed = bays[start:start+length]
        bounds = (claimed[0][0], claimed[0][1], claimed[-1][2], claimed[-1][3])
        if abs(anchor.center[0]-(bounds[0]+bounds[2])/2) > 18:
            continue
        options = []
        width_ratio = 1.85 if length == 1 else 1.48
        for patch in alternatives:
            if (patch.bounds[2] < .60*anchor.bounds[2] or patch.bounds[2] > width_ratio*anchor.bounds[2]
                    or patch.area < .53*anchor.area or patch.area > 1.48*anchor.area
                    or abs(patch.center[0]-anchor.center[0]) > 31 or abs(patch.center[1]-anchor.center[1]) > 36):
                continue
            score = (patch.score - .11*abs(patch.center[0]-anchor.center[0])
                     - .08*abs(patch.center[1]-anchor.center[1]) - .025*abs(patch.bounds[2]-anchor.bounds[2]))
            options.append((score,patch))
        donor = max(options,key=lambda pair:pair[0],default=(anchor.score,anchor))[1]
        result.append((bounds, donor, claimed))
        reserved.update(range(start,start+length))
    return result, reserved


def shape_warp(donor):
    height,width = donor.silhouette.shape
    rows = []
    for y in range(round(.23*height),round(.77*height)):
        x = np.flatnonzero(donor.silhouette[y])
        if len(x) >= .5*width:
            rows.append((y,(x[0]+x[-1])/2))
    shear = 0.
    if len(rows) >= 12:
        ys, xs = np.asarray(rows).T
        shear = float(np.clip(np.polyfit(ys,xs,1)[0],-.40,.40))
    pad = int(np.ceil(abs(shear)*height/2))+1
    xy = np.array([[1,-shear,pad+shear*(height-1)/2], [0,1,0]])
    shape = (width+2*pad,height)
    image = cv2.warpAffine(donor.rgb,xy,shape,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    silhouette = cv2.warpAffine(donor.silhouette.astype(np.uint8),xy,shape,flags=cv2.INTER_NEAREST)>0
    x,y,w,h = cv2.boundingRect(silhouette.astype(np.uint8))
    if min(w,h) < 2:
        return donor.rgb, donor.silhouette, 0.
    return image[y:y+h,x:x+w], silhouette[y:y+h,x:x+w], shear


def paste(result, donor, bay, origin):
    l,t,r,b = bay
    contents, silhouette, shear = shape_warp(donor)
    h,w = silhouette.shape
    max_w, max_h = r-l-10, b-t-11
    # The far camera lengthens the whole vehicle group along the viewing
    # direction. Compress only as much as the known bay dimensions require.
    scale = (min(1.,max_w/w),min(1.,max_h/h))
    new_size = (round(w*scale[0]),round(h*scale[1]))
    if min(new_size) < 2:
        raise ValueError('Invalid car patch size')
    blue, green, red = np.moveaxis(contents.astype(np.int16),-1,0)
    color_anchor = silhouette & (blue-red >= 22) & (green-red >= 8) & (red <= 103) & (blue <= 166)
    anchors,_ = np.where(color_anchor)
    ys, xs = np.mgrid[:new_size[1],:new_size[0]].astype(np.float32)
    old_center = (h-1)/2
    if len(anchors) > .08*silhouette.sum():
        old_center = float(np.clip(np.median(anchors),.30*(h-1),.70*(h-1)))
    coords_x = xs*(w-1)/max(1,new_size[0]-1)
    coords_y = np.interp(ys, [0,(new_size[1]-1)/2,new_size[1]-1], [0,old_center,h-1]).astype(np.float32)
    rgb = cv2.remap(contents,coords_x,coords_y,cv2.INTER_LINEAR)
    mask = cv2.remap(silhouette.astype(np.uint8),coords_x,coords_y,cv2.INTER_NEAREST)>0
    # Fit one observed silhouette inside the painted boundaries. Keep a small
    # amount of its observed off-center parking position where there is room.
    target_cx = (l+r-1)/2 + .30*(donor.center[0]-(l+r-1)/2)
    target_cy = (t+b-1)/2 + .30*(donor.center[1]-(t+b-1)/2)
    x = int(np.clip(round(target_cx-(new_size[0]-1)/2), l+5, r-5-new_size[0]))
    y = int(np.clip(round(target_cy-(new_size[1]-1)/2), t+5, b-5-new_size[1]))
    col,row = x-origin[0], y-origin[1]
    destination = result[row:row+new_size[1],col:col+new_size[0]]
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1,1:-1]
    alpha = np.minimum(distance[mask,None]/1.35,1.)
    destination[mask] = np.rint(rgb[mask]*alpha + destination[mask]*(1-alpha)).astype(np.uint8)
    return {'camera':donor.camera, 'raw_image_margin_px':donor.margin, 'visible_pixels':donor.area,
            'fraction':donor.fraction, 'resize_scale_xy':list(scale), 'bounds':[x,y,x+new_size[0],y+new_size[1]],
            'source_center':list(donor.center), 'score':donor.score,
            'horizontal_shear_corrected':shear, 'longitudinal_anchor_y':old_center}


def anchor_has_evidence(camera, bounds):
    grid = grid_at(bounds)
    points, margin, quality = reproject(camera,grid,.040)
    valid = (margin>=2) & (quality>0)
    if valid.mean() < .90:
        return True
    foreground = cv2.remap(camera.foreground,points,None,cv2.INTER_NEAREST)>0
    # Sparse colour in a well-observed bay is usually an adjacent stretched
    # silhouette. Do not copy that old fragment over the clean parking plate.
    h,w = valid.shape
    core = np.s_[h//4:3*h//4,w//4:3*w//4]
    return bool((foreground[core] & valid[core]).mean() >= .45)


def evaluate(reference, variants, bays, appearance, segment, paint):
    ref = segment(reference, paint)
    h,w = reference.shape[:2]
    valid = np.zeros((h,w), dtype=bool)
    for l,t,r,b in bays:
        valid[t+5:b-5,l+5:r-5] = True
    roof = (ref.roof > 0) & valid
    shell = (ref.parts > 0) & ~(ref.roof > 0)[...,None] & valid[...,None]
    metrics = {}
    for label, rgb in variants.items():
        rr, pp = appearance(rgb)
        denominator = int(np.count_nonzero(shell))
        metrics[label] = {'roof_hits': int((roof & rr).sum()), 'roof_reference_pixels':int(roof.sum()),
                          'body_hits':int((shell & pp).sum()), 'body_reference_pixels':denominator,
                          'empty_bays_with_vehicle_like_area':0, 'cars_with_reference_at_both_ends':0,
                          'cars_with_both_ends':0}
        for l,t,r,b in bays:
            part = np.s_[t+5:b-5,l+5:r-5]
            y,_ = np.nonzero(roof[part])
            if len(y) < 100:
                if np.count_nonzero((rr | pp.any(axis=2))[part]) >= 120:
                    metrics[label]['empty_bays_with_vehicle_like_area'] += 1
                continue
            line = np.arange(b-t-10)[:,None,None]
            ends = (shell[part] & (line<np.percentile(y,10)), shell[part] & (line>np.percentile(y,90)))
            if all(side.sum() >= 75 for side in ends):
                metrics[label]['cars_with_reference_at_both_ends'] += 1
                if all((side & pp[part]).sum() >= .35*side.sum() for side in ends):
                    metrics[label]['cars_with_both_ends'] += 1
    return metrics


def preview(path, images, region):
    x0,y0,x1,y1 = region
    panel = Image.new('RGB',(1460,540),'#f0f5f9')
    draw = ImageDraw.Draw(panel)
    font = 'C:/Windows/Fonts/msjhbd.ttc'
    title, caption = ImageFont.truetype(font,29), ImageFont.truetype(font,21)
    ink = '#18344b'
    draw.text((23,18),'Scene 3　截圖區域的整台車融合',font=title,fill=ink)
    for i,(label,rgb) in enumerate(images):
        top = 69+i*151
        draw.text((23,top+51),label,font=caption,fill=ink)
        crop = Image.fromarray(cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_BGR2RGB))
        crop = crop.resize((round(crop.width*1.15),round(crop.height*1.08)),Image.Resampling.LANCZOS)
        panel.paste(crop,(255,top))
    panel = panel.crop((0,0,740,540))
    panel.save(path,optimize=True)


def preview_all(path, built):
    panel = Image.new('RGB',(1730,930),'#f0f5f9')
    draw = ImageDraw.Draw(panel)
    font = 'C:/Windows/Fonts/msjhbd.ttc'
    title, label = ImageFont.truetype(font,30),ImageFont.truetype(font,20)
    color = '#18344b'
    draw.text((22,19),'Scene 1–5　同視角整車融合測試',font=title,fill=color)
    for i,(base,result,_,_) in enumerate(built):
        x = 192+i*299
        draw.text((x,76),f'Scene {i+1}',font=label,fill=color)
        for j,img in enumerate((base,result)):
            picture = Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            picture.thumbnail((276,373),Image.Resampling.LANCZOS)
            panel.paste(picture,(x,106+j*399))
    draw.text((22,263),'早期 results',font=label,fill=color)
    draw.text((22,662),'各排整車融合',font=label,fill=color)
    panel.save(path,optimize=True)


def row_plan(bays, shape, scope):
    if scope == 'priority':
        yield [bay for bay in bays if bay[1]==1079 and bay[0]>=593], (589,1067,817,1188), (461,1019,853,1230), 'Rear'
        return
    height,width = shape
    rows = sorted({(t,b,l>=509) for l,t,_,b in bays})
    for top,bottom,east in rows:
        row = [bay for bay in bays if (bay[1],bay[3],bay[0]>=509)==(top,bottom,east)]
        left,right = row[0][0],row[-1][2]
        outer_top = top == rows[0][0]
        outer_bottom = bottom == rows[-1][1]
        window = (max(0,left-4),1 if outer_top else top-(12 if outer_bottom else 4),
                  min(width,right+(15 if east and outer_bottom else 4)),height-1 if outer_bottom else bottom+4)
        search = (left-62,top-63,right+55,bottom+63)
        anchor = 'Front' if (top+bottom)/2 < height/2 else 'Rear'
        yield row,window,search,anchor


def repair_row(result, base, cameras, empty, plan, appearance):
    bays,window,search,anchor = plan
    x0,y0,x1,y1 = window
    region = np.s_[y0:y1,x0:x1]
    original = base[region]
    clean, observed = clean_row(cameras,empty,grid_at(window),original,anchor)
    work = clean.copy()
    proposals, added = choose_groups(cameras,search,bays,anchor)
    choices = []
    for bounds,donor,claimed in proposals:
        rec = paste(work,donor,bounds,(x0,y0))
        rec.update(bay=list(bounds),bays_in_source_group=[list(bay) for bay in claimed],position_anchor=anchor)
        choices.append(rec)
    for i, b in enumerate(bays):
        if i not in added and anchor_has_evidence(cameras[anchor],b):
            l,t,r,bb = b
            pos = np.s_[t-y0+6:bb-y0-6,l-x0+7:r-x0-7]
            roof, _ = appearance(original[pos])
            if roof.sum() >= 185:
                work[pos] = original[pos]
    # Keep original markings where the clean donor corroborates their position.
    white = (original.min(axis=2)>145) & (np.ptp(original,axis=2)<24)
    clean_line = (clean.min(axis=2)>145) & (np.ptp(clean,axis=2)<24)
    near_line = cv2.dilate(clean_line.astype(np.uint8),np.ones((3,3),np.uint8))>0
    paint_zone = np.zeros(observed.shape,np.uint8)
    for l,t,r,b in bays:
        cv2.rectangle(paint_zone,(l-x0,t-y0),(r-x0,b-y0),1,thickness=7)
    confirm_paint = clean_line & (paint_zone>0)
    work[confirm_paint] = clean[confirm_paint]
    protect = white & near_line & (paint_zone>0) & (np.abs(original.astype(np.int16)-clean).mean(axis=2)<30)
    mask = observed & ~protect
    dist = cv2.distanceTransform(np.pad(observed.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
    alpha = np.minimum(dist[mask,None]/3,1.)
    result[region][mask] = np.rint(work[mask]*alpha+original[mask]*(1-alpha)).astype(np.uint8)
    return region,mask,int(protect.sum()),choices


def run(source, out, scope, base_dir):
    sys.path[:0] = [str(source), str(WORK.parent/'rgb-vehicle-fusion-work')]
    import geometry
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance, fixed_white_paint, segment
    from run_full_canvas_sena import evaluate as evaluate_full

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    frames = [{n:geometry.read_rgb(source/f'inputs/scene{i}/Parking_Cam_{n}.png')
               for n in geometry.VIEWS} for i in range(1,6)]
    empty_folder = WORK/'roof-finetune/rgb/L1/scene_001'
    empty = {name: geometry.read_rgb(empty_folder/f'Parking_Cam_{name}.png') for name in geometry.VIEWS}
    layout = geometry.read_rgb(source/'results/scene1/ground.png')
    native = calibrate(geometry, frames, layout)
    all_bays = parking_bays()
    plan = list(row_plan(all_bays,layout.shape[:2],scope))
    bays = [b for group,_,_,_ in plan for b in group]
    display = (585,1060,865,1189)
    targets = []
    built = []
    for i, images in enumerate(frames,1):
        name = f'scene{i}.png'
        base = geometry.read_rgb(base_dir/name)
        cameras = {name:make_camera(rgb, empty[name], native[name], base.shape[:2]) for name,rgb in images.items()}
        result = base.copy()
        edit = np.zeros(base.shape[:2],dtype=bool)
        paint_locked = 0
        choices = []
        for row in plan:
            region,mask,locked,applied = repair_row(result,base,cameras,empty,row,appearance)
            edit[region] |= mask
            paint_locked += locked
            choices.extend(applied)
        delta = np.any(result != base,axis=2)
        if np.any(delta & ~edit):
            raise ValueError('An output pixel outside the row was altered')
        geometry.write_png(out/'scene1-5'/name,result)
        print(f'Scene {i}: {len(choices)} continuous patches for '
              f'{sum(len(p["bays_in_source_group"]) for p in choices)} bay positions',flush=True)
        built.append((base,result,choices,{'changed_pixels_in_focus':int(delta.sum()),
                     'protected_markings_pixels_unchanged':paint_locked,
                     'outside_focus_pixels_changed':int((delta & ~edit).sum())}))
    for i in range(1,6):
        with np.load(EXPERIMENT/'data'/f'L3-{i:03d}.npz') as data:
            targets.append(data['target'])
    paint = fixed_white_paint(targets)
    report = []
    canvas_rows = []
    for i, ((base,result,choices,checks), target) in enumerate(zip(built,targets),1):
        met = evaluate(target, {'early':base,'repaired':result},bays,appearance,segment,paint)
        report.append({'scene':i,'metrics':met,'sources':choices,'pixel_checks':checks})
        canvas_rows.append((i,{'early':base,'repaired':result},report[-1]))
        if i==3:
            preview(out/'scene3-priority-comparison.png',(('早期融合',base),('整車補片＋接縫修補',result),('Blender 俯視參考',target)),display)
    payload = {'scope':scope,'row_regions':[window for _,window,_,_ in plan],'scenes':report}
    if scope == 'priority':
        payload['priority_region'] = plan[0][1]
    else:
        evaluate_full(source,geometry,canvas_rows,all_bays)
        preview_all(out/'scene1-5-comparison.png',built)
    payload['totals'] = {key:{metric:sum(s['metrics'][key][metric] for s in report)
                              for metric in report[0]['metrics'][key]} for key in ('early','repaired')}
    (out/'metrics.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload['totals'],indent=2),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--scope',choices=('priority','all-bays'),default='priority')
    parser.add_argument('--base',type=Path,default=WORK/'results')
    args = parser.parse_args()
    run(args.source.resolve(),args.out.resolve(),args.scope,args.base.resolve())
