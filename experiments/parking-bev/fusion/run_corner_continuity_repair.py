"""Preserve complete observed vehicles and remove corner fragments after row fusion."""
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
from run_multiplane_sena import lot_interior
from run_priority_row_repair import clean_row, evaluate, foreground, grid_at, make_camera
from run_scene3_markings_roofs import marking_corridors


@dataclass
class VehiclePatch:
    mask: np.ndarray
    score: float
    end_pixels: tuple[int, int]
    length: int


def car_colors(image, appearance):
    roof, shell = appearance(image)
    return roof, shell.any(axis=2)


def component(image, clean, permitted, appearance):
    roof, shell = car_colors(image, appearance)
    bg = np.abs(image.astype(np.int16)-clean.astype(np.int16)).mean(axis=2)
    painted_shape = (roof | shell) & (bg >= 9.) & permitted
    photo_shape = (foreground(image,clean)>0) & permitted
    support = cv2.morphologyEx((painted_shape | photo_shape).astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((3,3),np.uint8)) > 0
    n,labels,stats,centers = cv2.connectedComponentsWithStats(support.astype(np.uint8))
    h,w = permitted.shape
    y,x = np.indices((h,w))
    first_end, second_end = y < .41*h, y > .60*h
    best = None
    for index in range(1,n):
        area = (labels == index) & permitted
        _,_,width,height,size = stats[index]
        cx,cy = centers[index]
        roof_size = int((roof & area).sum())
        if size < 170 or roof_size < 30 or height < 28 or width < 9:
            continue
        shell_visible = area & shell
        ends = (int((shell_visible & first_end).sum()),int((shell_visible & second_end).sum()))
        overhang = np.count_nonzero(area & ((x<=4)|(x>=w-5)))
        center_error = abs(cx-(w-1)/2) + .40*abs(cy-(h-1)/2)
        score = (.034*min(size,2100) + 1.2*height + .150*min(ends) + .022*sum(ends)
                 + .025*min(roof_size,550) - 2.7*center_error - .14*overhang)
        if best is None or score > best.score:
            best = VehiclePatch(binary_fill_holes(area)&permitted,float(score),ends,int(height))
    return best


def protected_paint(clean):
    ref = clean.astype(np.int16)
    blue,green,red = np.moveaxis(ref,-1,0)
    white = (clean.min(axis=2)>=143) & (np.ptp(clean,axis=2)<=24)
    yellow = (red>=137) & (green>=108) & (red-blue>=22) & (green-blue>=10)
    return cv2.dilate((white|yellow).astype(np.uint8),np.ones((5,5),np.uint8)) > 0


def fragments(current, clean, permitted, appearance):
    roof,shell = car_colors(current,appearance)
    error = np.abs(current.astype(np.int16)-clean.astype(np.int16)).mean(axis=2)
    return (roof | shell) & (error>=16) & permitted


def exterior_patch(current, clean, permitted, appearance):
    """Select source-window fragments on asphalt outside the actual bays."""
    seed = fragments(current,clean,permitted,appearance)
    grow = (foreground(current,clean)>0) & permitted
    n,ids,_,_ = cv2.connectedComponentsWithStats(grow.astype(np.uint8))
    keep = np.bincount(ids[seed],minlength=n) >= 10
    keep[0] = False
    # Put the blend outside the object boundary so no one-pixel roof outline
    # remains where the original silhouette met the ground.
    return (cv2.dilate(keep[ids].astype(np.uint8),np.ones((5,5),np.uint8))>0) & permitted


def blend(output, image, mask, radius):
    if not mask.any():
        return
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]
    alpha = np.minimum(distance[mask,None]/radius,1.)
    output[mask] = np.rint(image[mask]*alpha+output[mask]*(1-alpha)).astype(np.uint8)


def repair(base, proposals, sources, bays, cameras, empty, appearance):
    h,w = base.shape[:2]
    output = base.copy()
    touched = np.zeros((h,w),dtype=bool)
    keep_lanes = np.zeros((h,w),dtype=bool)
    allowed = lot_interior((h,w),bays) & ~marking_corridors((h,w),bays)
    info = []
    all_regions = ((60,1,425,140),(492,1,876,140),
                   (58,h-140,425,h-1),(492,h-140,876,h-1))
    for x0,y0,x1,y1 in all_regions:
        region = np.s_[y0:y1,x0:x1]
        here = base[region]
        dest = output[region]
        name = 'Front' if y0==1 else 'Rear'
        grid = grid_at((x0,y0,x1,y1))
        clean,valid = clean_row(cameras,empty,grid,here,name)
        guarded = protected_paint(clean)
        keep_lanes[region] |= guarded
        bank = np.zeros(valid.shape,bool)
        row = [(i,b) for i,b in enumerate(bays,1) if x0<=b[0] and b[2]<=x1 and y0<=b[1] and b[3]<=y1]
        for _,(l,t,r,b) in row:
            bank[t-y0:b-y0,l-x0:r-x0] = True
        unprotected_ground = valid & ~bank & ~guarded
        exterior = exterior_patch(here,clean,unprotected_ground,appearance)
        blend(dest,clean,exterior,1.8)
        touched[region] |= exterior
        edits = []
        for index,(l,t,r,b) in row:
            if index not in sources:
                continue
            pos = np.s_[t-y0:b-y0,l-x0:r-x0]
            safe = allowed[t:b,l:r] & valid[pos] & ~guarded[pos]
            if not safe.any():
                continue
            before = here[pos]
            plate = clean[pos]
            old = component(before,plate,safe,appearance)
            best = None
            for method,image in proposals.items():
                rgb = image[t:b,l:r]
                candidate = component(rgb,plate,safe,appearance)
                if candidate is None or min(candidate.end_pixels)<32 or candidate.length<43:
                    continue
                if old is not None:
                    if (candidate.score<old.score+11 or min(candidate.end_pixels)<min(old.end_pixels)+14
                            or candidate.length<old.length-4):
                        continue
                if best is None or candidate.score>best[0].score:
                    best = candidate,method,rgb
            if best is None:
                continue
            candidate,method,rgb = best
            remove = (foreground(before,plate)>0) & safe
            # Wipe old colour under this one observed vehicle before adding its
            # intact patch. Use the same donor for every visible body pixel.
            blend(dest[pos],plate,remove,1.)
            blend(dest[pos],rgb,candidate.mask,1.18)
            touched[region][pos] |= remove | candidate.mask
            edits.append({'bay':index,'source_variant':method,'length_px':candidate.length,
                          'visible_end_pixels':list(candidate.end_pixels),'old_ends':list(old.end_pixels) if old else None})
        before = int(fragments(here,clean,unprotected_ground,appearance).sum())
        after = int(fragments(dest,clean,unprotected_ground,appearance).sum())
        info.append({'region_xyxy':[x0,y0,x1,y1],'exterior_pixels_selected':int(exterior.sum()),
                     'exterior_vehicle_like_pixels_before_after':[before,after],'vehicle_edits':edits})
    delta = np.any(output!=base,axis=2)
    if np.any(delta & (~touched|keep_lanes)):
        raise ValueError('A protected marking or unrelated pixel changed')
    return output,info,int(delta.sum())


def corner_sheet(path, rows):
    panel = Image.new('RGB',(1920,892),'#eff4f8')
    draw = ImageDraw.Draw(panel)
    font = 'C:/Windows/Fonts/msjhbd.ttc'
    heading,label = ImageFont.truetype(font,31),ImageFont.truetype(font,20)
    ink = '#18344B'
    draw.text((24,17),'Scene 3、5　四角殘影與車身連續性',font=heading,fill=ink)
    for i,(name,scene,before,after,reference) in enumerate(rows):
        x=(i%2)*951+24
        y=(i//2)*205+79
        draw.text((x,y),f'Scene {scene}　{name}',font=label,fill=ink)
        for j,(tag,pic) in enumerate(zip(('原各排融合','四角修正','Blender 參考'),(before,after,reference))):
            px=x+j*298
            draw.text((px,y+24),tag,font=label,fill=ink)
            panel.paste(Image.fromarray(cv2.cvtColor(pic,cv2.COLOR_BGR2RGB)),(px,y+53))
    panel.save(path,optimize=True)


def run(source,out,base_dir,early_dir,priority_dir):
    sys.path[:0] = [str(source),str(WORK.parent/'rgb-vehicle-fusion-work')]
    import geometry
    from run_rgb_vehicle_fusion import calibrate, parking_bays
    from segmentation import appearance, fixed_white_paint, segment

    cv2.setNumThreads(3)
    cv2.setRNGSeed(26)
    all_bays = parking_bays()
    chosen = json.loads((WORK/'whole-vehicle-fusion/metrics.json').read_text('utf-8'))
    observed = {row['scene']:{bay['bay'] for bay in row['bays'] if bay['source'] is not None}
                for row in chosen['scenes']}
    frames = [{tag:geometry.read_rgb(source/f'inputs/scene{n}/Parking_Cam_{tag}.png')
               for tag in geometry.VIEWS} for n in range(1,6)]
    blank = WORK/'roof-finetune/rgb/L1/scene_001'
    empty = {tag:geometry.read_rgb(blank/f'Parking_Cam_{tag}.png') for tag in geometry.VIEWS}
    layout = geometry.read_rgb(source/'results/scene1/ground.png')
    calibrated = calibrate(geometry,frames,layout)
    built = []
    for n,frame in enumerate(frames,1):
        filename=f'scene{n}.png'
        cameras={tag:make_camera(rgb,empty[tag],calibrated[tag],layout.shape[:2]) for tag,rgb in frame.items()}
        base=geometry.read_rgb(base_dir/filename)
        variants={'early':geometry.read_rgb(early_dir/filename),
                  'direct_camera':geometry.read_rgb(WORK/'whole-vehicle-fusion/single-camera'/filename),
                  'priority_row':geometry.read_rgb(priority_dir/filename)}
        output, patches, changed = repair(base,variants,observed[n],all_bays,cameras,empty,appearance)
        geometry.write_png(out/'scene1-5'/filename,output)
        built.append((base,output,patches,changed))
        print(f'Scene {n}: {changed} corner pixels, {sum(len(p["vehicle_edits"]) for p in patches)} whole vehicles restored',flush=True)

    targets=[]
    for n in range(1,6):
        with np.load(EXPERIMENT/'data'/f'L3-{n:03d}.npz') as data:
            targets.append(data['target'])
    paint=fixed_white_paint(targets)
    corner_bays=[bay for bay in all_bays if bay[1] == 25 or bay[1] == 1079]
    report,sheet=[],[]
    for n,((base,output,patches,changed),reference) in enumerate(zip(built,targets),1):
        cv2.setRNGSeed(30)
        metrics=evaluate(reference,{'before':base,'corner_repair':output},corner_bays,appearance,segment,paint)
        report.append({'scene':n,'changed_pixels':changed,'protected_pixels_changed':0,'patches':patches,'metrics':metrics})
        if n in (3,5):
            for label,x,y in (('左上',58,0),('右上',628,0),('左下',58,1049),('右下',628,1049)):
                crop=np.s_[y:y+140,x:x+278]
                sheet.append((label,n,base[crop],output[crop],reference[crop]))
    corner_sheet(out/'corners-before-after.png',sheet)
    totals={name:{metric:sum(row['metrics'][name][metric] for row in report)
                  for metric in report[0]['metrics'][name]} for name in ('before','corner_repair')}
    (out/'metrics.json').write_text(json.dumps({'scenes':report,'totals':totals},indent=2),encoding='utf-8')
    print(json.dumps(totals,indent=2),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--base',type=Path,default=WORK/'all-bays-whole-vehicle/scene1-5')
    parser.add_argument('--early',type=Path,default=WORK/'results')
    parser.add_argument('--priority',type=Path,default=WORK/'priority-row-whole-vehicle/scene1-5')
    args=parser.parse_args()
    run(args.source.resolve(),args.out.resolve(),args.base.resolve(),args.early.resolve(),args.priority.resolve())
