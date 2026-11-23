"""Polygon-center supervised parking localization; shares backbone with existing U-Net."""
import csv, json, math, random
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from unet_common import UNet, read_bgr, letterbox, image_tensor


def ordered_quad(q):
    """Clockwise in image coordinates, start at the smallest y then x corner.

    For near-horizontal rectangles this is top-left, top-right, bottom-right, bottom-left.
    The canonical convention is essential for corner-offset supervision.
    """
    q = np.asarray(q, dtype=np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:,1]-c[1], q[:,0]-c[0]))]
    # Canonical point: topmost, then leftmost, with rotational ambiguity near horizontal.
    start = np.lexsort((q[:,0], q[:,1]))[0]
    q = np.roll(q, -int(start), axis=0)
    return q.copy()


def quad_valid(q, width, height):
    q = np.asarray(q, np.float32)
    return bool(np.isfinite(q).all() and cv2.contourArea(q) > 10 and
                q[:,0].min() >= -width*.02 and q[:,0].max() <= width*1.02 and
                q[:,1].min() >= -height*.02 and q[:,1].max() <= height*1.02)


def load_records(manifest, annotations, splits):
    ids = defaultdict(list)
    with open(manifest, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            ids[str(r['image_id'])].append(r)
    catalog = {}
    for path in annotations:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        imgs = {str(im['id']): im for im in data['images']}
        ann = defaultdict(list)
        for a in data['annotations']:
            if a.get('segmentation'):
                ann[str(a['image_id'])].append(a)
        for key, im in imgs.items():
            if key in catalog:
                raise ValueError('image ID overlaps across JSONs: '+key)
            catalog[key] = (int(im['width']), int(im['height']), ann[key])
    raw = json.loads(Path(splits).read_text(encoding='utf-8'))
    groups = {}
    for split in ('train','val','test'):
        samples = []
        for entry in raw[split]:
            key = str(entry['image_id'])
            if key not in ids or key not in catalog:
                continue
            rows = ids[key]
            src = Path(rows[0]['source'])
            if not src.exists():
                continue
            if any(r['group'] != entry['group'] for r in rows):
                raise ValueError('group mismatch for image '+key)
            iw, ih, allann = catalog[key]
            byid = {str(a['id']): a for a in allann}
            qs=[]
            for row in rows:
                a = byid.get(str(row['annotation_id']))
                if not a: continue
                seg = a.get('segmentation', [])
                if len(seg) != 1 or len(seg[0]) != 8: continue
                q = ordered_quad(np.asarray(seg[0],np.float32).reshape(4,2))
                if quad_valid(q, iw, ih): qs.append(q)
            if qs:
                samples.append(dict(image_id=key, source=str(src), group=entry['group'],
                                    size=(iw, ih), quads=np.stack(qs)))
        groups[split]=samples
    for s in groups:
        print(f'{s}: {len(groups[s])} labeled images')
        if not groups[s]:
            raise ValueError(f'No data for {s}: check --annotations, manifest and split paths')
    return groups


def transform_quads(quads, original_shape, height, width, flip=False):
    oh, ow = original_shape
    scale = min(width/ow, height/oh)
    nw, nh = max(1, round(ow*scale)), max(1, round(oh*scale))
    left,top=(width-nw)//2,(height-nh)//2
    q=quads.astype(np.float32).copy()
    q[...,0]=q[...,0]*scale+left
    q[...,1]=q[...,1]*scale+top
    if flip: q[...,0]=width-1-q[...,0]
    return np.stack([ordered_quad(v) for v in q])


def make_targets(quads, height, width, sigma=3., boundary=3):
    heat = np.zeros((height,width),np.float32)
    seg=np.zeros((height,width),np.uint8)
    edge=np.zeros_like(seg)
    centers=[]; offsets=[]
    for q in quads:
        q = ordered_quad(q)
        xy=q.mean(axis=0)
        cx,cy=np.rint(xy).astype(np.int32)
        if not (0 <= cx < width and 0 <= cy < height): continue
        centerx,centery=int(cx),int(cy)
        if centers and any(abs(cx-x)<2 and abs(cy-y)<2 for x,y in centers): continue
        radius=max(1,int(math.ceil(3*sigma)))
        x0,x1=max(0,centerx-radius),min(width,centerx+radius+1)
        y0,y1=max(0,centery-radius),min(height,centery+radius+1)
        yy,xx=np.mgrid[y0:y1,x0:x1]
        g=np.exp(-((xx-centerx)**2+(yy-centery)**2)/(2*sigma*sigma))
        np.maximum(heat[y0:y1,x0:x1],g,out=heat[y0:y1,x0:x1])
        centers.append((centerx,centery))
        offset=q-np.array([centerx,centery],np.float32)
        offset[:,0]/=width;offset[:,1]/=height
        offsets.append(offset.reshape(8))
        cv2.fillPoly(seg,[np.rint(q).astype(np.int32)],1)
        cv2.polylines(edge,[np.rint(q).astype(np.int32)],True,1,thickness=boundary)
    seg[(edge>0)&(seg>0)]=2
    cs=np.asarray(centers,np.int64).reshape(-1,2)
    os=np.asarray(offsets,np.float32).reshape(-1,8)
    return heat,seg,cs,os


class ParkingFrames(Dataset):
    def __init__(self,records,height=384,width=512,training=False,sigma=3):
        self.records=records;self.h=height;self.w=width;self.training=training;self.sigma=sigma
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        rec=self.records[i]
        bgr=read_bgr(rec['source'])
        if bgr is None: raise FileNotFoundError(rec['source'])
        ih,iw=bgr.shape[:2]
        if (iw,ih)!=tuple(rec['size']):
            raise ValueError(f'Image shape != COCO metadata: {rec["image_id"]}')
        bgr,_=letterbox(bgr,self.h,self.w)
        flip=self.training and random.random()<.5
        if flip:bgr=cv2.flip(bgr,1)
        if self.training:
            bgr=np.clip(bgr.astype(np.float32)*random.uniform(.85,1.15)+random.uniform(-12,12),0,255).astype(np.uint8)
        q=transform_quads(rec['quads'],(ih,iw),self.h,self.w,flip)
        heat,seg,centers,offsets=make_targets(q,self.h,self.w,self.sigma)
        return image_tensor(bgr),torch.from_numpy(heat[None]),torch.from_numpy(seg.astype(np.int64)),torch.from_numpy(centers),torch.from_numpy(offsets)


def collate(batch):
    xs,hs,ss,cs,os=zip(*batch)
    return torch.stack(xs),torch.stack(hs),torch.stack(ss),list(cs),list(os)


class MultiTaskUNet(UNet):
    def __init__(self,base=24):
        super().__init__(base)
        self.out=nn.Conv2d(base,3,1)
        self.center_head=nn.Sequential(nn.Conv2d(base,base,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(base,1,1))
        self.corner_head=nn.Sequential(nn.Conv2d(base,base,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(base,8,1))
        nn.init.constant_(self.center_head[-1].bias,-2.19)
    def forward(self,x):
        s1=self.enc1(x);s2=self.enc2(self.pool(s1));s3=self.enc3(self.pool(s2));s4=self.enc4(self.pool(s3))
        z=self.mid(self.pool(s4))
        for skip, layer in [(s4,self.dec4),(s3,self.dec3),(s2,self.dec2),(s1,self.dec1)]:
            z=layer(torch.cat([skip,F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)],dim=1))
        return self.out(z),self.center_head(z),self.corner_head(z)


def load_prior(model,ckpt_path):
    checkpoint=torch.load(ckpt_path,map_location='cpu',weights_only=True)
    state={k:v for k,v in checkpoint['state_dict'].items()
           if k in model.state_dict() and tuple(v.shape)==tuple(model.state_dict()[k].shape)}
    missing,unexpected=model.load_state_dict(state,strict=False)
    print('Loaded prior weights:',len(state),'skipped new/different heads:',missing)
    return checkpoint


def center_loss(logits,gt):
    """CenterNet-style modified focal; positive pixels at Gaussian peaks only."""
    p=torch.sigmoid(logits.float()).clamp(1e-4,1-1e-4)
    positive=(gt>=.999).float();negative=(gt<.999).float()
    pos=-(1-p).pow(2)*p.log()*positive
    neg=-p.pow(2)*(1-gt).pow(4)*torch.log(1-p)*negative
    n=positive.sum()
    return (pos.sum()+neg.sum())/torch.clamp(n,min=1)


def corner_loss(outputs,centers,offsets):
    errors=[]
    for i,(cs,os) in enumerate(zip(centers,offsets)):
        if cs.shape[0]==0:continue
        cs=cs.to(outputs.device);os=os.to(outputs.device)
        pred=outputs[i,:,cs[:,1],cs[:,0]].T
        errors.append(F.smooth_l1_loss(pred.float(),os.float(),reduction='sum',beta=.03)/cs.shape[0])
    return torch.stack(errors).mean() if errors else outputs.sum()*0


def polygon_iou(a,b):
    aa=cv2.convexHull(np.asarray(a,np.float32)).reshape(-1,2)
    bb=cv2.convexHull(np.asarray(b,np.float32)).reshape(-1,2)
    a_area=abs(cv2.contourArea(aa));b_area=abs(cv2.contourArea(bb))
    if a_area<1 or b_area<1:return 0.
    inter,_=cv2.intersectConvexConvex(aa,bb)
    union=a_area+b_area-inter
    return float(inter/union) if union>0 else 0.


def polygon_nms(pred,iou=.15):
    order=sorted(pred,key=lambda p:p['score'],reverse=True)
    result=[]
    for item in order:
        if all(polygon_iou(item['quad'],other['quad'])<=iou for other in result):
            result.append(item)
    return result


def decode(seg,heatlogits,offsets,size,pad,threshold=.30,peak_kernel=9,nms_iou=.15,min_area=30):
    """Return polygons in ORIGINAL source-image coordinates."""
    from scipy.ndimage import maximum_filter
    heat=torch.sigmoid(heatlogits.float()).cpu().numpy().squeeze()
    off=offsets.float().cpu().numpy()
    hh,ww=heat.shape
    maxima=heat>=maximum_filter(heat,size=peak_kernel,mode='constant')
    ys,xs=np.where((heat>=threshold)&maxima)
    top,left,nh,nw=pad
    iw,ih=size
    predictions=[]
    for y,x in zip(ys,xs):
        if not (left<=x<left+nw and top<=y<top+nh):continue
        v=off[:,y,x].reshape(4,2)
        q=np.array([x,y],np.float32)[None,:]+v*np.array([ww,hh],np.float32)[None,:]
        if not quad_valid(q,ww,hh):continue
        q[:,0]=(q[:,0]-left)*iw/nw
        q[:,1]=(q[:,1]-top)*ih/nh
        q[:,0]=np.clip(q[:,0],0,iw-1);q[:,1]=np.clip(q[:,1],0,ih-1)
        q=ordered_quad(q)
        if cv2.contourArea(q)<min_area:continue
        predictions.append({'quad':q,'score':float(heat[y,x]),'center':(int(x),int(y))})
    return polygon_nms(predictions,nms_iou)


def evaluate_predictions(pred,gt,iou=.5):
    from scipy.optimize import linear_sum_assignment
    m=np.zeros((len(pred),len(gt)),np.float64)
    for i,p in enumerate(pred):
        for j,g in enumerate(gt):m[i,j]=polygon_iou(p['quad'],g)
    # One-to-one maximum-cardinality matching, then maximize matched IoU.
    cost=np.where(m>=iou,-1.-m,0.)
    ri,ci=linear_sum_assignment(cost)
    matches=[(int(i),int(j),float(m[i,j])) for i,j in zip(ri,ci) if m[i,j]>=iou]
    tp=len(matches);fp=len(pred)-tp;fn=len(gt)-tp
    pr=tp/max(1,tp+fp);re=tp/max(1,tp+fn)
    return {'gt':len(gt),'pred':len(pred),'tp':tp,'fp':fp,'fn':fn,'precision':pr,'recall':re,
            'f1':2*pr*re/max(pr+re,1e-10),'matched_mean_iou':float(np.mean([v for _,_,v in matches])) if matches else None},matches
