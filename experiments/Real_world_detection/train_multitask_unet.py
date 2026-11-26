"""Train U-Net heads for center heatmap and 4-point parking-slot polygons.
Existing saved split file is reused; no train/test leakage or re-splitting.
"""
import argparse,csv,json,random
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader
from unet_common import letterbox
from multitask_common import (MultiTaskUNet,ParkingFrames,collate,load_records,load_prior,
                              center_loss,corner_loss,decode,evaluate_predictions)


def localization_eval(model,samples,device,height,width,threshold,nms_iou,iou,max_samples=0):
    model.eval(); totals={'gt':0,'pred':0,'tp':0,'fp':0,'fn':0}; match_ious=[]
    chosen=samples[:max_samples] if max_samples>0 else samples
    with torch.inference_mode():
        for record in chosen:
            bgr=cv2.imread(record['source']) if record['source'].isascii() else None
            if bgr is None:
                from unet_common import read_bgr
                bgr=read_bgr(record['source'])
            if bgr is None:raise FileNotFoundError(record['source'])
            frame,pad=letterbox(bgr,height,width)
            from unet_common import image_tensor
            x=image_tensor(frame).unsqueeze(0).to(device)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                seg,cent,off=model(x)
            predictions=decode(seg[0],cent[0],off[0],record['size'],pad,threshold=threshold,nms_iou=nms_iou)
            result,matches=evaluate_predictions(predictions,record['quads'],iou)
            for k in totals:totals[k]+=result[k]
            match_ious.extend([m[2] for m in matches])
    p=totals['tp']/max(totals['pred'],1);r=totals['tp']/max(totals['gt'],1)
    return {**totals,'precision':p,'recall':r,'f1':2*p*r/max(p+r,1e-10),
            'matched_mean_iou':float(np.mean(match_ious)) if match_ious else None,'images':len(chosen)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('prepared'))
    ap.add_argument('--annotations',type=Path,nargs='+',required=True)
    ap.add_argument('--splits',type=Path,default=Path('runs/unet_1k/splits_images.json'))
    ap.add_argument('--pretrained',type=Path,default=Path('runs/unet_boundary/best_boundary_unet.pt'))
    ap.add_argument('--out',type=Path,default=Path('runs/multitask_unet'))
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--lr',type=float,default=2e-4)
    ap.add_argument('--height',type=int,default=384)
    ap.add_argument('--width',type=int,default=512)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--seg-weight',type=float,default=.2,help='0 for pure center + corner, .2 to retain boundary head')
    ap.add_argument('--corner-weight',type=float,default=10.)
    ap.add_argument('--heat-threshold',type=float,default=.30)
    ap.add_argument('--nms-iou',type=float,default=.15)
    ap.add_argument('--match-iou',type=float,default=.5)
    ap.add_argument('--val-max',type=int,default=0,help='0 evaluates all val frames')
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if args.height%16 or args.width%16:ap.error('height/width must be multiples of 16')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:',device)
    samples=load_records(args.data/'manifest.csv',args.annotations,args.splits)
    print('Split groups:',{k:len({s['group'] for s in v}) for k,v in samples.items()})
    loaders={}
    for part in ('train','val'):
        ds=ParkingFrames(samples[part],args.height,args.width,training=part=='train')
        loaders[part]=DataLoader(ds,batch_size=args.batch_size,shuffle=part=='train',num_workers=args.workers,
                                 pin_memory=device.type=='cuda',collate_fn=collate)
    prior=torch.load(args.pretrained,map_location='cpu',weights_only=True)
    base=int(prior.get('base',24))
    model=MultiTaskUNet(base)
    load_prior(model,args.pretrained)
    model=model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    class_weights=torch.tensor([.4,1.,2.],device=device)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'config.json').write_text(json.dumps({**vars(args),'annotations':[str(p) for p in args.annotations],
                         'data':str(args.data),'splits':str(args.splits),'pretrained':str(args.pretrained),'out':str(args.out)},indent=2),encoding='utf-8')
    (args.out/'split_provenance.json').write_text(json.dumps({k:[s['image_id'] for s in v] for k,v in samples.items()},indent=2),encoding='utf-8')
    history=[];best=-1.;best_loss=float('inf')
    for epoch in range(1,args.epochs+1):
        model.train();running=0.;samples_seen=0
        for x,h,s,cs,os in loaders['train']:
            x=x.to(device,non_blocking=True);h=h.to(device,non_blocking=True);s=s.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                sg,ce,co=model(x)
                hl=center_loss(ce,h)
                cl=corner_loss(co,cs,os)
                sl=nn.functional.cross_entropy(sg.float(),s,weight=class_weights)
                loss=hl+args.corner_weight*cl+args.seg_weight*sl
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(opt);scaler.update()
            running+=float(loss.item())*len(x);samples_seen+=len(x)
        val=localization_eval(model,samples['val'],device,args.height,args.width,args.heat_threshold,
                              args.nms_iou,args.match_iou,args.val_max)
        row={'epoch':epoch,'train_loss':running/samples_seen,'val_f1':val['f1'],'val_precision':val['precision'],
             'val_recall':val['recall'],'val_tp':val['tp'],'val_fp':val['fp'],'val_fn':val['fn']}
        history.append(row)
        with (args.out/'history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row.keys()));writer.writeheader();writer.writerows(history)
        print('Epoch',epoch,'loss',round(row['train_loss'],4),'val F1',round(val['f1'],4),
              'P/R',round(val['precision'],4),round(val['recall'],4),'TP/FP/FN',val['tp'],val['fp'],val['fn'],flush=True)
        if val['f1']>best or (val['f1']==best and row['train_loss']<best_loss):
            best=val['f1'];best_loss=row['train_loss']
            torch.save({'model':'multitask_unet','state_dict':model.state_dict(),'base':base,
                        'height':args.height,'width':args.width,'epoch':epoch,'val_f1':best,
                        'seg_weight':args.seg_weight},args.out/'best_multitask_unet.pt')
            (args.out/'val_metrics.json').write_text(json.dumps(val,indent=2),encoding='utf-8')
    saved=torch.load(args.out/'best_multitask_unet.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict'])
    test=localization_eval(model,samples['test'],device,args.height,args.width,args.heat_threshold,
                           args.nms_iou,args.match_iou)
    (args.out/'test_metrics.json').write_text(json.dumps(test,indent=2),encoding='utf-8')
    print('FINAL TEST metrics:',json.dumps(test,indent=2))

if __name__=='__main__':main()
