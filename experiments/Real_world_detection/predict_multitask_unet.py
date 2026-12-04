"""Test U-Net center/corner detection on images; optional GT evaluation and ConvNeXt classification."""
import argparse,csv,json
from pathlib import Path
import cv2,numpy as np,torch
from unet_common import image_tensor,letterbox,read_bgr,save_image
from multitask_common import MultiTaskUNet,load_records,decode,evaluate_predictions


def polygon_crop(bgr,quad,width=128,height=256):
    q=np.asarray(quad,np.float32).reshape(4,2)
    # Corner order is cyclic but image perspective may be rotated; use consistent source ordering.
    dst=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)
    return cv2.warpPerspective(bgr,cv2.getPerspectiveTransform(q,dst),(width,height))


def load_classifier(path,device):
    from torchvision.models import convnext_tiny
    from torch import nn
    from torchvision import transforms
    from PIL import Image
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model=convnext_tiny(weights=None)
    model.classifier[-1]=nn.Linear(model.classifier[-1].in_features,2)
    model.load_state_dict(ckpt['state_dict']);model=model.to(device).eval()
    transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                                  transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return model,transform,Image


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',nargs='+',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=Path('runs/multitask_unet/best_multitask_unet.pt'))
    ap.add_argument('--convnext',type=Path,help='Optional, previous trained ConvNeXt-Tiny')
    ap.add_argument('--out',type=Path,default=Path('runs/multitask_predictions'))
    ap.add_argument('--heat-threshold',type=float,default=.30)
    ap.add_argument('--nms-iou',type=float,default=.15)
    ap.add_argument('--match-iou',type=float,default=.5)
    ap.add_argument('--data',type=Path,default=Path('prepared'))
    ap.add_argument('--annotations',type=Path,nargs='+',help='Optional COCO JSONs for GT metrics')
    ap.add_argument('--splits',type=Path,default=Path('runs/unet_1k/splits_images.json'))
    ap.add_argument('--require-test',action='store_true',help='Fail if an evaluated frame is not in the held-out test partition')
    args=ap.parse_args()
    if args.require_test and not args.annotations:ap.error('--require-test requires --annotations')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt=torch.load(args.model,map_location='cpu',weights_only=True)
    if ckpt.get('model')!='multitask_unet':raise ValueError('Expected multitask checkpoint')
    model=MultiTaskUNet(int(ckpt['base']))
    model.load_state_dict(ckpt['state_dict']);model=model.to(device).eval()
    height,width=int(ckpt['height']),int(ckpt['width'])
    classifier=load_classifier(args.convnext,device) if args.convnext else None
    byimage={};partition={}
    if args.annotations:
        data=load_records(args.data/'manifest.csv',args.annotations,args.splits)
        for split,items in data.items():
            for item in items:
                byimage[item['image_id']]=item
                partition[item['image_id']]=split
    args.out.mkdir(parents=True,exist_ok=True)
    exported=[];summary=[]
    for imagepath in args.images:
        bgr=read_bgr(imagepath)
        if bgr is None:raise FileNotFoundError(str(imagepath))
        frame,pad=letterbox(bgr,height,width)
        x=image_tensor(frame).unsqueeze(0).to(device)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):
            seg,heat,offs=model(x)
        preds=decode(seg[0],heat[0],offs[0],(bgr.shape[1],bgr.shape[0]),pad,
                     args.heat_threshold,nms_iou=args.nms_iou)
        vis=bgr.copy()
        for i,p in enumerate(preds,1):
            q=np.rint(p['quad']).astype(np.int32)
            label=f'S{i}: {p["score"]:.2f}'
            if classifier:
                roi=polygon_crop(bgr,p['quad'])
                from PIL import Image
                t=classifier[1](Image.fromarray(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                with torch.inference_mode():
                    prob=torch.softmax(classifier[0](t),dim=1)[0].cpu().numpy()
                cls=int(np.argmax(prob))
                p['occupancy']=['empty','occupied'][cls]
                p['occupancy_confidence']=float(prob[cls])
                label+=f' {p["occupancy"]}'
            color=(0,255,255) if p.get('occupancy')!='occupied' else (0,120,255)
            cv2.polylines(vis,[q],True,color,2)
            px,py=np.rint(p['quad'].mean(axis=0)).astype(int)
            cv2.putText(vis,label,(int(px),int(py)),cv2.FONT_HERSHEY_SIMPLEX,.38,color,1,cv2.LINE_AA)
            exported.append({'image':str(imagepath),'slot_id':f'S{i}',
                             'score':p['score'],'quad':p['quad'].tolist(),
                             'occupancy':p.get('occupancy',''),
                             'occupancy_confidence':p.get('occupancy_confidence','')})
        save_image(args.out/(imagepath.stem+'_polygons.png'),vis)
        # Save center heatmap at network resolution for debugging.
        heatmap=(torch.sigmoid(heat[0,0].float()).cpu().numpy()*255).astype(np.uint8)
        save_image(args.out/(imagepath.stem+'_center_heatmap.png'),cv2.applyColorMap(heatmap,cv2.COLORMAP_JET))
        result={'image':str(imagepath),'predictions':len(preds)}
        matching=[k for k,rec in byimage.items() if Path(rec['source']).name==imagepath.name]
        if matching:
            imageid=matching[0]
            if args.require_test and partition[imageid]!='test':
                raise RuntimeError(f'Image {imageid} belongs to {partition[imageid]}, not independent test')
            scores,matches=evaluate_predictions(preds,byimage[imageid]['quads'],args.match_iou)
            result.update({'image_id':imageid,'partition':partition[imageid],**scores})
            print(imagepath.name,'GT evaluation:',json.dumps(result,ensure_ascii=False))
        else:print(imagepath.name,'detected',len(preds),'candidate polygons (GT evaluation unavailable)')
        summary.append(result)
    (args.out/'predictions.json').write_text(json.dumps(exported,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.out/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',args.out)

if __name__=='__main__':main()
