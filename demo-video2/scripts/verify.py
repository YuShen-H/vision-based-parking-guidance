from pathlib import Path
import sys,json,subprocess as sp,io
from PIL import Image,ImageDraw,ImageChops,ImageStat
def resolve_binary(rel,default):
    return next((str((p/rel).resolve()) for p in [Path('node_modules'),Path('../demo-video/node_modules')] if (p/rel).exists()),default)
ff=resolve_binary('ffmpeg-static/ffmpeg.exe','ffmpeg')
fp=resolve_binary('ffprobe-static/bin/win32/x64/ffprobe.exe','ffprobe')
def probe(p):
    return json.loads(sp.check_output([fp,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(p)]))
def shot(path,t,size):
    out=sp.check_output([ff,'-loglevel','error','-ss',str(t),'-i',str(path),'-frames:v','1','-vf','scale='+size,'-f','image2pipe','-vcodec','png','-'])
    return Image.open(io.BytesIO(out)).convert('RGB')
p=Path(sys.argv[1] if len(sys.argv)>1 else 'preview.mp4');e=Path('evidence');e.mkdir(exist_ok=True)
report=probe(p);v=next(s for s in report['streams'] if s['codec_type']=='video')
dimensions = (1920,1080) if p.stem=='parking_demo' else (960,540)
assert (v['width'],v['height'],v['codec_name'],v['avg_frame_rate'],int(v['nb_read_frames']),float(v['duration']))==(*dimensions,'h264','30/1',1350,45)
assert any(s['codec_type']=='audio' and s['codec_name']=='aac' for s in report['streams'])
(e/(p.stem+'-ffprobe.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
log=sp.run([ff,'-hide_banner','-i',str(p),'-vf','blackdetect=d=0.1:pix_th=0.04:pic_th=0.98','-an','-f','null','-'],capture_output=True,text=True,check=True)
assert 'black_start:' not in log.stderr
moments=[.15,2.8,5.55,9.4,10.05,13.6,16.4,17.72,17.8,21.65,24.7,26.95,28.15,30.2,32.7,36.65,39.5,41.8,42.9,44.55]
out=Image.new('RGB',(4*408,5*253),'#20252a');d=ImageDraw.Draw(out)
for i,t in enumerate(moments):
    x=i%4*408;y=i//4*253
    out.paste(shot(p,t,'400:225'),(x+4,y));d.text((x+9,y+228),f'{t:.2f} s',fill='white')
out.save(e/(p.stem+'-frames.jpg'),quality=94)
for n,frames in [('wait',75),('n01',105),('s08',120),('s02',120),('web-edit',420)]:
    assert int(probe(Path('assets')/(n+'.mp4'))['streams'][0]['nb_read_frames'])==frames
# Recover the filmed source rectangle from the same deterministic camera path.
node=resolve_binary('node/bin/node.exe','node')
sp.run([node,'-e',"const c=require('./web-camera.js');for(let f=840;f<1260;f++){if(JSON.stringify(c(f/30))!==JSON.stringify(c(28)))process.exit(1)}"],check=True)
samples=[(28.40,3.40),(29.80,4.80),(32.5,8.5),(36.5,71.5),(40.5,76.0),(41.9,77.4)]
poses=json.loads(sp.check_output([node,'-e',"const c=require('./web-camera.js');console.log(JSON.stringify(JSON.parse(process.argv[1]).map(c)))",json.dumps([t for t,_ in samples])]))
checks=[]
for (film,source),c in zip(samples,poses):
    dest=shot(p,film,'960:540')
    screen=(round(c['x']/2),round(c['y']/2),round((c['x']+c['w'])/2),round((c['y']+c['h'])/2))
    dest=dest.crop(screen)
    reference=shot(Path('source/operation.mov'),source,'1440:764')
    left,top,z=c['left'],c['top'],c['z']
    src=(left*1440,top*764,(left+1/z)*1440,(top+1/z)*764)
    reference=reference.resize(dest.size,Image.Resampling.BILINEAR,box=tuple(max(0,min((1440,764,1440,764)[i],v)) for i,v in enumerate(src)))
    inner=(14,10,dest.width-14,dest.height-10)
    mae=sum(ImageStat.Stat(ImageChops.difference(dest.crop(inner),reference.crop(inner))).mean)/3
    checks.append({'film_seconds':film,'original_seconds':source,'mean_absolute_rgb_error_0_to_255':round(mae,3)})
    assert mae<9,(film,mae)
(e/'original-mov-comparison.json').write_text(json.dumps(checks,indent=2))
# Compare the entire published result, including its stamped bay IDs, to decoded film pixels.
supplied=Image.open('assets/ncu-bev-detections.png').convert('RGB')
assert supplied.size==(1778,1125)
scale=1280/1826
x=540+19*scale
y=126+22*scale
photo_box=tuple(round(k) for k in (x,y,x+supplied.width*scale,y+supplied.height*scale))
result_checks=[]
clean=Image.open('assets/ncu-bev-rectangle.png').convert('RGB')
for seconds in (21.5,22.7,25,27.4):
    decoded=shot(p,seconds,'1920:1080').crop(photo_box)
    expected=(clean if seconds<22.78 else supplied).resize(decoded.size,Image.Resampling.LANCZOS)
    error=sum(ImageStat.Stat(ImageChops.difference(decoded,expected)).mean)/3
    assert error<9,(seconds,error)
    result_checks.append({'seconds':seconds,'mean_absolute_rgb_error':round(error,3)})
(e/'detection-photo-check.json').write_text(json.dumps({'photo_box':photo_box,'samples':result_checks},indent=2))
# Measure completion on the high-contrast bay annotations, independently of titles and camera.
size=(photo_box[2]-photo_box[0],photo_box[3]-photo_box[1])
initial=clean.resize(size,Image.Resampling.LANCZOS)
final=supplied.resize(size,Image.Resampling.LANCZOS)
changed=ImageChops.difference(initial,final).convert('L').point(lambda n:255 if n>42 else 0)
span=ImageStat.Stat(ImageChops.difference(initial,final),changed).mean
moments=(22.7,23.23,23.50,23.77,24.10,24.80)
progress=[]
sheet=Image.new('RGB',(3*448,2*310),'#111518')
draw=ImageDraw.Draw(sheet)
for i,t in enumerate(moments):
    sample=shot(p,t,'1920:1080').crop(photo_box)
    distance=ImageStat.Stat(ImageChops.difference(sample,final),changed).mean
    progress.append(round(1-sum(distance)/sum(span),3))
    x,y=(i%3)*448,(i//3)*310
    sheet.paste(sample.resize((440,278),Image.Resampling.LANCZOS),(x+4,y))
    draw.text((x+10,y+284),f'{t:.2f} s',fill='white')
assert progress[-1]-progress[0]>.65 and progress[3]>progress[1]+.12,progress
sheet.save(e/'bay-reveal.jpg',quality=93)
(e/'bay-reveal.json').write_text(json.dumps(dict(zip(moments,progress)),indent=2))
# Adjacent samples include the handoff, not only the settled states.
boundaries=[7.90,10.08,17.73,23.03,27.88,30.50,34,38,42.08]
contact=Image.new('RGB',(5*308,len(boundaries)*194),'#15191d');d=ImageDraw.Draw(contact)
for row,b in enumerate(boundaries):
    for col,off in enumerate([-.29,-.15,0,.15,.29]):
        t=b+off;x=col*308;y=row*194
        contact.paste(shot(p,t,'304:171'),(x,y))
        d.text((x+5,y+174),f'{t:.2f}s',fill='white')
contact.save(e/'transition-frames.jpg',quality=94)
print(f'Verified {dimensions} H.264, 30 fps, 1350 frames, 45 s. Checked 420 fixed camera poses and six MOV samples.')
