"""Editorial masks and real-time-length source trims only. Run in demo-video2."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import json,subprocess,shutil
A=Path('assets')
S=Path('source')
# Coordinates from inspected review copies. Blur the bumper regions at both ends of the car rows.
rows={
 'front':(833,[
 (136,549),(198,549),(261,551),(326,552),(390,552),(445,552),(505,551),(561,553),
 (152,229),(210,238),(254,242),(298,244),(339,244),(384,246),(565,244),
 (248,369),(315,379),(389,382),(456,386),(530,388),(601,391),
 (327,330),(385,333),(450,338),(524,343),(661,345),(55,264),(58,297)]),
 'rear':(892,[
 (85,527),(388,527),(473,528),(550,527),(630,526),(707,525),(780,525),
 (337,227),(378,226),(416,229),(458,228),(494,227),(531,228),(579,226),(620,228),
 (227,348),(374,353),(444,355),(507,354),(586,355),(309,300),(373,301),(440,304),(501,308),(574,310),(654,316),(808,317),(822,351)]),
 'bev':(900,[(201,537),(434,538),(495,537),(550,536),(612,536),(670,533),(730,538),
 (301,98),(350,99),(400,98),(450,96),(499,95),(548,95),(599,95),(652,95),
 (238,320),(379,329),(445,334),(513,333),(581,335),(298,239),(367,241),(427,246),(498,247),(572,250),(651,260),(815,273),(822,325)])}
outline=[(7,37),(750,13),(840,106),(897,205),(897,251),(873,338),(835,446),(804,465),(749,562),(174,562),(153,552),(7,282)]
def editorial(name):
 im=Image.open(S/(name+'.png')).convert('RGB')
 kind='bev' if name=='detections' else name
 ref,points=rows[kind];scale=im.width/ref
 privacy=Image.new('L',im.size);d=ImageDraw.Draw(privacy)
 for x,y in points:
  # Generous soft-edged local masks accommodate oblique bumpers and small perspective differences.
  d.ellipse(tuple(round(i*scale) for i in (x-16,y-9,x+16,y+9)),fill=255)
 privacy=privacy.filter(ImageFilter.GaussianBlur(1.2*scale))
 im=Image.composite(im.filter(ImageFilter.GaussianBlur(9*scale)),im,privacy)
 if kind=='bev':
  mask=Image.new('L',im.size);ImageDraw.Draw(mask).polygon([(round(x*scale),round(y*scale)) for x,y in outline],fill=255)
  im.putalpha(mask.filter(ImageFilter.GaussianBlur(.65*scale)))
 im.save(A/(name+'.png'))
for name in ['front','rear','bev','detections']:editorial(name)

ff=next((str(p.resolve()) for p in [Path('node_modules/ffmpeg-static/ffmpeg.exe'),Path('../demo-video/node_modules/ffmpeg-static/ffmpeg.exe')] if p.exists()),'ffmpeg')
# 30 fps in/out frames from the MOV on its original presentation clock.
cuts=[('stats',0,60),('wait',3,75),('n01',6.5,105),('s08',69,120),('s02',73.5,120)]
for key,start,frames in cuts:
 args=[ff,'-loglevel','error','-y','-ss',str(start),'-i',str(S/'operation.mov'),'-an','-vf','fps=30','-frames:v',str(frames),'-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(A/(key+'.mp4'))]
 subprocess.run(args,check=True)
# Preserve the entire top-right status badge and statistic panel in a single continuous source crop.
subprocess.run([ff,'-loglevel','error','-y','-i',str(A/'stats.mp4'),'-vf','crop=760:800:2120:0','-an','-c:v','libx264','-crf','14',str(A/'stats-panel.mp4')],check=True)
lines='\n'.join("file '"+k+".mp4'" for k,_,_ in cuts[1:])
(A/'edit.ffconcat').write_text(lines+'\n',encoding='ascii')
subprocess.run([ff,'-loglevel','error','-y','-f','concat','-safe','0','-i',str(A/'edit.ffconcat'),'-an','-c:v','copy','-movflags','+faststart',str(A/'web-edit.mp4')],check=True)
subprocess.run([ff,'-loglevel','error','-y','-ss','13.60','-i',str(A/'web-edit.mp4'),'-frames:v','1','-q:v','2',str(A/'site-end.jpg')],check=True)
subprocess.run([ff,'-loglevel','error','-y','-ss','3','-i',str(S/'operation.mov'),'-frames:v','1',str(A/'site-in.png')],check=True)
subprocess.run([ff,'-loglevel','error','-y','-ss','13.966667','-i',str(A/'web-edit.mp4'),'-frames:v','1','-q:v','2',str(A/'site-last.jpg')],check=True)
print('Photo masks and original MOV selections ready.')
