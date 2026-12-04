/* Quantities are in full-resolution design pixels. The GSAP clock owns every visual state. */
const ctx=document.querySelector('#visual').getContext('2d');

const bg='#050607',white='#f6f7f9',blue='#98c9f3',grey='#9ca7b0';
const clamp=x=>Math.max(0,Math.min(1,x));
function ease(a,b,t){const x=clamp((t-a)/(b-a));return x*x*(3-2*x);}
const lerp=(a,b,u)=>a+(b-a)*u;
function opacity(v,fn){if(v<=0)return;ctx.save();ctx.globalAlpha*=clamp(v);fn();ctx.restore();}
function txt(s,x,y,sz,weight=600,color=white,align='left'){
 ctx.fillStyle=color;ctx.font=weight+' '+sz+'px "Segoe UI",Arial,sans-serif';ctx.textAlign=align;ctx.textBaseline='alphabetic';ctx.fillText(s,x,y);
}
function line(points,col,width=2){ctx.beginPath();for(const [i,[x,y]] of points.entries()){if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);}ctx.strokeStyle=col;ctx.lineWidth=width;ctx.lineJoin='round';ctx.lineCap='round';ctx.stroke();}
function dot(x,y,r,c){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();}
function rect(x,y,w,h,r,fill,stroke){ctx.beginPath();ctx.roundRect(x,y,w,h,r);if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.5;ctx.stroke();}}
function base(c=bg){ctx.fillStyle=c;ctx.fillRect(0,0,1920,1080);}
const order=['green','water','parking','road','path','building'];
const shapes=order.flatMap(k=>campusFeatures.filter(f=>f.layer===k)).map(f=>{
 const p=new Path2D();f.points.forEach(([x,y],i)=>i?p.lineTo(x,y):p.moveTo(x,y));if(f.closed)p.closePath();
 const pts=f.points.slice(0,-1);return {...f,p,m:pts.reduce((a,q)=>[a[0]+q[0]/pts.length,a[1]+q[1]/pts.length],[0,0])};
});
const fill={green:'#16201f',water:'#21313b',parking:'#2c3c49',road:'#3a444c',path:'#252e35',building:'#3d4853'};
function campus(t){
 const u=ease(4.8,7.7,t),{k,cx,cy}=mapPose(t);

 ctx.save();ctx.translate(cx,cy);ctx.scale(k,k);
 for(const f of shapes){
  if(f.closed){if(f.layer==='building'){ctx.save();ctx.translate(2.8,4.2);ctx.fillStyle='#101417';ctx.fill(f.p);ctx.restore();}
   ctx.fillStyle=f.id==='268846331'&&t>5.35?'#46789e':fill[f.layer];ctx.fill(f.p);
   ctx.strokeStyle=f.layer==='building'?'#53616d':f.layer==='parking'?'#5f788d':'#29353c';ctx.lineWidth=.8;ctx.stroke(f.p);
  }else{ctx.strokeStyle=fill[f.layer];ctx.lineWidth=f.layer==='road'?4.5:f.layer==='path'?1.75:1;ctx.stroke(f.p);}
 }
 ctx.restore();
 let fade=ctx.createLinearGradient(110,0,1120,0);fade.addColorStop(0,bg);fade.addColorStop(.35,'rgba(5,6,7,.98)');fade.addColorStop(1,'rgba(5,6,7,0)');ctx.fillStyle=fade;ctx.fillRect(0,0,1120,1080);
 [['268561938','Engineering V'],['202690551','East campus'],['268846331','Science Building II']].forEach(([id,name],i)=>{
  const f=shapes.find(s=>s.id===id),sel=i===2;
  const a=ease(.45+i*.45,1.15+i*.45,t)*(sel?1:1-u)*(1-ease(7.36,7.68,t));
  if(!f||a<.01)return;
  const x=cx+k*f.m[0],y=cy+k*f.m[1];
  opacity(a,()=>{ctx.save();ctx.translate(cx,cy);ctx.scale(k,k);ctx.strokeStyle=sel?blue:'#8f9fac';ctx.lineWidth=(sel?3.5:2.2)/k;ctx.stroke(f.p);ctx.restore();
   dot(x,y,sel?7:4,sel?blue:'#bdc9cf');const lx=Math.min(x+38,1660),ly=y-47;
   line([[x,y],[lx,ly],[lx+17,ly]],'#97aec0',1.7);
   txt(name,lx+21,ly+7,sel?28:22,600,sel?white:'#c0cbd3');
   if(sel)opacity(ease(4.65,5.03,t)*(1-ease(5.86,6.23,t)),()=>{
    const click=ease(4.78,5.47,t),ax=x+lerp(210,0,click),ay=y+lerp(104,0,click);
    ctx.save();ctx.translate(ax,ay);ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(8,33);ctx.lineTo(14,21);ctx.lineTo(28,21);ctx.closePath();ctx.fillStyle=white;ctx.fill();ctx.strokeStyle=bg;ctx.lineWidth=2;ctx.stroke();ctx.restore();
    if(t>5.47){const q=ease(5.47,6.23,t);ctx.beginPath();ctx.arc(x,y,12+q*39,0,6.3);ctx.strokeStyle='rgba(152,201,243,'+(1-q)+')';ctx.stroke();}
   });
  });
 });
}


// One photographic surface persists from the mapped lot through the two-camera shot.
const el=id=>document.getElementById(id);
const pen=el('ink').getContext('2d');
const lot=shapes.find(f=>f.id==='268846331');
const mixPoint=(a,b,u)=>a.map((n,i)=>lerp(n,b[i],u));
const px=n=>n.toFixed(3)+'px';
const degrees=n=>n*Math.PI/180;
function mapPose(t){
 const drift=ease(0,7.6,t),select=ease(4.84,7.62,t),dive=ease(7.64,8.20,t);
 return {k:(1.57+.36*drift+2.4*select)*Math.pow(6.4,dive),cx:1283-55*select-238*dive,cy:464+65*select+12*dive};
}
function style(node,attrs){Object.assign(node.style,attrs);}
function blur(t,a,b,peak){
 const phase=clamp((t-a)/(b-a));return peak*Math.sin(Math.PI*phase)**2;
}
function gate(node,active){node.style.display=active?'block':'none';}
function plane(node,p,radius,smear){
 const [x,y,w,h,turn,tip]=p;
 style(node,{width:px(w),height:px(h),left:px(x-w/2),top:px(y-h/2),
  transform:'perspective(1700px) rotateY('+turn+'deg) rotateX('+tip+'deg)',
  borderRadius:px(radius),filter:smear>.04?'blur('+px(smear)+')':'none'});
}
function portal(t){
 const {k,cx,cy}=mapPose(t),unfold=ease(7.64,8.20,t);
 const ends=[[0,0],[0,1080],[1920,1080],[1920,0]];
 const points=lot.points.slice(0,4).map(([x,y],i)=>mixPoint([cx+x*k,cy+y*k],ends[i],unfold));
 const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
 const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y;
 const rear=el('cardRear');
 plane(rear,[x+w/2,y+h/2,w,h,0,0],0,blur(t,7.64,8.2,1.2));
 rear.style.clipPath='polygon('+points.map(q=>((q[0]-x)/w*100)+'% '+((q[1]-y)/h*100)+'%').join(',')+')';
 // Draw the same OSM polygon as a photographic rim as the lens descends.
 pen.beginPath();points.forEach(([x,y],i)=>i?pen.lineTo(x,y):pen.moveTo(x,y));pen.closePath();
 pen.strokeStyle='rgba(178,216,246,'+((1-unfold)*.92)+')';pen.lineWidth=3;pen.stroke();
}
const BEV_RATIO=1164/1826;
const yellow={rear:[.826,.540],front:[.170,.517],bev:[.818,.525]};
const pivot=[1105,525];
function anchoredCard(size,a,turn,tip,which){
 const [w,h]=size,iw=which==='rear'?1498:1448,ih=which==='rear'?1050:1086;
 const fit=Math.max(w/iw,h/ih);
 const dx=a[0]*iw*fit-(iw*fit-w)*.5-w*.5;
 const dy=a[1]*ih*fit-(ih*fit-h)*.64-h*.5;
 const yaw=degrees(turn),pitch=degrees(tip),depth=dy*Math.sin(pitch)*Math.cos(yaw)-dx*Math.sin(yaw);
 const q=1700/(1700-depth);
 return [pivot[0]-q*(dx*Math.cos(yaw)+dy*Math.sin(pitch)*Math.sin(yaw)),pivot[1]-q*dy*Math.cos(pitch),w,h,turn,tip];
}
function cameraCards(t){
 const retreat=ease(9.80,10.38,t),arcing=ease(10.38,17.04,t),close=ease(17.26,17.84,t);
 const left=[535+23*arcing,475+24*arcing,855+30*arcing,596,15-3*arcing,3],
 right=[1402-23*arcing,529-17*arcing,821+21*arcing,592,-17+3*arcing,-2];
 const rear=mixPoint(mixPoint([960,540,1920,1080,0,0],left,retreat),anchoredCard([1090,736],yellow.rear,22,5,'rear'),close);
 const front=mixPoint(mixPoint([2010,515,690,510,-65,-4],right,retreat),anchoredCard([780,535],yellow.front,-29,5,'front'),close);
 const smear=blur(t,9.80,10.38,1.4)+blur(t,17.26,17.84,1.8);
 plane(el('cardRear'),rear,retreat*20,smear);el('cardRear').style.clipPath='none';
 plane(el('cardFront'),front,20,smear);
}
function groundPose(t){
 const settle=ease(17.84,20.5,t),tilt=ease(27.52,27.85,t)*(1-ease(27.85,28.1,t));
 const zoom=1840,w=lerp(zoom,1280,settle),h=w*BEV_RATIO;
 return {x:lerp(pivot[0]-zoom*yellow.bev[0],540,settle),y:lerp(pivot[1]-zoom*BEV_RATIO*yellow.bev[1],126,settle),w,h,tilt:tilt*16};
}
// Choreography over the two registered stills. Each outline uses its measured corners.
const motion=el('bayMotion').getContext('2d');
const revealStart=22.78, revealEnd=24.72;
const bays=detectionSlots.map(slot=>{
 const q=slot.quad;
 const cx=q.reduce((sum,p)=>sum+p[0],0)/4,cy=q.reduce((sum,p)=>sum+p[1],0)/4;
 // A broad diagonal wave. Several bays in different rows are active together.
 const band=Math.min(6,Math.floor(7*(.74*cx/1778+.26*cy/1125)));
 const start=revealStart+.185*band+.085*(cy/1125);
 const clip=new Path2D();
 q.forEach(([x,y],i)=>{
  const dx=x-cx,dy=y-cy,k=1+7/Math.hypot(dx,dy);
  if(i===0)clip.moveTo(cx+dx*k,cy+dy*k);else clip.lineTo(cx+dx*k,cy+dy*k);
 });
 clip.closePath();
 return {q,clip,start,available:slot.occupancy==='empty'};
});
function drawCorner(q,corner,progress,color){
 const a=q[corner],b=q[(corner+1)%4],c=q[(corner+2)%4];
 const first=Math.hypot(b[0]-a[0],b[1]-a[1]);
 const second=Math.hypot(c[0]-b[0],c[1]-b[1]);
 const distance=progress*(first+second);
 const tip=distance<=first?mixPoint(a,b,distance/first):mixPoint(b,c,(distance-first)/second);
 motion.beginPath();motion.moveTo(...a);
 if(distance>first)motion.lineTo(...b);
 motion.lineTo(...tip);
 motion.strokeStyle=color;motion.lineWidth=3.8;motion.stroke();
 motion.beginPath();motion.arc(...tip,2.8,0,2*Math.PI);
 motion.fillStyle='#edffff';motion.fill();
}
function revealDetection(t){
 const active=t>=revealStart&&t<revealEnd;
 gate(el('resultPhoto'),t>=revealEnd);
 gate(el('bayMotion'),active);
 if(!active)return;
 motion.clearRect(0,0,1778,1125);
 for(const {q,clip,start,available} of bays){
  if(t<=start)continue;
  const trace=ease(start,start+.48,t);
  const stamp=ease(start+.23,start+.68,t);
  motion.save();
  motion.clip(clip);
  if(stamp>0){
   motion.globalAlpha=stamp;
   motion.drawImage(el('resultPhoto'),0,0);
  }
  const glow=1-ease(start+.31,start+.65,t);
  if(glow>0){
   motion.globalAlpha=glow;
   motion.lineJoin='round';motion.lineCap='round';
   motion.shadowColor=available?'#86f7cc':'#ffc1b0';motion.shadowBlur=6;
   const color=available?'#b7ffe0':'#ffcbbe';
   drawCorner(q,0,trace,color);drawCorner(q,2,trace,color);
  }
  motion.restore();
 }
}
function floorAt(t){
 const pose=groundPose(t),{x,y,w,h,tilt}=pose;
 const open=ease(17.47,18.03,t);
 revealDetection(t);
 // Reveal an already rendered still at the shared road marking, with no interpolated output pixels.
 style(el('groundReveal'),{clipPath:open<1?'circle('+px(2200*open)+' at '+px(pivot[0])+' '+px(pivot[1])+')':'none',backgroundColor:t<27.5?bg:'transparent'});
 style(el('ground'),{left:px(x),top:px(y),width:px(w),height:px(h),
  transform:'perspective(1700px) rotateX('+tilt+'deg)',opacity:String(1-ease(27.68,28.08,t)),
  filter:'blur('+px(blur(t,17.49,18.03,.85))+')'});
}
function groundPoint(p,pose){
 const dx=(p[0]/1826-.5)*pose.w,dy=(p[1]/1164-.5)*pose.h,a=degrees(pose.tilt);
 const q=1700/(1700-dy*Math.sin(a));
 return [pose.x+pose.w/2+dx*q,pose.y+pose.h/2+dy*Math.cos(a)*q];
}
// The original MOV uses a scaled SVG viewBox. Measured in the 2880×1528 capture.
function sitePoint(p,c){
 const u=(55.7+1.115*p[0])/2880,v=(184.25+1.115*p[1])/1528;
 return [c.x+(u-c.left)*c.z*c.w,c.y+(v-c.top)*c.z*c.h];
}
function bayTraces(t){
 const p=groundPose(t),c=webCamera(t),travel=ease(27.59,28.15,t);
 const alpha=ease(27.59,27.75,t)*(1-ease(28.01,28.18,t));
 for(const s of parkingSite.slots){
  const mid=s.quad.reduce((v,pt)=>[v[0]+pt[0]/4,v[1]+pt[1]/4],[0,0]);
  const outline=s.quad.map(pt=>mixPoint(groundPoint(pt,p),sitePoint(mixPoint(mid,pt,.90),c),travel));
  pen.save();pen.globalAlpha=alpha;pen.lineJoin='round';pen.lineCap='round';pen.lineWidth=2.7;
  const open=s.occupancy==='empty';pen.strokeStyle=open?'#73e6a4':'#ff8b82';pen.fillStyle=open?'rgba(63,188,115,.12)':'rgba(219,80,70,.10)';
  pen.beginPath();pen.moveTo(...outline[0]);
  for(const [x,y] of outline.slice(1))pen.lineTo(x,y);
  pen.closePath();pen.fill();pen.stroke();pen.restore();
 }
}
function screen(t){
 const c=webCamera(t),reveal=ease(27.68,28.20,t);
 // The map appears under the traveling footprints; the real video takes over on its first frame.
 style(el('application'),{left:px(c.x),top:px(c.y),width:px(c.w),height:px(c.h),
  clipPath:reveal<1?'circle('+px(2100*reveal)+' at 30% 48%)':'none'});
 el('screenLayer').style.filter='blur('+px(blur(t,42,42.6,.75))+')';
 el('appFirst').style.opacity=t<28?'1':'0';el('appLast').style.opacity=t>=42?'1':'0';
}
function label(text,x,y,size,color,alpha=1,weight=600,align='left'){
 if(alpha<=0)return;pen.save();pen.globalAlpha=alpha;pen.font=weight+' '+size+'px "Segoe UI",Arial,sans-serif';
 pen.fillStyle=color;pen.textAlign=align;pen.textBaseline='alphabetic';pen.fillText(text,x,y);pen.restore();
}
function scrim(amount){if(amount<=0)return;const gr=pen.createLinearGradient(0,694,0,1080);gr.addColorStop(0,'transparent');gr.addColorStop(1,'rgba(0,0,0,'+amount+')');pen.fillStyle=gr;pen.fillRect(0,690,1920,390);}
function titles(t){
 const show=(a,b)=>ease(a,a+.20,t)*(1-ease(b-.20,b,t));
 if(t<5){
  const a=1-ease(4.8,5,t),d=ease(0,5,t);
  ['AI-Powered','Campus Parking','Guidance'].forEach((s,i)=>label(s,73+14*d,420+118*i-12*d,106,i===2?blue:white,a,645));
 }else if(t<10){
  const u=ease(7.6,8.20,t),y=lerp(715,930,u),a=show(5,10);
  scrim(u*.66*(1-ease(9.8,10.38,t)));label('Science Building II Parking',72+18*u,y,lerp(62,77,u),white,a,630);
 }else if(t<15){
  const drift=ease(10,15,t),a=show(10,15);
  label('Multi-Camera Vision',86+32*drift,964-15*drift,92,white,a,635);
  const b=show(10.18,14.96);label('Rear view',136+22*drift,821,26,grey,b,480);label('Front view',1041-22*drift,869,26,grey,b,480);
 }else if(t<23){
  // Let the marking carry the edit. Place the incoming title in the margin the camera uncovers.
  if(t<17.57){
   const a=ease(15,15.2,t)*(1-ease(17.27,17.53,t)),lift=12*ease(17.26,17.84,t);
   label('See the whole picture.',90,927-lift,78,white,a,620);
   label('Input views',92,991-lift,26,grey,a,480);
  }else{
   const margin=groundPose(t).x,arrive=ease(19.76,20.28,t);
   const a=arrive*(1-ease(22.80,23,t)),x=76+13*arrive;
   pen.save();pen.beginPath();pen.rect(0,0,Math.max(0,margin-18),1080);pen.clip();
   label('See the',x,428,77,white,a,620);label('whole picture.',x,519,70,blue,a,625);
   label('Fused RGB',x+3,583,26,grey,a,480);pen.restore();
  }
 }else if(t<28){
  const a=show(23,28),lift=14*(1-ease(23,23.48,t));
  label('AI-Based Parking',78,298+lift,51,white,a);label('Occupancy Detection',78,366+lift,47,white,a);
  label(String(parkingSite.slots.length),69,568+lift,147,white,a);label('total bays',82,621,32,grey,a,450);
  const b=a*(1-ease(25.8,26.17,t));
  label('11   Available',83,731,39,'#81d9a7',b);label('28   Occupied',83,802,39,'#f0978c',b);
 }else if(t<42){
  const a=show(28,42),cx=webCamera(t);
  label('Find your space.',cx.x+7,cx.y-26,59,white,a,625);
 }else{
  const c=webCamera(t),arrive=ease(42,42.6,t);
  if(t<43.55){
   const a=1-ease(43.37,43.55,t);
   pen.save();pen.beginPath();pen.rect(0,0,Math.max(0,c.x-28),1080);pen.clip();
   label('Vision-Based',78+13*arrive,lerp(150,506,arrive),79,white,a,640);
   label('Parking Guidance',78+13*arrive,lerp(240,605,arrive),83,white,a,640);pen.restore();
  }else{
   const a=ease(43.55,43.77,t),d=ease(43.55,45,t);
   label('Smarter parking for',87+6*d,508,65,white,a,590);label('a better campus life.',87+6*d,598,65,blue,a,590);
  }
 }
 if(t<8.1){
  const a=1-ease(7.63,8.10,t);
  label('National Central University',84,969,25,grey,a,460);
  label('© OpenStreetMap contributors  ·  openstreetmap.org/copyright',1840,1041,20,grey,a,420,'right');
 }
}
function paint(t){
 base();pen.clearRect(0,0,1920,1080);
 if(t<=8.22)campus(t);
 const rear=t>=7.48&&t<18.04,front=t>=9.8&&t<18.04,ground=t>=17.47&&t<28.18;
 gate(el('cardRear'),rear);gate(el('cardFront'),front);gate(el('groundReveal'),ground);
 gate(el('application'),t>=27.68);gate(el('statistics'),t>=26&&t<28);
 if(rear){if(t<8.20)portal(t);else cameraCards(t);}
 if(ground)floorAt(t);
 if(t>=27.59&&t<28.18)bayTraces(t);
 if(t>=26&&t<28){const a=ease(26,26.30,t)*(1-ease(27.65,27.95,t));style(el('statistics'),{left:'78px',top:'654px',width:'298px',height:'314px',clipPath:'inset('+((1-a)*100)+'% 0 0 0 round 12px)'});}
 if(t>=27.68)screen(t);
 titles(t);
}
const playhead={seconds:0},tl=gsap.timeline({paused:true});
tl.to(playhead,{seconds:45,duration:45,ease:'none',onUpdate:()=>paint(playhead.seconds)},0);
window.__timelines=window.__timelines||{};window.__timelines.parking2=tl;
window.__hf=window.__hf||{};window.__hf.buildReady=Promise.all([...document.images].map(im=>im.decode())).then(()=>paint(playhead.seconds));paint(0);

