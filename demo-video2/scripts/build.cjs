const fs=require('node:fs');
const path=require('node:path');
const {createRequire}=require('node:module');
const deps=createRequire(path.resolve(fs.existsSync('node_modules/three')?'package.json':'../demo-video/package.json'));
const THREE=deps('three');
const geo=JSON.parse(fs.readFileSync('assets/campus.geojson'));
const camera=new THREE.OrthographicCamera(-1,1,1,-1,.1,2000);
camera.position.z=800;camera.updateMatrixWorld();
const project=([x,y])=>{
 const p=new THREE.Vector3((x-121.192391)*111320*Math.cos(24.970456*Math.PI/180),(y-24.970456)*110900,0).project(camera);
 return [+p.x.toFixed(2),+(-p.y).toFixed(2)];
};
const map=geo.features.map(f=>({id:f.id,layer:f.properties.layer,closed:f.geometry.type==='Polygon',points:(f.geometry.type==='Polygon'?f.geometry.coordinates[0]:f.geometry.coordinates).map(project)}));
const read=p=>fs.readFileSync(p,'utf8');
const stage=`<canvas id="visual" width="1920" height="1080"></canvas>
<div id="application"><div id="screenLayer"><img id="appFirst" src="assets/site-in.png" alt=""><video id="website" class="clip" data-start="28" data-duration="14" data-track-index="2" src="assets/web-edit.mp4" muted preload="auto"></video><img id="appLast" src="assets/site-last.jpg" alt=""></div></div>
<div id="cardFront" class="plane"><img src="assets/front.png" alt=""></div>
<div id="cardRear" class="plane"><img src="assets/rear.png" alt=""></div>
<div id="groundReveal"><div id="ground"><img id="fusionPhoto" src="assets/ncu-bev-rectangle.png" alt=""><img id="resultPhoto" src="assets/ncu-bev-detections.png" alt=""><canvas id="bayMotion" width="1778" height="1125"></canvas></div></div>
<div id="statistics"><video id="statsClip" class="clip" data-start="26" data-duration="2" data-track-index="1" src="assets/stats-panel.mp4" muted preload="auto"></video></div>
<canvas id="ink" width="1920" height="1080"></canvas>`;
fs.writeFileSync('index.html',`<!doctype html><html lang="en"><head><meta charset="utf-8"><link rel="icon" href="data:,"><title>Campus Parking Guidance</title><style>${read('style.css')}</style><script src="vendor/gsap.min.js"></script></head><body><main id="film" data-composition-id="parking2" data-width="960" data-height="540" data-fps="30" data-duration="45"><div id="design">${stage}</div><audio id="music" class="clip" data-start="0" data-duration="45" data-track-index="3" data-volume="0.74" src="assets/score.wav"></audio></main><script>${read('source/site-data.js')}
const campusFeatures=${JSON.stringify(map)};
const detectionSlots=${JSON.stringify(JSON.parse(read('assets/ncu-bev-predictions.json')).slots)};
${read('web-camera.js')}
${read('composition.js')}</script></body></html>`);
