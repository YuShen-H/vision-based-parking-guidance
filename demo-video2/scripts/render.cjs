const fs=require('node:fs'),path=require('node:path');
const {spawnSync}=require('node:child_process');
const {createRequire}=require('node:module');
const deps=createRequire(path.resolve(fs.existsSync('node_modules/hyperframes')?'package.json':'../demo-video/package.json'));
const mode=process.argv[2]||'preview';
if(!['preview','check','final'].includes(mode))throw Error('Use preview, check, or final.');
require('./build.cjs');
const stage=path.resolve('.render-scene');
const html=fs.readFileSync('index.html','utf8');
for(const name of new Set(['index.html',...Array.from(html.matchAll(/src="((?:assets|vendor)\/[^"]+)"/g),m=>m[1])])){
 const dest=path.join(stage,name);fs.mkdirSync(path.dirname(dest),{recursive:true});fs.copyFileSync(name,dest);
}
const exe=process.env.CHROME_PATH||['C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(fs.existsSync);
const ff=deps('ffmpeg-static'),probe=deps('ffprobe-static').path;
const env={...process.env,HYPERFRAMES_FFMPEG_PATH:ff,HYPERFRAMES_FFPROBE_PATH:probe,PATH:[path.dirname(ff),path.dirname(probe),path.dirname(process.execPath),process.env.PATH].join(path.delimiter)};
if(exe)env.HYPERFRAMES_BROWSER_PATH=exe;
const cli=path.join(path.dirname(deps.resolve('hyperframes/package.json')),'bin/hyperframes.mjs');
if(mode==='check'){
 const result=spawnSync(process.execPath,[cli,'check',stage,'--json'],{env,encoding:'utf8',maxBuffer:16*1024*1024});
 fs.writeFileSync('evidence/check.json',result.stdout||'');process.exit(result.status??1);
}
const args=[cli,'render',stage,'--fps','30','--workers','2','--quality',mode==='preview'?'looks':'delivery','--output',path.resolve(mode==='preview'?'preview.mp4':'parking_demo.mp4')];
if(mode==='final')args.push('--resolution','1080p');
const result=spawnSync(process.execPath,args,{env,stdio:'inherit'});process.exit(result.status??1);
