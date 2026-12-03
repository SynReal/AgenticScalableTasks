import {makePlan} from './scene-plan.js';

async function asset(file){const r=await fetch('assets/'+file);if(!r.ok)throw Error(`Cannot load ${file}`);return r}
export const jsonAsset=file=>asset(file).then(r=>r.json());
export async function unpack(file){const r=await asset(file);return new Response(r.body.pipeThrough(new DecompressionStream('gzip')))}
export function readMesh(id){return {meta:jsonAsset(id+'.json'),bin:unpack(id+'.mesh-v1.bin.gz').then(r=>r.arrayBuffer())}}
export function readImage(file){const image=new Image();image.src='assets/'+file;return image.decode().then(()=>image)}

export function loadReplayData(instruction){
 // Start these in parallel with the renderer import, not after the entire motion table.
 const planAndStart=Promise.all([jsonAsset('manifest.json'),jsonAsset('finishes.json'),jsonAsset('worktops.json')]).then(([manifest,finishes,tops])=>{
  const plan=makePlan(manifest,finishes,tops,instruction),meshes=new Map(),images=new Map();
  if(plan.preferred.length)for(const key of new Set(['mesh:arm','mesh:arm-mini',...plan.keys])){
   const [kind,id]=key.split(':');
   // The renderer consumes these exact promises. Attach a rejection handler now
   // in case a request fails before the engine is ready to take ownership.
   if(kind==='mesh'){const raw=readMesh(id);Promise.all([raw.meta,raw.bin]).catch(()=>{});meshes.set(id,raw)}
   else{const image=readImage(id);image.catch(()=>{});images.set(id,image)}
  }
  return {manifest,finishes,tops,plan,meshes,images};
 });
 return Promise.all([planAndStart,unpack('clips.json.gz').then(r=>r.json())]).then(([data,clips])=>({...data,clips}));
}
