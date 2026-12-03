import {candidates,sampleNine} from './sampler.js';

export function makePlan(manifest,finishes,tops,instruction){
 const styles=manifest.styles.flatMap(top=>['native',...Object.keys(finishes)].map(cab=>`${top}/${cab}`));
 const pool=candidates(manifest.records,()=>styles,instruction);
 const dark=row=>tops[row.style.split('/')[0]].tone==='dark';
 const preferred=sampleNine(pool,Math.random,dark);
 const deps=row=>{
  const f=manifest.boardFixtures?.[row.layout],[top,cab]=row.style.split('/');
  return ['mesh:'+row.layout,'mesh:'+row.object,'map:'+tops[top].file,
   ...(cab==='native'?[]:['map:'+finishes[cab].file]),...(f?.target===row.target?['mesh:'+f.asset]:[])];
 };
 const keys=new Set(preferred.flatMap(deps));
 // Fallback configurations cannot expand the download budget or relax the instruction.
 const compatible=pool.map(row=>({row,needs:deps(row)})).filter(c=>c.needs.every(k=>keys.has(k)));
 return {instruction,preferred,keys,compatible,dark};
}

export function readyNine(plan,load,clips,intro){
 const {preferred,keys,compatible,dark}=plan,ready=new Set();
 let remaining=keys.size,open=false,done=false,lastError,coalesce;
 return new Promise((resolve,reject)=>{
  function finish(callback,value){done=true;clearTimeout(coalesce);callback(value)}
  function check(useAvailable=false){
   if(!open||done)return;
   if(ready.size===keys.size&&preferred.every(r=>clips[r.motion]))return finish(resolve,preferred);
   const rows=compatible.filter(c=>clips[c.row.motion]&&c.needs.every(k=>ready.has(k))).map(c=>c.row);
   if(rows.length>=9){
    // Coalesce near-simultaneous loads so the diverse preferred batch normally wins.
    if(remaining&&!useAvailable){coalesce??=setTimeout(()=>check(true),120);return}
    const batch=sampleNine(rows,Math.random,dark);if(batch.length===9)return finish(resolve,batch);
   }
   if(!remaining)finish(reject,lastError||Error('Fewer than nine compatible scenes are available.'));
  }
  for(const key of keys)load(key).then(()=>ready.add(key),e=>{lastError=e}).then(()=>{remaining--;check()});
  Promise.all([load('mesh:arm'),load('mesh:arm-mini'),intro]).then(()=>{open=true;check()},e=>finish(reject,e));
 });
}
