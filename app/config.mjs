import fs from 'node:fs';
import {parseEnv} from 'node:util';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawn} from 'node:child_process';
export const root=fileURLToPath(new URL('../',import.meta.url));
export const file=process.env.AST_CONFIG || path.join(root,'.env');
export const cfg=fs.existsSync(file)?parseEnv(fs.readFileSync(file,'utf8')):{};
export const data=path.resolve(process.env.AST_DATA || cfg.AST_DATA || path.join(root,'.data'));
export const python=process.env.AST_PYTHON || cfg.AST_PYTHON || path.join(root,'.synreal/runtime/.venv-openpi/bin/python');
fs.mkdirSync(data,{recursive:true,mode:0o700});
export const catalogPath=path.join(data,'catalog.json');
export const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const children=new Set();
function stopTree(pid,signal){try{process.kill(process.platform==='win32'?pid:-pid,signal)}catch{}}
for(const sig of ['SIGTERM','SIGINT'])process.once(sig,()=>{for(const pid of children)stopTree(pid,'SIGTERM');process.exit(sig==='SIGINT'?130:143)});
export function worker(args,log,signal) {
  return new Promise((ok,fail)=>{
    const fd=fs.openSync(log,'a',0o600);
    let child;
    try {child=spawn(python,[path.join(root,'scripts/local_native.py'),...args],{cwd:root,env:{...process.env,AST_MODEL_CONFIG:file,MUJOCO_GL:process.env.MUJOCO_GL||'egl'},stdio:['ignore',fd,fd],signal,detached:process.platform!=='win32'});}finally{fs.closeSync(fd)}
    let timer;
    const ownedPid=child.pid;
    if(child.pid){children.add(child.pid);timer=setTimeout(()=>stopTree(child.pid,'SIGKILL'),args[0]==='execute'?60*60*1000:10*60*1000);timer.unref();}
    child.once('close',()=>{clearTimeout(timer);children.delete(ownedPid)});
    child.once('error',fail);
    child.once('exit',(code,sig)=>code===0?ok():fail(Error('Native worker failed ('+(sig||code)+'); see '+path.basename(log))));
  });
}
export async function requestModel({system,input,schema,signal}) {
  if(!cfg.AGENT_API_KEY) throw Error('Set AGENT_API_KEY in .env, then restart.');
  const url=new URL(cfg.AGENT_API_BASE_URL || 'https://api.openai.com/v1');
  if(url.protocol!=='https:' && !(['localhost','127.0.0.1','[::1]'].includes(url.hostname)&&url.protocol==='http:'))throw Error('Use HTTPS or a loopback model endpoint.');
  const model=cfg.GENERATION_MODEL||cfg.AGENT_MODEL;
  const res=await fetch(url.href.replace(/\/$/,'')+'/responses',{method:'POST',redirect:'error',signal:signal?AbortSignal.any([signal,AbortSignal.timeout(150000)]):AbortSignal.timeout(150000),headers:{Authorization:'Bearer '+cfg.AGENT_API_KEY,'Content-Type':'application/json'},body:JSON.stringify({model,store:false,reasoning:{effort:cfg.AGENT_REASONING_EFFORT||'medium'},max_output_tokens:8000,input:[{role:'system',content:system},{role:'user',content:JSON.stringify(input)}],text:{format:{type:'json_schema',name:'robot_task',strict:true,schema:explicitTypes(schema)}}})});
  if(!res.ok)throw Error('Model provider returned HTTP '+res.status+'. Check model access, quota and Responses API compatibility.');
  const result=await res.json();
  const text=result.output?.flatMap(x=>x.content||[]).filter(x=>x.type==='output_text').map(x=>x.text).join('');
  if(!text||result.status==='incomplete')throw Error('Model did not return a complete structured response.');
  return {text,identity:{model:result.model||model,responseId:result.id}};
}
function explicitTypes(v) {
  if(Array.isArray(v))return v.map(explicitTypes);
  if(!v||typeof v!=='object')return v;
  const o=Object.fromEntries(Object.entries(v).map(([k,x])=>[k,explicitTypes(x)]));
  if(o.enum&&!o.type && o.enum.length)o.type=typeof o.enum[0]==='number'?'integer':typeof o.enum[0];
  return o;
}
