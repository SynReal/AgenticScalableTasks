import fs from 'node:fs';
import path from 'node:path';
import {randomUUID,createHash} from 'node:crypto';
import {DatabaseSync} from 'node:sqlite';
import {data,catalogPath,read,worker,requestModel,cfg} from './config.mjs';
import {planner,officialConstructionCandidate} from './plan.mjs';
import {evaluateConstructionTargets} from '../server/taskComposition/constructionTargets.mjs';
import {measureConstructionDiversity,diversityAddsCoverage} from '../server/taskComposition/constructionDiversity.mjs';
import {sceneKey} from '../server/taskComposition/savedTaskScenes.mjs';

const lease=new DatabaseSync(path.join(data,'writer-lock.sqlite'));
try{lease.exec('BEGIN EXCLUSIVE')}catch{throw Error('Another Add Task process already owns this data directory.')}
const db=new DatabaseSync(path.join(data,'workspace.sqlite'));
db.exec("PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS rows(id TEXT PRIMARY KEY, kind TEXT NOT NULL, parent TEXT, body TEXT NOT NULL); CREATE INDEX IF NOT EXISTS family ON rows(parent,kind)");
const put=db.prepare('INSERT INTO rows VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body');
const del=db.prepare('DELETE FROM rows WHERE id=?');
const all=kind=>db.prepare('SELECT body FROM rows WHERE kind=? ORDER BY rowid').all(kind).map(r=>JSON.parse(r.body));
const save=r=>(put.run(r.id,r.kind,r.parent,JSON.stringify(r)),r);
const make=(kind,parent,fields)=>save({id:randomUUID(),kind,parent,created:Date.now(),...fields});
const get=(id,kind)=>{if(typeof id!=='string')throw Error('Missing ID');const r=db.prepare('SELECT body FROM rows WHERE id=? AND kind=?').get(id,kind);if(!r)throw Error('Item not found');return JSON.parse(r.body)};
const pkg=id=>path.join(data,'packages',id), runs=id=>path.join(data,'runs',id);
const packageDigest=id=>createHash('sha256').update(fs.readFileSync(path.join(pkg(id),'manifest.json'))).digest('hex');
const msg=(s,role,text)=>make('message',s,{role,text});
const say=(s,t)=>msg(s,'assistant',t);
const json=(p,v)=>fs.writeFileSync(p,JSON.stringify(v));
const string=(s,n)=>{if(typeof s!=='string'||!s.trim()||s.length>n)throw Error('Empty or oversized text');return s.trim()};
const active=j=>['running','queued'].includes(j.status);
const tasks=()=>all('task'),jobs=()=>all('job');
for(const sub of ['packages','runs','jobs'])fs.mkdirSync(path.join(data,sub),{recursive:true});
for(const j of jobs().filter(j=>j.status==='running'))save({...j,status:'failed',error:'Interrupted by restart. Completed drafts remain available.'});
for(const name of fs.readdirSync(path.join(data,'packages'))){if(/^[a-f0-9-]{36}$/.test(name)&&!tasks().some(t=>t.id===name))fs.rmSync(pkg(name),{recursive:true,force:true})}
export const state=()=>({sessions:all('session'),messages:all('message'),tasks:tasks(),jobs:jobs().map(j=>{if(j.type==='execute'&&j.status==='running'){try{return {...j,progress:read(path.join(runs(j.id),'progress.json'))}}catch{}} return j})});
function removeTask(t){fs.rmSync(pkg(t.id),{recursive:true,force:true});del.run(t.id)}
const queue=(parent,type,info)=>make('job',parent,{type,status:'queued',...info});
export function mutate(body){
  const {op,id}=body;
  if(op==='new')return make('session',null,{name:'New conversation',dialogue:[]});
  if(op==='rename'){const s=get(id,'session');return save({...s,name:string(body.name,120)})}
  if(op==='delete'){get(id,'session');if(jobs().some(j=>j.parent===id&&active(j)))throw Error('Please wait for the active job to finish.');
    for(const t of tasks().filter(t=>t.parent===id&&!t.saved))removeTask(t);
    db.prepare("DELETE FROM rows WHERE parent=? AND (kind='message' OR kind='job' AND json_extract(body,'$.type')='generate')").run(id);del.run(id);return {}}
  if(op==='chat'){const s=get(id,'session'),text=string(body.text,6000);
    if(jobs().some(j=>j.parent===id&&active(j)&&j.type==='generate'))throw Error('The previous message is still processing.');
    msg(id,'user',text);if(s.name==='New conversation')save({...s,name:text.slice(0,40)});return queue(id,'generate',{text})}
  if(!['save','discard','run'].includes(op))throw Error('Unknown operation');
  if(!Array.isArray(body.ids)||body.ids.length<1||body.ids.length>100||new Set(body.ids).size!==body.ids.length)throw Error('Select 1–100 unique tasks');
  const selected=body.ids.map(i=>get(i,'task'));
  if(op==='discard'&&selected.some(t=>t.saved))throw Error('Saved library tasks cannot be discarded as drafts');
  if(op==='run'&&!cfg.AGENT_API_KEY)throw Error('Set AGENT_API_KEY in .env and restart before running.');
  if(op==='run'&&selected.some(t=>!t.saved)&&body.saveFirst!==true)throw Error('Confirm saving before execution');
  if(op==='run'&&jobs().some(j=>active(j)&&selected.some(t=>t.id===j.taskId)))throw Error('A selected task already has an active run');
  if(op==='discard'){selected.forEach(removeTask);return {}}
  db.exec('BEGIN');
  try{for(const t of selected){if(!t.saved)save({...t,saved:true});if(op==='run')queue(t.parent,'execute',{taskId:t.id})}db.exec('COMMIT')}catch(e){db.exec('ROLLBACK');throw e}
  return {};
}
const sessionFacts=id=>tasks().filter(t=>t.parent===id).slice(-12).map(({id,saved,spec,facts})=>({id,saved,spec,facts}));
async function generate(j){
  const s=get(j.parent,'session'); if(!fs.existsSync(catalogPath))throw Error('Run npm run catalog after installing RoboCasa and its assets.');
  const c=read(catalogPath),p=planner(c,()=>tasks().filter(t=>t.saved).map(t=>t.spec),requestModel);
  let text=j.text, dialogue=s.dialogue||[], plan;
  // A whole command is also an offline smoke test. No free-text clause may be ignored.
  const explicit=/^\/create ([A-Z][a-zA-Z0-9]+) layout=(\d+) style=(\d+)(?: count=(\d+))?$/.exec(text);
  if(explicit){const n=Number(explicit[4]||1);if(n<1||n>100)throw Error('Batch size: 1–100');
    const r=await p({text:'Create an official native task draft: '+explicit[1]+', layout='+explicit[2]+', style='+explicit[3]});
    plan={...r.plan,count:n};dialogue=[];
  }else{
    if(!dialogue.length&&sessionFacts(s.id).length){
      const response=await requestModel({system:'You are the task creation assistant. Read the latest message in the context of this conversation and the measured native task facts. Answer questions about created tasks directly using only the provided evidence. For any new or modified task, return create and a self-contained request preserving the latest user intent and count. Do not claim any task is saved or executed unless shown. Reply in the user language.',input:{message:text,history:all('message').filter(m=>m.parent===s.id).slice(-10),tasks:sessionFacts(s.id)},schema:{type:'object',properties:{intent:{type:'string',enum:['answer','create']},text:{type:'string'}},additionalProperties:false,required:['intent','text']}});
      const turn=JSON.parse(response.text);if(turn.intent==='answer'){say(s.id,turn.text);return}text=turn.text;
    }
    dialogue=[...dialogue,{user:text}];const requestText=dialogue.map(d=>d.user).join('\n');
    const r=await p({text:requestText,dialogue});
    if(r.status!=='ready'){const answer=(r.unresolved||['Please clarify the goal.']).join('\n');dialogue.at(-1).assistant=answer;save({...get(s.id,'session'),dialogue});say(s.id,answer);return}plan=r.plan;
  }
  save({...get(s.id,'session'),dialogue:[]});j.target=plan.count;j.completed=0;save(j);
  const dir=path.join(data,'jobs',j.id);fs.mkdirSync(dir);
  const previous=[],used=new Set();let attempt=0;
  for(let member=0;member<plan.count;member++){
    let accepted=false,last;
    for(let retry=0;retry<4;retry++){
      let spec=officialConstructionCandidate(plan,j.id,attempt++);const mode=plan.sceneExclusion?.mode;
      if(mode&&mode!=='none'){
        const key=x=>sceneKey(x,mode), occupied=new Set([...used,...tasks().filter(t=>t.saved&&(plan.sceneExclusion.scope!=='same_task'||t.spec.taskClass===spec.taskClass)).map(t=>key(t.spec))]);
        let tries=0;while(occupied.has(key(spec))&&tries++<plan.layouts.length*plan.styles.length)spec=officialConstructionCandidate(plan,j.id,attempt++);
        if(occupied.has(key(spec)))throw Error('No more distinct scenes available.');
      }
      const tid=randomUUID(),folder=pkg(tid),input=path.join(dir,'candidate.json');json(input,spec);
      try{
        await worker(['build',catalogPath,input,folder],path.join(dir,'build.log'));
        const measured=read(path.join(folder,'targets.json')),sources=read(path.join(folder,'sources.json')),ep=read(path.join(folder,'source-snapshot.json')).episode;
        const checks=evaluateConstructionTargets({constraints:plan.targetConstraints,measured,admission:{components:sources.components,sourceFiles:sources.files},previous});
        const diversityEvidence=measureConstructionDiversity(plan.diversityRoles,{components:sources.components,sourceFiles:sources.files});
        const missingCoverage=diversityEvidence.some(role=>new Set(previous.flatMap(m=>m.diversityEvidence).filter(r=>r.role===role.role&&r.kind===role.kind&&r.category===role.category).flatMap(r=>r.models.map(m=>m.sha256))).size<2);
        if(previous.length&&retry===0&&missingCoverage&&!diversityAddsCoverage(diversityEvidence,previous))throw Error('Sampling another scene for soft diversity.');
        const facts={instruction:ep.lang,objects:(ep.object_cfgs||[]).map(o=>({name:o.name,group:o.obj_groups,model:o.info?.mjcf_path?.split('/').slice(-4).join('/')})),targets:measured.targets?.map(({kind,category,instance})=>({kind,category,instance}))};
        if(fs.existsSync(path.join(folder,'task-goal.json'))){const goal=read(path.join(folder,'task-goal.json'));facts.goal=goal.program||goal.type||spec.objectGoal||spec.teamGoal}
        save({kind:'task',id:tid,parent:s.id,created:Date.now(),saved:false,digest:packageDigest(tid),spec,facts,group:j.id});previous.push({targetChecks:checks,diversityEvidence});used.add(sceneKey(spec,mode));j.completed++;save(j);accepted=true;break;
      }catch(e){last=e;fs.rmSync(folder,{recursive:true,force:true})}
    }
    if(!accepted)throw Error('Created '+j.completed+'/'+plan.count+'. '+last.message+' (jobs/'+j.id+'/build.log)');
  }
  say(s.id,'Generated '+j.completed+' draft'+(j.completed===1?'':'s')+'. Preview them before deciding whether to save or run them.');
}
let busy=false;
export async function pump(){
  if(busy)return;busy=true;
  try{let j;while((j=jobs().find(x=>x.status==='queued'))){j.status='running';j.started=Date.now();save(j);
    try{if(j.type==='generate')await generate(j);else{
      const t=get(j.taskId,'task');if(!t.saved)throw Error('Not saved');
      if(packageDigest(t.id)!==t.digest)throw Error('Saved manifest changed since construction');
      const out=runs(j.id);fs.mkdirSync(out);let failure;
      try{await worker(['execute',pkg(t.id),out],path.join(out,'worker.log'))}catch(e){failure=e}
      if(fs.existsSync(path.join(out,'result.json')))j.result=read(path.join(out,'result.json'));
      j.video=fs.existsSync(path.join(out,'execution.mp4'));
      if(!j.result?.success||failure)throw Error(j.result?.error||failure?.message||'Native validation did not pass');
    }j.status='done'}catch(e){j.status='failed';j.error=String(e.message||e).slice(0,1500);if(j.type==='generate')say(j.parent,j.error)}
    j.finished=Date.now();save(j);
  }}finally{busy=false}
}
export function media(kind,id){
  if(kind==='preview'){get(id,'task');return path.join(pkg(id),'preview.glb')}
  if(kind==='video'){get(id,'job');return path.join(runs(id),'execution.mp4')}
  throw Error('Unknown media');
}
