import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';import os from 'node:os';import path from 'node:path';
import {randomUUID} from 'node:crypto';import {DatabaseSync} from 'node:sqlite';
import {officialConstructionCandidate} from '../app/plan.mjs';
test('a fixed kitchen supports a full batch with distinct, reproducible seeds including retries',()=>{
 const plan={taskClass:'PickPlaceCounterToSink',layouts:[1],styles:[1]};
 const candidates=Array.from({length:400},(_,i)=>officialConstructionCandidate(plan,'repeatable-request',i));
 assert.equal(new Set(candidates.map(c=>c.seed)).size,candidates.length);
 assert.ok(candidates.every(c=>c.layoutId===1 && c.styleId===1 && c.seed>=0 && c.seed<=0xffffffff));
 assert.equal(officialConstructionCandidate(plan,'repeatable-request',203).seed,candidates[203].seed);
});
const dir=fs.mkdtempSync(path.join(os.tmpdir(),'ast-store-'));process.env.AST_DATA=dir;process.env.AST_CONFIG=path.join(dir,'test.env');
fs.writeFileSync(process.env.AST_CONFIG,'AGENT_API_KEY=fixture\n',{mode:0o600});
const {mutate,state}=await import('../app/workspace.mjs');
test('deleting a session removes only unsaved packages; batch execution needs confirmation',()=>{
 const s=mutate({op:'new'});const db=new DatabaseSync(path.join(dir,'workspace.sqlite'));
 const add=()=>{const id=randomUUID();const t={id,kind:'task',parent:s.id,saved:false,spec:{}};db.prepare('INSERT INTO rows VALUES(?,?,?,?)').run(id,'task',s.id,JSON.stringify(t));fs.mkdirSync(path.join(dir,'packages',id));return id};
 const [a,b,c]=[add(),add(),add()];mutate({op:'rename',id:s.id,name:'Kitchen'});
 assert.throws(()=>mutate({op:'run',ids:[a,b]}),/Confirm saving/);
 mutate({op:'run',ids:[a,b],saveFirst:true});assert.equal(state().jobs.length,2);
 assert.throws(()=>mutate({op:'discard',ids:[a]}),/Saved/);
 assert.throws(()=>mutate({op:'delete',id:s.id}),/active job/);
 for(const j of state().jobs)db.prepare('UPDATE rows SET body=? WHERE id=?').run(JSON.stringify({...j,status:'done'}),j.id);
 mutate({op:'delete',id:s.id});assert.equal(state().sessions.length,0);assert.deepEqual(state().tasks.map(t=>t.id),[a,b]);
 assert.equal(fs.existsSync(path.join(dir,'packages',c)),false);assert.equal(state().jobs.length,2);db.close();
});
test('offline explicit planner freezes official scene; a different goal is never dropped',async()=>{
 const {planner,officialConstructionCandidate}=await import('../app/plan.mjs');
 const c={tasks:[{name:'OpenFridge'}],components:{layouts:[{id:1}],styles:[{id:2}],digest:'test'},objects:[]};
 const plan=planner(c,()=>[],()=>{throw Error('needs model')});
 const r=await plan({text:'创建官方原生任务草稿：OpenFridge，layout=1，style=2'});
 assert.equal(officialConstructionCandidate(r.plan,'same',0).taskClass,'OpenFridge');
 await assert.rejects(plan({text:'创建官方原生任务草稿：OpenFridge，layout=1，style=2，并取出苹果'}),/needs model/);
});
