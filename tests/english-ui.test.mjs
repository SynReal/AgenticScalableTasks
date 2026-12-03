import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import net from 'node:net';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');

test('a fresh local checkout serves the English UI and creates English conversations',{timeout:15000},async t=>{
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'ast-english-ui-'));
 const portProbe=net.createServer();
 await new Promise((resolve,reject)=>portProbe.once('error',reject).listen(0,'127.0.0.1',resolve));
 const port=portProbe.address().port;
 await new Promise(resolve=>portProbe.close(resolve));
 const data=path.join(temp,'data');
 const app=spawn(process.execPath,[path.join(root,'app/server.mjs')],{
  cwd:root,
  env:{...process.env,AST_DATA:data,AST_CONFIG:path.join(temp,'missing.env'),PORT:String(port)},
  stdio:['ignore','ignore','pipe'],
 });
 let stderr='';
 app.stderr.setEncoding('utf8');
 app.stderr.on('data',chunk=>{stderr=(stderr+chunk).slice(-2000)});
 t.after(async()=>{
  if(app.exitCode===null&&app.signalCode===null){
   app.kill('SIGTERM');
   await once(app,'exit');
  }
  fs.rmSync(temp,{recursive:true,force:true});
 });
 const origin='http://127.0.0.1:'+port;
 let response;
 for(let attempt=0;attempt<80;attempt++){
  if(app.exitCode!==null)throw Error('Add Task server exited during startup: '+stderr);
  try{response=await fetch(origin+'/');if(response.ok)break}catch{}
  await delay(100);
 }
 assert.ok(response?.ok,'Add Task server did not serve the local page: '+stderr);
 const html=await response.text();
 assert.match(html,/<html lang="en">/);
 assert.match(html,/New conversation/);
 assert.match(html,/Saved tasks/);
 assert.doesNotMatch(html,/[\u4e00-\u9fff]/);
 const uiResponse=await fetch(origin+'/ui.js');
 assert.equal(uiResponse.status,200);
 const ui=await uiResponse.text();
 assert.match(ui,/Hello! I’m your task creation assistant/);
 assert.doesNotMatch(ui,/[\u4e00-\u9fff]/);
 const created=await fetch(origin+'/api/action',{
  method:'POST',
  headers:{Origin:origin,'Content-Type':'application/json'},
  body:JSON.stringify({op:'new'}),
 });
 assert.equal(created.status,200);
 assert.equal((await created.json()).name,'New conversation');
});
