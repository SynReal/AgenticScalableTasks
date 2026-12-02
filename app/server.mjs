import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import {root,cfg} from './config.mjs';
import {state,mutate,pump,media} from './workspace.mjs';
const port=Number(process.env.PORT||cfg.PORT||8087),host='127.0.0.1';
const files={'/':['public/index.html','text/html; charset=utf-8'],'/ui.js':['public/ui.js','text/javascript'],'/style.css':['public/style.css','text/css'],'/model-viewer.js':['node_modules/@google/model-viewer/dist/model-viewer.min.js','text/javascript']};
const server=http.createServer(async(req,res)=>{
 const respond=(code,obj)=>{res.writeHead(code,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(obj))};
 res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Cache-Control','no-store');
 res.setHeader('Referrer-Policy','no-referrer');res.setHeader('X-Frame-Options','DENY');
 if(![host+':'+port,'localhost:'+port].includes(req.headers.host))return respond(403,{error:'Localhost only'});
 try{
  const url=new URL(req.url,'http://localhost'),p=url.pathname;
  if(req.method==='POST'&&p==='/api/action'){
   if((req.headers.origin&&req.headers.origin!=='http://'+req.headers.host)||req.headers['sec-fetch-site']==='cross-site'||req.headers['content-type']?.split(';')[0]!=='application/json')return respond(403,{error:'Same-origin JSON required'});
   let body='',n=0;for await(const b of req){n+=b.length;if(n>65536)return respond(413,{error:'Body too large'});body+=b.toString('binary')}
   const result=mutate(JSON.parse(Buffer.from(body,'binary').toString('utf8')));respond(200,result);setImmediate(pump);return;
  }
  if(req.method!=='GET'&&req.method!=='HEAD')return respond(405,{error:'Method not allowed'});
  if(p==='/api/state')return respond(200,state());
  let file,type;
  if(Object.hasOwn(files,p)){file=path.join(root,files[p][0]);type=files[p][1]}
  else {const m=/^\/media\/(preview|video)\/([a-f0-9-]{36})$/.exec(p);if(!m)return respond(404,{error:'Not found'});
    file=media(m[1],m[2]);type=m[1]==='preview'?'model/gltf-binary':'video/mp4'}
  if(!fs.existsSync(file))return respond(404,{error:'Artifact not available'});
  const size=fs.statSync(file).size;let start=0,end=size-1,code=200;
  if(req.headers.range){const range=/^bytes=(\d+)-(\d*)$/.exec(req.headers.range);if(!range)return respond(416,{error:'Invalid range'});
    start=Number(range[1]);end=range[2]?Math.min(end,Number(range[2])):end;if(start>end||start>=size)return respond(416,{error:'Invalid range'});
    res.setHeader('Content-Range','bytes '+start+'-'+end+'/'+size);code=206}
  res.writeHead(code,{'Content-Type':type,'Content-Length':end-start+1,'Accept-Ranges':'bytes'});
  if(req.method==='HEAD')return res.end();
  const stream=fs.createReadStream(file,{start,end});stream.on('error',()=>res.destroy());res.on('close',()=>stream.destroy());stream.pipe(res);
 }catch(e){if(!res.headersSent)respond(400,{error:e.message});else res.destroy()}
});
server.listen(port,host,()=>{console.log('Add Task: http://'+host+':'+port);pump()});
