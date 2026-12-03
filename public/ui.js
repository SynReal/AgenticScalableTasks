const $=id=>document.getElementById(id),el=(tag,text)=>{let e=document.createElement(tag);if(text!=null)e.textContent=text;return e};
let db,cur=localStorage.getItem('session'),library=false,previous='',refreshing=false;
const button=(name,fn)=>{const b=el('button',name);b.type='button';b.onclick=()=>Promise.resolve().then(fn).catch(e=>$('status').textContent=e.message);return b};
async function api(op,values={}){const r=await fetch('/api/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({op,...values})}),v=await r.json();if(!r.ok)throw Error(v.error);$('status').textContent='';previous='';await refresh();return v}
function select(id){cur=id;localStorage.setItem('session',id);library=false;draw(true)}
$('new').onclick=async()=>{const s=await api('new');select(s.id)};
$('library').onclick=()=>{library=true;draw(true)};
$('composer').onsubmit=async e=>{e.preventDefault();const text=$('prompt').value.trim();if(!text)return;try{if(!cur){const s=await api('new');select(s.id)}await api('chat',{id:cur,text});$('prompt').value=''}catch(e){$('status').textContent=e.message}};
$('close').onclick=()=>$('preview').close();
$('preview').onclose=()=>$('scene').replaceChildren();
async function preview(t){await import('/model-viewer.js');const view=el('model-viewer');view.setAttribute('camera-controls','');view.setAttribute('alt',t.spec.taskClass);view.setAttribute('src','/media/preview/'+t.id);$('scene').replaceChildren(view);$('preview').showModal()}
const active=j=>['running','queued'].includes(j.status),labels={queued:'Queued',running:'Running',failed:'Failed',done:'Done'};
function group(feed,ts){if(ts.length<2)return;const div=el('div');div.className='group';div.append(el('strong',ts.length+' tasks · Batch actions '));const drafts=ts.filter(t=>!t.saved);if(drafts.length)div.append(button('Save all drafts',()=>api('save',{ids:drafts.map(t=>t.id)})));
 div.append(button('Save & run batch',()=>api('run',{ids:ts.map(t=>t.id),saveFirst:true})));feed.append(div)}
function card(t){
 const a=el('article');a.append(el('strong',t.spec.taskClass),el('p',t.facts.instruction||''));const m=el('p',(t.saved?'Saved':'Draft — review before saving')+' · Layout '+t.spec.layoutId+' / Style '+t.spec.styleId+' · Seed '+t.spec.seed);m.className='meta';a.append(m);
 const details=el('details');details.append(el('summary','View goal, objects, and task definition'),el('pre',JSON.stringify({facts:t.facts,configuration:t.spec},null,2)));a.append(details,button('Preview scene',()=>preview(t)));
 if(!t.saved)a.append(button('Save',()=>api('save',{ids:[t.id]})),button('Discard',()=>{if(confirm('Discard this unsaved draft?'))return api('discard',{ids:[t.id]})}));
 a.append(button(t.saved?'Run':'Save & run',()=>api('run',{ids:[t.id],saveFirst:true})));
 for(const j of db.jobs.filter(j=>j.taskId===t.id)){const r=j.result||j.progress||{};a.append(el('p','Execution: '+labels[j.status]+(r.seconds!=null?' · '+r.seconds+' sec':'')+(r.requests!=null?' · '+r.requests+' requests':'')+(r.steps!=null?' · '+r.steps+' steps':'')+(j.error?' · '+j.error:'')));if(j.video){const v=el('video');v.controls=true;v.preload='metadata';v.src='/media/video/'+j.id;a.append(v)}}return a;
}
function draw(force=false){if(!db)return;if(!db.sessions.some(s=>s.id===cur))cur=db.sessions.at(-1)?.id;
 const key=JSON.stringify([cur,library,db]);if(key===previous&&!force)return;previous=key;
 const feed=$('feed'),atEnd=feed.scrollHeight-feed.scrollTop-feed.clientHeight<80,oldTop=feed.scrollTop;
 $('sessions').replaceChildren(...db.sessions.slice().reverse().map(s=>{const b=button(s.name,()=>select(s.id));if(s.id===cur&&!library)b.className='selected';return b}));
 const s=db.sessions.find(s=>s.id===cur);$('composer').hidden=library;$('title').textContent=library?'Task library':s?.name||'Task creation assistant';$('actions').replaceChildren();
 if(!library&&s)$('actions').append(button('Rename',()=>{const n=prompt('Conversation name',s.name);if(n)return api('rename',{id:cur,name:n})}),button('Delete conversation',()=>{if(confirm('Delete this conversation and its unsaved drafts? Saved tasks will remain in the task library.'))return api('delete',{id:cur})}));
 feed.replaceChildren();if(!library){const greeting=el('p','Hello! I’m your task creation assistant. Describe the task you’d like to create.');greeting.className='bubble';feed.append(greeting)}
 const events=[];if(!library)for(const m of db.messages.filter(m=>m.parent===cur))events.push([m.created,()=>{let b=el('p',m.text);b.className='bubble '+m.role;feed.append(b)}]);
 const groups=new Map();for(const t of db.tasks.filter(t=>library?t.saved:t.parent===cur)){if(!groups.has(t.group))groups.set(t.group,[]);groups.get(t.group).push(t)}for(const ts of groups.values())events.push([ts[0].created,()=>{group(feed,ts);for(const t of ts)feed.append(card(t))}]);
 events.sort((a,b)=>a[0]-b[0]).forEach(x=>x[1]());if(library&&!events.length)feed.append(el('p','No saved tasks yet.'));
 if(!library)for(const j of db.jobs.filter(j=>j.parent===cur&&j.type==='generate'&&active(j)))feed.append(el('small','Working… '+(j.target?(j.completed||0)+' / '+j.target:'')));
 feed.scrollTop=force||atEnd?feed.scrollHeight:oldTop;
}
async function refresh(){if(refreshing)return;refreshing=true;try{const r=await fetch('/api/state');if(!r.ok)throw Error('Local service unavailable');db=await r.json();draw()}catch(e){$('status').textContent=e.message}finally{refreshing=false}}
await refresh();setInterval(refresh,2000);
