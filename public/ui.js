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
const active=j=>['running','queued'].includes(j.status),labels={queued:'排队中',running:'执行中',failed:'失败',done:'完成'};
function group(feed,ts){if(ts.length<2)return;const div=el('div');div.className='group';div.append(el('strong',ts.length+' 个任务 · 批量操作 '));const drafts=ts.filter(t=>!t.saved);if(drafts.length)div.append(button('保存全部草稿',()=>api('save',{ids:drafts.map(t=>t.id)})));
 div.append(button('保存并执行本组',()=>api('run',{ids:ts.map(t=>t.id),saveFirst:true})));feed.append(div)}
function card(t){
 const a=el('article');a.append(el('strong',t.spec.taskClass),el('p',t.facts.instruction||''));const m=el('p',(t.saved?'已保存':'待确认草稿')+' · Layout '+t.spec.layoutId+' / Style '+t.spec.styleId+' · Seed '+t.spec.seed);m.className='meta';a.append(m);
 const details=el('details');details.append(el('summary','查看目标、物体与任务定义'),el('pre',JSON.stringify({facts:t.facts,configuration:t.spec},null,2)));a.append(details,button('预览场景',()=>preview(t)));
 if(!t.saved)a.append(button('保存',()=>api('save',{ids:[t.id]})),button('舍弃',()=>{if(confirm('舍弃这个未保存草稿？'))return api('discard',{ids:[t.id]})}));
 a.append(button(t.saved?'执行':'保存并执行',()=>api('run',{ids:[t.id],saveFirst:true})));
 for(const j of db.jobs.filter(j=>j.taskId===t.id)){const r=j.result||j.progress||{};a.append(el('p','执行：'+labels[j.status]+(r.seconds!=null?' · '+r.seconds+' 秒':'')+(r.requests!=null?' · '+r.requests+' 次请求':'')+(r.steps!=null?' · '+r.steps+' 步':'')+(j.error?' · '+j.error:'')));if(j.video){const v=el('video');v.controls=true;v.preload='metadata';v.src='/media/video/'+j.id;a.append(v)}}return a;
}
function draw(force=false){if(!db)return;if(!db.sessions.some(s=>s.id===cur))cur=db.sessions.at(-1)?.id;
 const key=JSON.stringify([cur,library,db]);if(key===previous&&!force)return;previous=key;
 const feed=$('feed'),atEnd=feed.scrollHeight-feed.scrollTop-feed.clientHeight<80,oldTop=feed.scrollTop;
 $('sessions').replaceChildren(...db.sessions.slice().reverse().map(s=>{const b=button(s.name,()=>select(s.id));if(s.id===cur&&!library)b.className='selected';return b}));
 const s=db.sessions.find(s=>s.id===cur);$('composer').hidden=library;$('title').textContent=library?'任务库':s?.name||'任务创建助手';$('actions').replaceChildren();
 if(!library&&s)$('actions').append(button('重命名',()=>{const n=prompt('会话名称',s.name);if(n)return api('rename',{id:cur,name:n})}),button('删除会话',()=>{if(confirm('删除会话及其未保存草稿？已保存的任务会留在任务库。'))return api('delete',{id:cur})}));
 feed.replaceChildren();if(!library){const greeting=el('p','你好！我是您的任务创建助手，请您描述您想要创建的任务');greeting.className='bubble';feed.append(greeting)}
 const events=[];if(!library)for(const m of db.messages.filter(m=>m.parent===cur))events.push([m.created,()=>{let b=el('p',m.text);b.className='bubble '+m.role;feed.append(b)}]);
 const groups=new Map();for(const t of db.tasks.filter(t=>library?t.saved:t.parent===cur)){if(!groups.has(t.group))groups.set(t.group,[]);groups.get(t.group).push(t)}for(const ts of groups.values())events.push([ts[0].created,()=>{group(feed,ts);for(const t of ts)feed.append(card(t))}]);
 events.sort((a,b)=>a[0]-b[0]).forEach(x=>x[1]());if(library&&!events.length)feed.append(el('p','尚无已保存任务。'));
 if(!library)for(const j of db.jobs.filter(j=>j.parent===cur&&j.type==='generate'&&active(j)))feed.append(el('small','正在处理… '+(j.target?(j.completed||0)+' / '+j.target:'')));
 feed.scrollTop=force||atEnd?feed.scrollHeight:oldTop;
}
async function refresh(){if(refreshing)return;refreshing=true;try{const r=await fetch('/api/state');if(!r.ok)throw Error('本地服务不可用');db=await r.json();draw()}catch(e){$('status').textContent=e.message}finally{refreshing=false}}
await refresh();setInterval(refresh,2000);
