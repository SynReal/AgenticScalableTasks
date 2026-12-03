import * as T from './assets/vendor/three.module.js';
import {model,texture,studio} from './geometry.js';
import {makePlan,readyNine} from './scene-plan.js';
import {names} from './catalog.js';
import {beginHandoff} from './handoff.js';
import {bind,annotate} from './annotations.js';
import {home,orbitLimits,aim as lookAt,fov,cameraPose,viewZoom,lines,groundColor,floorY} from './stage.js';
const $=id=>document.getElementById(id),grid=$('grid'),view=$('view'),rack=$('rack'),number=i=>String(i+1).padStart(2,'0');
const orbit={...home},camera=new T.PerspectiveCamera(fov,1,.035,55),aim=new T.Vector3(...lookAt),z=new T.Vector3(0,0,1),quat=new T.Quaternion(),v=new T.Vector3();
const anchors={},reduce=matchMedia('(prefers-reduced-motion: reduce)'),templates={},models=new Map(),materials=new WeakMap(),maps={};let finishes={},tops={},building=null,buildElapsed=0,firstParts=true,loading=false;
let manifest,clips,scenes=[],batch=[],sel=0,time=0,start=0,playing=false,loaded=false,frame=0,renderer,env,rects=[],drag=null,observed=true;
const tiles=[];let applied={object:'any',target:'any'};
let activeHandoff=null, executorBeat=null, committing=false, fatal=false;
function holdSceneReveal(hold){rack.toggleAttribute('data-awaiting-landing',hold);for(const s of scenes){if(s.room)s.room.visible=!hold;if(s.obj)s.obj.visible=!hold}request()}
const phases=[[0,'Approach'],[2.35,'Grasp'],[3,'Carry'],[7.95,'Release'],[8.5,'Retreat']];const unit=x=>Math.min(1,Math.max(0,x)),smooth=x=>(x=unit(x),x*x*(3-2*x));
const readout=c=>`${names.object[c.object]} ${c.target==='sink'?'into':'onto'} ${names.target[c.target].toLowerCase()}`;
const instruction=c=>`Pick up the ${names.object[c.object].toLowerCase()} and place it ${c.target==='sink'?'in':'on'} the ${names.target[c.target].toLowerCase()}.`;
function stop(){playing=false;start=0}
function request(){if(loaded&&!frame&&!document.hidden&&observed)frame=requestAnimationFrame(paint)}
function pose(s,t){const c=clips[s.record.motion],f=t*manifest.timing.fps,k=Math.min(c.q.length-1,Math.floor(f)),a=c.q[k],b=c.q[Math.min(k+1,c.q.length-1)],u=f-k;
 const gap=T.MathUtils.lerp(manifest.fingerTravel,c.gap,smooth((t-2.35)/.55)*(1-smooth((t-7.95)/.4)));
 for(const rig of [s.small,s.large].filter(Boolean)){for(let i=0;i<7;i++)rig.joints[i].quaternion.copy(rig.bind[i]).multiply(quat.setFromAxisAngle(z,T.MathUtils.lerp(a[i],b[i],u)));rig.left.position.x=-gap;rig.right.position.x=gap}
 if(t<manifest.timing.attach)s.obj.position.fromArray(c.pick);else if(t<=manifest.timing.detach){s.small.palm.updateWorldMatrix(true,false);s.obj.position.copy(s.small.palm.localToWorld(v.set(0,0,manifest.tip))).sub(v.fromArray(c.gripOffset))}else{s.obj.position.fromArray(c.release).lerp(v.fromArray(c.land),unit((t-manifest.timing.detach)/(manifest.timing.land-manifest.timing.detach))**2)}
}
function rig(key){const root=templates[key].clone();root.position.fromArray(manifest.base);const joints=Array.from({length:7},(_,i)=>root.getObjectByName('Panda Link '+(i+1)));return {root,joints,bind:joints.map(j=>j.quaternion.clone()),left:root.getObjectByName('Left Finger'),right:root.getObjectByName('Right Finger'),palm:root.getObjectByName('Gripper Palm')}}
let big,ground,firstLead=0;
function makeScenes(){ground=new T.Group();const floor=new T.Mesh(new T.PlaneGeometry(100,100),new T.MeshBasicMaterial({color:groundColor,toneMapped:false}));floor.rotation.x=-Math.PI/2;floor.position.y=floorY;const ink=new T.BufferGeometry(),points=[],colors=[];for(const [a,b,color] of lines){points.push(...a,...b);const c=new T.Color(color);colors.push(c.r,c.g,c.b,c.r,c.g,c.b)}ink.setAttribute('position',new T.Float32BufferAttribute(points,3));ink.setAttribute('color',new T.Float32BufferAttribute(colors,3));const strokes=new T.LineSegments(ink,new T.LineBasicMaterial({vertexColors:true,toneMapped:false}));const shade=new T.Mesh(floor.geometry,new T.ShadowMaterial({color:0x395952,opacity:.22,depthWrite:false}));shade.rotation.copy(floor.rotation);shade.position.y=floorY+.003;shade.receiveShadow=true;ground.add(floor,strokes,shade);
 for(let i=0;i<9;i++){const world=new T.Scene();world.background=new T.Color('#d9e6e4');world.environment=env;world.environmentIntensity=.46;world.add(ground.clone(),new T.HemisphereLight(0xfffaf3,0x93a8b0,1.22));const key=new T.DirectionalLight(0xfff8e9,1.85);key.position.set(-2.1,4.7,2);key.target.position.set(-.23,.69,.35);key.shadow.mapSize.set(512,512);Object.assign(key.shadow.camera,{left:-2,right:2,top:2,bottom:-2,near:.3,far:9});key.shadow.bias=-.00035;key.shadow.normalBias=.001;key.castShadow=true;world.add(key,key.target);const fill=new T.DirectionalLight(0xe3f3ff,.7);fill.position.set(2,3,-2);world.add(fill);scenes.push({world,key,small:null,large:null,obj:null,room:null})}}
function loadModel(id,raw){if(!models.has(id))models.set(id,model(id,raw).then(root=>{templates[id]=root;if(names.layout[id]){anchors[id]=Object.fromEntries(Object.entries(root.userData.anchors).map(([k,p])=>[k,new Float32Array(p.flat())]));delete root.userData.anchors}}).catch(e=>{models.delete(id);throw e}));return models.get(id)}
function fixtureFor(row){const f=manifest.boardFixtures?.[row.layout];return f?.target===row.target?f:null}
function attachFixture(room,c){const f=fixtureFor(c);if(!f)return;
 const root=templates[f.asset].clone();root.name=f.asset;root.position.fromArray(f.origin);const block=new T.Group();block.userData.block='fixture';block.add(root);room.add(block);
 if(!anchors[c.layout][c.target]){const points=[];root.traverse(m=>{if(!m.isMesh)return;const a=m.geometry.getAttribute('position');for(let i=0;i<a.count;i++)points.push(a.getX(i)+f.origin[0],a.getY(i)+f.origin[1],a.getZ(i)+f.origin[2])});anchors[c.layout][c.target]=new Float32Array(points)}
}
function loadKey(key,cold){const [kind,id]=key.split(':');return kind==='mesh'?loadModel(id,cold?.meshes.get(id)):texture(id,cold?.images.get(id)).then(map=>{maps[id]=map})}
function makeRoom(c){const [top,cab]=c.style.split('/'),room=templates[c.layout].clone();room.traverse(m=>{const mat=m.material,ch=mat?.userData.channel,finish=ch==='worktop'?tops[top]:ch==='cabinet'?finishes[cab]:null;if(!finish)return;let cache=materials.get(mat);if(!cache)materials.set(mat,cache=new Map());if(!cache.has(finish.file)){const next=mat.clone();next.map=maps[finish.file];if(ch==='cabinet'){next.color.setRGB(1,1,1);next.roughness=finish.rough;next.metalness=0}cache.set(finish.file,next)}m.material=cache.get(finish.file)});attachFixture(room,c);return room}
function configure(i,keepRoom){const s=scenes[i],c=batch[i];if(!keepRoom){s.room?.removeFromParent();s.room=makeRoom(c);s.world.add(s.room)}if(!s.small){s.small=rig('arm-mini');s.world.add(s.small.root)}s.obj?.removeFromParent();s.obj=templates[c.object].clone();s.obj.rotation.y=manifest.objectYaw?.[c.object]??0;s.record=c;s.world.add(s.obj)}
function settle(p){if(p<.76)return 1-(p/.76)**1.65;const x=(p-.76)/.24;return .028*4*x*(1-x)}
function assembleRoom(room,u){for(const m of room.children){const key=m.userData.block,order=key==='fixture'?6:key==='top'?5:Number(key.slice(-1));const p=unit((u-order*.072)/.43);m.visible=p>0;m.position.y=(key==='fixture'?.16:key==='top'?.25:.42)*settle(p)}}
function assemble(s,u){const p=unit((u-.64)/.36);s.obj.visible=p>0;s.obj.position.y+=.12*settle(p);
 // A rigid rig descends from above the view; leave joint transforms, scale and materials untouched.
 const drop=1-smooth((u-.04)/.72),y=manifest.base[1]+3.2*drop;
 s.small.root.position.y=y;if(s.large)s.large.root.position.y=y}
function drawView(s,rect,hero){const [x,y,w,h]=rect;renderer.setViewport(x,y,w,h);renderer.setScissor(x,y,w,h);camera.aspect=w/h;camera.zoom=viewZoom(camera.aspect,rects[0][2]/rects[0][3],orbit.a);camera.updateProjectionMatrix();const landed=!rack.hasAttribute('data-awaiting-landing');if(s.small)s.small.root.visible=!hero&&landed;if(s.large)s.large.root.visible=hero&&landed;
 // Only the main view needs a live shadow map. Miniatures use the same lighting and playhead.
 renderer.shadowMap.enabled=hero;renderer.shadowMap.needsUpdate=hero;renderer.render(s.world,camera)}
function measure(){if(!loaded)return;const r=rack.getBoundingClientRect();renderer.setSize(Math.round(r.width),Math.round(r.height),false);rects=[view,...tiles].map(el=>{const b=el.getBoundingClientRect();return [Math.round(b.left-r.left),Math.round(r.bottom-b.bottom),Math.max(1,Math.round(b.width)),Math.max(1,Math.round(b.height))]});request()}
function paint(now){frame=0;if(!loaded)return;if(playing){if(!start)start=now-time*1000;time=Math.min(manifest.timing.duration,(now-start)/1000);if(time>=manifest.timing.duration)stop()}
 const aspect=rects[0][2]/rects[0][3],cam=cameraPose(aspect,orbit);camera.position.fromArray(cam.eye);camera.lookAt(aim.fromArray(cam.focus));
 if(building===-1){building=now;buildElapsed=0}else if(building!==null){buildElapsed+=Math.min(150,now-building);building=now}const u=building===null||reduce.matches?1:unit(buildElapsed/1040);renderer.setScissorTest(false);renderer.setClearColor(0xf6faf9,1);renderer.clear();renderer.setScissorTest(true);
 for(const [i,s] of scenes.entries()){if(s.record)pose(s,time);if(building!==null&&s.room){assembleRoom(s.room,unit(u+(i===0?firstLead:0)));if(s.obj)assemble(s,u)}}for(let i=0;i<9;i++)drawView(scenes[i],rects[i+1],false);drawView(scenes[sel],rects[0],true);annotate(camera,rects[0][2],rects[0][3],batch.length>0&&u>=1);if(!rack.hasAttribute('data-live'))rack.setAttribute('data-live','');if(firstParts&&scenes[sel].room.children.some(m=>m.visible)){firstParts=false;performance.mark('nine:first-parts-submitted')}if(u>=1&&building!==null){building=null;if(committing)finishBatch()}if(batch.length)syncTime();if(playing||building!==null)request()}
function syncTime(){$('time').value=time;$('clock').textContent=`${time.toFixed(1)} / 10.4 s`;$('phase').textContent=phases.findLast(([t])=>time>=t)[1];$('play').lastElementChild.textContent=playing?'Pause all nine':time>=10.4?'Replay all nine':'Execute all nine';$('playicon').setAttribute('d',playing?'M4 3h4v14H4zm8 0h4v14h-4z':'M5 3v14l11-7z')}
function select(i){if(scenes[sel].large){scenes[sel].large=null;big.root.removeFromParent()}sel=i;const c=batch[i];scenes[i].large=big;scenes[i].world.add(big.root);$('badge').textContent=number(i)+' / 09';$('task').textContent=readout(c);
 $('scene-instruction').textContent=instruction(c);bind(scenes[i],anchors[c.layout][c.target],[names.object[c.object].toLowerCase(),names.target[c.target].toLowerCase()]);tiles.forEach((b,n)=>{const v=batch[n],[top,cab]=v.style.split('/');b.setAttribute('aria-pressed',String(n===i));b.title=`${number(n)} · ${readout(v)} · ${names.layout[v.layout]} · ${tops[top].label} / ${cab.replaceAll('-',' ')}`;b.setAttribute('aria-label',b.title)});request()}
const draft=()=>({object:$('pick-word').value,target:$('place-word').value});
function note(){const d=draft(),pending=d.object!==applied.object||d.target!==applied.target,n=manifest.records.filter(r=>(d.object==='any'||r.object===d.object)&&(d.target==='any'||r.target===d.target)).length*manifest.styles.length*(Object.keys(finishes).length+1);const note=$('batch-note');note.dataset.pending=pending;note.textContent=loading?'Loading scene assets…':n<9?'Not enough matching examples. Change the object or place.':pending?'Next batch · Generate 9 tasks to apply.':'Layouts and finishes vary automatically.';$('shuffle').disabled=loading||n<9}
async function finishBatch(){
 committing=false;const turn=activeHandoff;
 if(executorBeat)await executorBeat;
 if(fatal||turn!==activeHandoff)return;
 loading=false;rack.setAttribute('aria-busy','false');
 $('play').disabled=$('time').disabled=false;
 activeHandoff?.ready();note();
}
async function shuffle(ticket=null,cold=null){
 if(loading||fatal)return;
 const plan=cold?.plan||makePlan(manifest,finishes,tops,draft()),next=plan.instruction;
 if(!plan.preferred.length){ticket?.fail('Not enough matching scenes');rack.setAttribute('aria-busy','false');$('pick-word').disabled=$('place-word').disabled=false;$('shuffle').onclick=()=>shuffle();note();return}
 const turn=activeHandoff=ticket||beginHandoff(),initial=!batch.length;
 if(turn){holdSceneReveal(true);for(const tile of tiles)tile.disabled=true}
 loading=true;stop();$('play').disabled=$('time').disabled=true;request();note();rack.setAttribute('aria-busy','true');
 let replacing=false;
 try{
  const list=await readyNine(plan,key=>loadKey(key,cold),clips,turn?.intro);if(fatal)return;
  // Assets may already be cached. Only a landed batch may enter the visible world.
  if(turn){
   $('notice').hidden=true;await turn.receiveRecord();if(fatal)return;
   executorBeat=turn.handoff();await turn.publishScenes();if(fatal)return;
   holdSceneReveal(false);
  }else executorBeat=null;
  if(initial){makeScenes();loaded=true;wire();$('notice').hidden=true;big=rig('arm')}
  replacing=true;time=0;applied=next;batch=list;batch.forEach((_,i)=>configure(i,false));
  for(const el of [...tiles,$('pick-word'),$('place-word'),$('reset')])el.disabled=false;
  committing=true;building=-1;$('batch-note').textContent='Assembling the nine scenes…';select(0);measure();
 }catch(err){
  if(initial||replacing||fatal){fail(err);return}
  console.error(err);loading=false;turn?.fail();holdSceneReveal(false);for(const tile of tiles)tile.disabled=false;rack.setAttribute('aria-busy','false');note();
  $('batch-note').textContent='Assets unavailable. Previous scenes shown. Generate again to enable replay.';
 }
}
function rotate(dx,dy){orbit.a=T.MathUtils.clamp(orbit.a+dx,orbitLimits.left,orbitLimits.right);orbit.e=T.MathUtils.clamp(orbit.e+dy,orbitLimits.low,orbitLimits.high);request()}
function wire(){view.onselectstart=()=>false;view.onpointerdown=e=>{if(!loaded||e.target.closest('button')||drag||!e.isPrimary||e.button!==0)return;e.preventDefault();view.focus({preventScroll:true});drag={id:e.pointerId,x:e.clientX,y:e.clientY};view.setPointerCapture(e.pointerId)};view.onpointermove=e=>{if(e.pointerId!==drag?.id)return;rotate((drag.x-e.clientX)*.005,(e.clientY-drag.y)*.004);drag.x=e.clientX;drag.y=e.clientY};view.onlostpointercapture=view.onpointercancel=view.onpointerup=e=>{if(e.pointerId===drag?.id)drag=null};view.onkeydown=e=>{const d={ArrowLeft:[-.08,0],ArrowRight:[.08,0],ArrowUp:[0,.065],ArrowDown:[0,-.065]}[e.key];if(d&&e.target===view){e.preventDefault();rotate(...d)}};$('reset').onclick=()=>{Object.assign(orbit,home);request()};$('shuffle').onclick=()=>shuffle();$('play').onclick=()=>{if(playing)stop();else{if(time>=10.4)time=0;playing=true;start=0}request()};$('time').oninput=e=>{stop();time=Number(e.target.value);request()};document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();request()});new ResizeObserver(measure).observe(rack);new IntersectionObserver(([entry])=>{observed=entry.isIntersecting;if(!observed)stop();request()}).observe(rack)}
function fail(err){fatal=true;committing=false;loaded=false;loading=false;activeHandoff?.fail();rack.setAttribute('aria-busy','false');stop();console.error(err);cancelAnimationFrame(frame);rack.removeAttribute('data-live');rack.classList.add('failed');document.querySelectorAll('button,select,input').forEach(b=>b.disabled=true);const msg=$('notice');msg.hidden=false;msg.textContent='Static preview · 3D unavailable. Check the local assets and WebGL.';const retry=document.createElement('button');retry.textContent='Reload study';retry.onclick=()=>location.reload();msg.append(retry)}
export async function init(data,ticket=null){for(const [i,b] of Array.from(grid.children).entries()){b.onclick=()=>select(i);tiles.push(b)}
 renderer=new T.WebGLRenderer({canvas:$('surface'),antialias:true,powerPreference:'high-performance'});renderer.setPixelRatio(Math.min(1.25,devicePixelRatio));renderer.shadowMap.type=T.PCFSoftShadowMap;renderer.shadowMap.autoUpdate=false;renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.0;env=studio(renderer);$('surface').addEventListener('webglcontextlost',e=>{e.preventDefault();fail(Error('WebGL context lost'))});
 ({manifest,clips,finishes,tops}=data);$('pick-word').onchange=$('place-word').onchange=note;await shuffle(ticket,data)}
