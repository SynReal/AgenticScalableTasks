import {names} from './catalog.js';
import {beginHandoff} from './handoff.js';
import {emptyPaths} from './stage.js';
import {mountWord,flushWords} from './word-wheel.js';
const $=id=>document.getElementById(id);
for(let i=1;i<=9;i++){
 const b=document.createElement('button'),n=document.createElement('span');b.disabled=true;b.className='tile';n.className='num';n.textContent=String(i).padStart(2,'0');b.append(n);$('grid').append(b);
}
const all=$('show-options'),choices=$('choice-groups');let listOrigin=null;
function showChoices(open,origin=null){choices.hidden=!open;all.setAttribute('aria-expanded',String(open));listOrigin=open?origin:null}
function browse(select){const wheel=$(select.id+'-wheel');showChoices(true,wheel);choices.querySelector(`input[name="${select.id}-choice"]:checked`).focus({preventScroll:true})}
for(const [id,axis] of [['pick-word','object'],['place-word','target']]){
 const el=$(id);el.replaceChildren(new Option(axis==='object'?'any object':'any place','any'),...Object.entries(names[axis]).map(([k,n])=>new Option('the '+n.toLowerCase(),k)));el.disabled=false;mountWord(el,browse);
}
const generate=$('shuffle');generate.disabled=false;
all.onclick=()=>showChoices(choices.hidden);choices.onkeydown=e=>{if(e.key==='Escape'){const origin=listOrigin||all;showChoices(false);origin.focus()}};
choices.addEventListener('click',e=>{if(listOrigin&&e.target.matches('input[type=radio]')){const origin=listOrigin;showChoices(false);origin.focus({preventScroll:true})}});
generate.addEventListener('click',flushWords,{capture:true});
const surfaces=[$('view'),...$('grid').children],svgNS='http://www.w3.org/2000/svg';
function paintFloor(){if($('rack').hasAttribute('data-live'))return;const boxes=surfaces.map(el=>el.getBoundingClientRect()),ratio=Math.round(boxes[0].width)/Math.round(boxes[0].height),cache=new Map();surfaces.forEach((el,i)=>{const w=Math.round(boxes[i].width),h=Math.round(boxes[i].height);if(!w||!h)return;const key=w+'/'+h;let svg=cache.get(key);if(!svg){svg=document.createElementNS(svgNS,'svg');svg.classList.add('empty-floor');svg.setAttribute('aria-hidden','true');svg.setAttribute('viewBox',`0 0 ${w} ${h}`);svg.setAttribute('preserveAspectRatio','none');for(const [color,d] of emptyPaths(w,h,ratio)){const path=document.createElementNS(svgNS,'path');path.setAttribute('stroke',color);path.setAttribute('d',d);svg.appendChild(path)}cache.set(key,svg)}const old=el.querySelector('.empty-floor');if(old)old.replaceWith(svg.cloneNode(true));else el.prepend(svg.cloneNode(true))})}
const floorSize=new ResizeObserver(paintFloor);surfaces.forEach(el=>floorSize.observe(el));paintFloor();
const started=new MutationObserver(()=>{if($('rack').hasAttribute('data-live')||$('rack').classList.contains('failed')){floorSize.disconnect();started.disconnect();surfaces.forEach(el=>el.querySelector('.empty-floor')?.remove())}});started.observe($('rack'),{attributes:true,attributeFilter:['data-live','class']});
generate.onclick=async()=>{
 const ticket=beginHandoff();
 generate.disabled=true;$('pick-word').disabled=$('place-word').disabled=true;$('notice').textContent='Loading scene assets…';$('rack').setAttribute('aria-busy','true');
 const instruction={object:$('pick-word').value,target:$('place-word').value};
 try{const [app,data]=await Promise.all([import('./app.js'),import('./scene-data.js').then(m=>m.loadReplayData(instruction))]);await app.init(data,ticket)}catch(error){
 ticket?.fail();
 console.error(error);$('rack').classList.add('failed');$('notice').hidden=false;$('notice').textContent='Could not load the 3D study. Check WebGL and the local assets.';const b=document.createElement('button');b.textContent='Retry';b.onclick=()=>location.reload();$('notice').append(b);
 $('rack').setAttribute('aria-busy','false');}
};
