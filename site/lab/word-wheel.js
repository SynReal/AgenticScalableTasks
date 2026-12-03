// Bounded word drum and an explicit list, backed by one draft field.
const mounted=new Map(),reduce=matchMedia('(prefers-reduced-motion: reduce)');
export function flushWords(){for(const flush of mounted.values())flush()}
export function mountWord(select,browse){
 const options=[...select.options],count=options.length,step=24,clamp=n=>Math.max(0,Math.min(count-1,n));
 const drum=document.createElement('span'),strip=document.createElement('span');
 drum.className='word-wheel';drum.id=select.id+'-wheel';drum.setAttribute('role','spinbutton');
 for(const [attr,value] of Object.entries({'aria-label':select.getAttribute('aria-label'),'aria-describedby':'word-help','aria-valuemin':1,'aria-valuemax':count,'aria-orientation':'vertical'}))drum.setAttribute(attr,value);
 strip.className='drum-strip';strip.setAttribute('aria-hidden','true');drum.append(strip);
 const arrows=document.createElementNS('http://www.w3.org/2000/svg','svg');arrows.classList.add('wheel-arrows');arrows.setAttribute('viewBox','0 0 16 20');arrows.setAttribute('aria-hidden','true');arrows.innerHTML='<path class="arrow-up" d="m4.5 7 3.5-3.5L11.5 7"/><path class="arrow-down" d="m4.5 13 3.5 3.5 3.5-3.5"/>';drum.append(arrows);drum.setAttribute('aria-controls','choice-groups');
 const rows=options.map(o=>{const el=document.createElement('span');el.className='drum-word';el.textContent=o.text;strip.append(el);return el});
 select.after(drum);select.classList.add('wheel-source');select.tabIndex=-1;select.setAttribute('aria-hidden','true');
 const group=document.createElement('fieldset'),legend=document.createElement('legend');legend.textContent=select.id==='pick-word'?'Object':'Place';group.append(legend);
 const radios=options.map((o,i)=>{const label=document.createElement('label'),input=document.createElement('input'),name=document.createElement('span');input.type='radio';input.name=select.id+'-choice';input.value=o.value;input.className='sr-only';const text=o.text.replace(/^the /,'');name.textContent=text[0].toUpperCase()+text.slice(1);input.onchange=()=>{if(input.checked&&!select.disabled)choose(i,false)};label.append(input,name);group.append(label);return input});document.getElementById('choice-groups').append(group);
 let position=select.selectedIndex,goal=null,raf=0,pointer=null,delta=0,stepped=false,sign=0,lastWheel=-Infinity;
 function paint(){for(let i=0;i<count;i++){
  const d=i-position,a=Math.min(1.6,Math.abs(d));
  // Pitch the neighboring faces away from the reading line; keep the active word front-on.
  const tilt=-Math.sign(d)*Math.min(60,40*a),perspective=reduce.matches?0:tilt;
  rows[i].style.transform=`translateY(calc(-50% + ${d*step}px)) perspective(84px) rotateX(${perspective}deg) scale(${1-.085*a})`;
  // Leave enough ink on the inner edge of the neighbouring face for its gradient to read.
  rows[i].style.opacity=String(1-.26*a);
 }}
 function announce(){drum.setAttribute('aria-valuenow',select.selectedIndex+1);drum.setAttribute('aria-valuetext',select.selectedOptions[0].text);drum.toggleAttribute('data-first',select.selectedIndex===0);drum.toggleAttribute('data-last',select.selectedIndex===count-1);radios[select.selectedIndex].checked=true}
 function stop(){cancelAnimationFrame(raf);raf=0;goal=null}
 function commit(i){if(select.selectedIndex!==i){select.selectedIndex=i;select.dispatchEvent(new Event('change',{bubbles:true}))}announce()}
 let internal=false;
 function choose(n,animate){stop();n=clamp(n);internal=true;try{commit(n)}finally{internal=false}
  const from=position;goal=n;if(!animate||reduce.matches||Math.abs(n-from)<.001){position=n;goal=null;paint();return}
  const start=performance.now();function frame(now){const t=Math.min(1,(now-start)/150);position=from+(n-from)*(1-(1-t)**3);paint();if(t<1)raf=requestAnimationFrame(frame);else{position=n;goal=null;raf=0}}raf=requestAnimationFrame(frame);
 }
 const flush=()=>choose(goal??Math.round(position),false);mounted.set(select,flush);
 function disabled(){group.disabled=select.disabled;drum.tabIndex=select.disabled?-1:0;drum.setAttribute('aria-disabled',String(select.disabled));if(select.disabled){pointer=null;delete drum.dataset.drag;flush()}}
 select.addEventListener('change',()=>{if(!internal)choose(select.selectedIndex,false)});
 new MutationObserver(disabled).observe(select,{attributes:true,attributeFilter:['disabled']});reduce.addEventListener('change',flush);disabled();paint();announce();
 // Ignore momentum packets after the first detent. Pausing or reversing starts a new gesture.
 drum.addEventListener('wheel',e=>{if(select.disabled||pointer||e.ctrlKey||e.metaKey||!e.deltaY||Math.abs(e.deltaX)>Math.abs(e.deltaY))return;
  const now=performance.now(),dir=Math.sign(e.deltaY);if(now-lastWheel>160||sign!==dir){delta=0;stepped=false}sign=dir;lastWheel=now;
  if(stepped){e.preventDefault();return}const current=select.selectedIndex;if(clamp(current+dir)===current)return;
  e.preventDefault();delta+=Math.abs(e.deltaY)*(e.deltaMode===1?20:e.deltaMode===2?96:1);
  if(delta>=42){stepped=true;choose(current+dir,true)}
 },{passive:false});
 drum.onpointerdown=e=>{if(select.disabled||pointer||!e.isPrimary||e.button!==0)return;e.preventDefault();drum.focus({preventScroll:true});const detent=goal??Math.round(position);stop();pointer={id:e.pointerId,y:e.clientY,detent,dragged:false};drum.setPointerCapture(e.pointerId);drum.dataset.drag=''};
 drum.onpointermove=e=>{if(e.pointerId!==pointer?.id)return;const dy=pointer.y-e.clientY;if(Math.abs(dy)>3)pointer.dragged=true;if(pointer.dragged){position=clamp(position+dy/step);pointer.y=e.clientY;paint()}};
 function release(e){if(e.pointerId!==pointer?.id)return;const {dragged,detent}=pointer;pointer=null;delete drum.dataset.drag;
  const b=drum.getBoundingClientRect(),offset=e.clientY-b.top-b.height/2;
  if(e.type==='pointerup'&&!dragged&&e.clientX>=b.right-24){choose(detent+(offset<0?-1:1),true);return}
  if(e.type==='pointerup'&&!dragged&&Math.abs(offset)<=step/2){choose(detent,false);browse(select);return}
  const change=e.type==='pointerup'&&!dragged&&Math.abs(offset)>step/2?Math.sign(offset):0;
  choose((dragged?Math.round(position):detent)+change,true)}
 drum.onpointerup=drum.onpointercancel=drum.onlostpointercapture=release;
 drum.onkeydown=e=>{if(select.disabled)return;if(e.key==='Enter'||e.key===' '){e.preventDefault();flush();browse(select);return}const i=goal??Math.round(position);const n={ArrowUp:i-1,ArrowDown:i+1,Home:0,End:count-1}[e.key];if(n!==undefined){e.preventDefault();choose(n,false)}};
 drum.onblur=()=>{if(!pointer)flush()};
}
