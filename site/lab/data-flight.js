// A disposable projection onto the embedded workbench. No clones of controls,
// pixel reads from WebGL. The output's arrival releases the scene reveal.
const center = b => ({x:b.left+b.width/2, y:b.top+b.height/2});
const move = (x,y,sx=1,sy=sx) => `translate3d(${x}px,${y}px,0) scale(${sx},${sy})`;
const travel = 'cubic-bezier(.32,.03,.18,1)';
function part(parent,cls) {
  const e=document.createElement('span'); e.className=cls; parent.append(e); return e;
}
function pin(el,p) { el.style.left=p.x+'px'; el.style.top=p.y+'px'; }
function aim(el,dx,dy){el.style.setProperty('--heading',Math.atan2(dy,dx)+'rad')}

// Copy only the visible ink, including the two selected words (never their
// faded neighbours). A Range also gives the right position on a two-line phone editor.
function instruction({layer,rect,animate}) {
  const sentence=document.querySelector('.sentence');
  const spans=[...sentence.querySelectorAll('.clause > span')].flatMap(el=>{
    if(!el.classList.contains('word-wheel')) return el.textContent.trim()?[el]:[];
    const select=el.previousElementSibling;
    return [el.querySelectorAll('.drum-word')[select.selectedIndex]];
  }).filter(Boolean);
  if(!spans.length)return;
  const pieces=spans.map(el=>{
    const range=document.createRange(); range.selectNodeContents(el);
    const b=rect(range);
    return {el,p:center(b),css:getComputedStyle(el)};
  });
  const generator=document.querySelector('.flow-generator .symbol');
  const from=center(rect(sentence));let to=center(rect(generator));
  const carrier=part(layer,'flight-point'), ink=part(carrier,'flight-ink'), bead=part(carrier,'flight-bead'); pin(carrier,from);
  for(const {el,p,css} of pieces){
    const word=part(ink,'flight-word'); word.textContent=el.textContent;
    Object.assign(word.style,{fontFamily:css.fontFamily,fontSize:css.fontSize,fontWeight:css.fontWeight,letterSpacing:css.letterSpacing});word.style.setProperty('--ink-tone',css.color);
    pin(word,{x:p.x-from.x,y:p.y-from.y});
  }
  const dx=to.x-from.x,dy=to.y-from.y,ms=600;
  aim(bead,dx,dy);
  const path=animate(carrier,[{transform:move(0,0)},{offset:.40,transform:move(dx*.36,dy*.26-5)},{transform:move(dx,dy)}],ms,travel);
  animate(ink,[{transform:'scale(1)',opacity:.24},{offset:.22,transform:'scale(.88)',opacity:.53},{offset:.62,transform:'scale(.07)',opacity:.16},{offset:.70,transform:'scale(.035)',opacity:0},{transform:'scale(.035)',opacity:0}],ms);
  animate(bead,[{opacity:0,transform:'scale(.25)'},{offset:.32,opacity:0,transform:'scale(.55)'},{offset:.57,opacity:1,transform:'scale(1.2)'},{offset:.87,opacity:1,transform:'scale(.85)'},{opacity:0,transform:'scale(.35)'}],ms);
  const receipt=part(layer,'flight-receipt'); pin(receipt,to);
  animate(receipt,[{opacity:0,transform:'scale(.55)'},{offset:.18,opacity:.65,transform:'scale(.65)'},{opacity:0,transform:'scale(1.25)'}],145,'ease-out',ms-65);
  return ()=>{
    const next=center(rect(generator));if(Math.hypot(next.x-to.x,next.y-to.y)<.5)return;
    to=next;pin(receipt,next);
    const progress=path.effect.getComputedTiming().progress??0;
    if(progress>=1)return;
    // Preserve both the on-screen point and the original arrival time. Only
    // the remainder of the route changes when examples open/close mid-flight.
    const here=getComputedStyle(carrier).transform;
    const current=center(rect(carrier));aim(bead,next.x-current.x,next.y-current.y);
    path.effect.setKeyframes([{offset:0,transform:here},{offset:progress,transform:here},{offset:1,transform:move(next.x-from.x,next.y-from.y)}]);
  };
}

function record({layer,rect,animate}) {
  const bead=part(layer,'flight-bead');
  const frame=()=>{
    const a=center(rect(document.querySelector('.flow-generator .symbol'))),b=center(rect(document.querySelector('.flow-record .symbol')));
    pin(bead,a);aim(bead,b.x-a.x,b.y-a.y);
    return [{opacity:0,transform:move(0,0,.55)},{offset:.15,opacity:1,transform:move((b.x-a.x)*.12,(b.y-a.y)*.12)},
      {offset:.86,opacity:1,transform:move((b.x-a.x)*.94,(b.y-a.y)*.94)},{opacity:0,transform:move(b.x-a.x,b.y-a.y,.55)}];
  };
  const path=animate(bead,frame(),390,'ease-in-out');return ()=>path.effect.setKeyframes(frame());
}

function scenes({layer,rect,animate}) {
  // The single preview and the bank are two views of one batch. The small proof
  // sheet lands on the nine actual tile bounds, including their responsive gaps.
  const project=(element,isBank)=>{
    const sheet=part(layer,'flight-sheet'+(isBank?' flight-bank':' flight-preview'));
    const cells=isBank?Array.from(element.children,tile=>[tile,part(sheet,'flight-cell')]):[];
    const bead=part(layer,'flight-bead flight-output-bead');let wake,bounds;
    const position=()=>{
      const from=center(rect(document.querySelector('.scene-branch'))),b=rect(element),to=center(b),dx=from.x-to.x,dy=from.y-to.y;
      if(!b.width||!b.height)return;
      Object.assign(sheet.style,{left:b.left+'px',top:b.top+'px',width:b.width+'px',height:b.height+'px'});
      for(const [tile,cell] of cells){const t=rect(tile);Object.assign(cell.style,{left:(t.left-b.left)+'px',top:(t.top-b.top)+'px',width:t.width+'px',height:t.height+'px'})}
      pin(bead,from);aim(bead,-dx,-dy);
      const tip=[{opacity:.7,transform:move(0,0,.7)},{offset:.32,opacity:1,transform:move(-dx*.34,-dy*.26,1.25)},{offset:.85,opacity:.7,transform:move(-dx*.98,-dy*.98,.85)},{opacity:0,transform:move(-dx,-dy,.45)}];
      const outline=[{opacity:0,transform:move(dx,dy,8/b.width,8/b.height)},{offset:.30,opacity:.62,transform:move(dx*.66,dy*.74,.085,.085)},{offset:.68,opacity:.86,transform:move(dx*.12,dy*.17,.62,.62)},{offset:.92,opacity:.58,transform:move(0,0,1)},{opacity:0,transform:move(0,0,1)}];
      if(wake){wake.effect.setKeyframes(tip);bounds.effect.setKeyframes(outline)}else{wake=animate(bead,tip,690,travel);bounds=animate(sheet,outline,690,travel)}
    };
    position();return position;
  };
  const refresh=[project(document.getElementById('view'),false),project(document.getElementById('grid'),true)];return ()=>refresh.forEach(fn=>fn());
}

export function createFlights(motion) {
  const host=document.getElementById('data-flow-layer'); let stop=()=>{};
  function launch(kind,draw){
    stop();
    if(!host||motion.matches||document.hidden||!Element.prototype.animate)return Promise.resolve();
    const animations=[];let layer,observer,frame,closed=false,settle;
    const finished=new Promise(resolve=>{settle=resolve});
    const cancel=()=>{
      if(closed)return;closed=true;
      cancelAnimationFrame(frame);observer?.disconnect();motion.removeEventListener('change',cancel);
      document.removeEventListener('visibilitychange',cancel);animations.forEach(a=>a.cancel());layer?.remove();
      if(stop===cancel)stop=()=>{};settle();
    };
    stop=cancel;motion.addEventListener('change',cancel);document.addEventListener('visibilitychange',cancel);
    frame=requestAnimationFrame(()=>{
      layer=part(host,'flight-layer');layer.dataset.flight=kind;
      const rect=el=>{const box=host.getBoundingClientRect(),b=el.getBoundingClientRect();return {left:b.left-box.left,top:b.top-box.top,width:b.width,height:b.height}};
      const animate=(el,keyframes,duration,easing='linear',delay=0)=>{const a=el.animate(keyframes,{duration,delay,easing,fill:'both'});a.playbackRate=.9;animations.push(a);return a};
      try{
        const retarget=draw({layer,rect,animate});
        observer=new ResizeObserver(()=>retarget?.());
        for(const el of [host,...document.querySelectorAll('.example-strip,.flow-line,#view,#grid')])observer.observe(el);
        Promise.all(animations.map(a=>a.finished)).then(cancel,cancel);
      }catch{cancel()} // A decorative overlay must never break generation.
    });return finished;
  }
  return {input:()=>launch('input',instruction),record:()=>launch('record',record),output:()=>launch('output',scenes),cancel:()=>stop()};
}
