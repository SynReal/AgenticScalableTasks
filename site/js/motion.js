// Observe the stationary frame; only its children move. A small scroll reversal
// cannot restart an entrance: first the entire frame has to leave the viewport.
(() => {
  const reduced=matchMedia('(prefers-reduced-motion: reduce)'), states=new Map();
  if(!('IntersectionObserver' in window))return;
  const show=s=>{s.played=true;s.box.dataset.entrance='shown'};
  function flush(){
    if(reduced.matches)return;
    for(const s of states.values()){
      if(!s.eligible||s.played||!s.ready())continue;
      // Film and layout strip have separate cues even when a tall viewport or
      // an anchor jump makes both eligible in the same observer delivery.
      if(s.lane&&[...states.values()].some(a=>a!==s&&a.lane===s.lane&&a.inside&&a.box.dataset.entrance==='entered'))continue;
      s.played=true;s.box.style.setProperty('--arrival-sign',s.fromAbove?'-1':'1');s.box.dataset.entrance='entered';
      const animations=Array.from(s.box.children).flatMap(el=>el.getAnimations());
      const version=++s.version;
      Promise.allSettled(animations.map(a=>a.finished)).then(()=>{if(s.version===version){show(s);flush()}});
    }
  }
  function watch(box,{threshold=.29,lane=null,ready=()=>true}={}){
    if(!box)return;
    const s={box,ready,lane,inside:false,eligible:false,played:false,fromAbove:false,version:0};states.set(box,s);
    // Keep content visible on arrival. Animate later entries after the user scrolls.
    const rect=box.getBoundingClientRect();
    if(rect.top<innerHeight && rect.bottom>0)show(s);
    else if(!reduced.matches)box.dataset.entrance='waiting';
    const observer=new IntersectionObserver(([entry])=>{
      const {boundingClientRect:r,intersectionRect:v}=entry;
      s.inside=entry.isIntersecting&&v.height>0;
      if(!s.inside){s.fromAbove=r.bottom<=0;s.played=false;s.version++;}
      s.eligible=s.inside&&v.height>=Math.min(r.height,entry.rootBounds.height)*threshold;
      if(reduced.matches)show(s);else if(!s.inside)box.dataset.entrance='waiting';
      flush();
    },{threshold:Array.from(new Set([threshold,...Array.from({length:41},(_,i)=>i/40)]))});observer.observe(box);
    box.addEventListener('focusin',()=>{s.version++;show(s);flush()});
  }
  reduced.addEventListener('change',()=>{for(const s of states.values()){s.version++;if(reduced.matches||s.inside)show(s);else{s.played=false;s.box.dataset.entrance='waiting'}}});
  window.ProjectMotion={watch,flush,settle(box){const s=states.get(box);if(s){s.version++;show(s);flush()}}};
})();
