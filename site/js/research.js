// Local enhancements to the deployed project page. published.js owns its film,
// video dialog, featured gallery, citations and scroll effects.
(() => {
  const $=s=>document.querySelector(s),resources=window.RESEARCH.resources;
  // Only the header and hero shortcuts travel through the document. Deep links,
  // downloads, the gallery rail and ordinary scrolling keep their native behavior.
  const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
  let frameId=0;
  function stopTravel(){cancelAnimationFrame(frameId);frameId=0}
  for(const event of ['wheel','pointerdown','touchstart','popstate','pagehide']){
    window.addEventListener(event,stopTravel,{passive:true,capture:true});
  }
  window.addEventListener('keydown',e=>{
    if(['Tab','Escape',' ','Home','End','PageUp','PageDown','ArrowUp','ArrowDown'].includes(e.key))stopTravel();
  });
  for(const link of document.querySelectorAll('#top a[href^="#"], .hero .actions a[href^="#"]')){
    link.addEventListener('click',e=>{
      if(e.defaultPrevented||e.button!==0||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
      stopTravel();
      const target=document.getElementById(link.hash.slice(1));
      if(!target||reducedMotion.matches)return; // Keep native fragment navigation.
      if(location.hash!==link.hash)history.pushState(null,'',link.hash);
      e.preventDefault();
      const root=document.scrollingElement,start=scrollY;
      const inset=(parseFloat(getComputedStyle(root).scrollPaddingTop)||0)+(parseFloat(getComputedStyle(target).scrollMarginTop)||0);
      // The lazy lab may resize en route. Track the actual section, including
      // the last one where the viewport can reach the footer before the offset.
      const end=()=>Math.max(0,Math.min(scrollY+target.getBoundingClientRect().top-inset,root.scrollHeight-root.clientHeight));
      const distance=Math.abs(end()-start),duration=Math.min(1650,435+14*Math.sqrt(distance));
      const began=performance.now();
      function travel(now){
        const t=reducedMotion.matches||distance<2?1:Math.min(1,Math.max(0,(now-began)/duration));
        // A steeper middle separates lift-off from braking. A little smoothstep
        // keeps both ends visibly moving; the lower exit weight favors arrival.
        const launch=t**3,brake=.68*(1-t)**3;
        const eased=.92*(launch/(launch+brake))+.08*t*t*(3-2*t);
        scrollTo({top:start+(end()-start)*eased,behavior:'instant'});
        if(t<1){frameId=requestAnimationFrame(travel);return}
        frameId=0;
        if(!target.hasAttribute('tabindex')){
          target.tabIndex=-1;
          target.addEventListener('blur',()=>target.removeAttribute('tabindex'),{once:true});
        }
        target.focus({preventScroll:true});
      }
      frameId=requestAnimationFrame(travel);
    });
  }
  const host=$('#lab-host'),fallback=$('#lab-fallback');
  if (/^https?:$/.test(location.protocol)) {
    const placeholder=document.createElement('div');
    placeholder.className='lab-frame';
    host.append(placeholder);
    fallback.hidden=true;
    function mountLab(){
      const frame=document.createElement('iframe');
      frame.className='lab-frame';
      frame.title='Pick-and-place task editor and synchronized scene replay';
      frame.addEventListener('load',()=>{
        const main=frame.contentDocument?.getElementById('workbench');
        if(!main?.querySelector('#pick-word-wheel')){frame.hidden=true;fallback.hidden=false;return}
        const fit=()=>{frame.style.height=Math.ceil(main.getBoundingClientRect().height)+'px'};
        fit();
        new ResizeObserver(fit).observe(main);
      },{once:true});
      frame.src='lab/index.html';
      placeholder.replaceWith(frame);
    }
    if('IntersectionObserver' in window){
      const observer=new IntersectionObserver(entries=>{
        if(!entries.some(entry=>entry.isIntersecting))return;
        observer.disconnect();
        mountLab();
      },{rootMargin:'120px 0px'});
      observer.observe(placeholder);
    }else{
      mountLab();
    }
  }
  const nav=$('#hero-resources');
  for(const {name,shortName=name,url} of resources){
    const item=document.createElement(url?'a':'span');item.textContent=shortName;
    const suffix=document.createElement(url?'span':'small');
    if(url){item.href=url;item.setAttribute('aria-label','Open '+name);suffix.setAttribute('aria-hidden','true');suffix.textContent='↗'}else suffix.textContent='Coming soon';
    item.append(suffix);nav.append(item);
  }
  nav.hidden=!nav.childElementCount;
  document.addEventListener('play',e=>{if(e.target instanceof HTMLVideoElement)for(const other of document.querySelectorAll('video'))if(other!==e.target&&!other.paused)other.pause()},true);
  const inspector=$('#recordings [data-joint-study]'),pauseTrace=()=>inspector.querySelector('video')?.pause();
  if('IntersectionObserver' in window)new IntersectionObserver(([e])=>{if(!e.isIntersecting&&!document.fullscreenElement&&document.pictureInPictureElement!==inspector.querySelector('video'))pauseTrace()}).observe(inspector);

  const motion=window.ProjectMotion;if(!motion)return;
  motion.watch($('.hero-grid'),{threshold:.12});
  motion.watch($('.film-copy'),{threshold:.24});
  motion.watch($('.film-player'),{threshold:.34,lane:'overview'});
  motion.watch($('.layout-images'),{threshold:.52,lane:'overview'});
  motion.watch($('#lab > .wrap'),{threshold:.2});
  motion.watch($('.framework'),{threshold:.25});
  // Each evidence unit owns its cue, including when the columns stack.
  motion.watch($('#results .spread'),{threshold:.3});
  for(const column of document.querySelectorAll('.numbers article'))motion.watch(column,{threshold:.32});
  motion.watch($('.repair'),{threshold:.32});
  motion.watch($('.resource-intro'),{threshold:.32});
  motion.watch($('.sample-window'),{threshold:.35});
  motion.watch($('#links'),{threshold:.42});
})();
