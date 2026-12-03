(() => {
  'use strict';
  const $=s=>document.querySelector(s), el=(t,c)=>Object.assign(document.createElement(t),{textContent:c||''});
  const {overview,resources}=window.RESEARCH;
  const conference=$('#conference');
  const original=$('#original-film');
  if(overview.original){original.href=overview.original;original.hidden=false;}
  if(overview.poster) conference.poster=overview.poster;
  if(overview.src) {
    // The web player deliberately stays on the 1080p encode at every viewport.
    // It is poster-only until the visitor presses play; the original is a
    // separate link and is never fetched by the page.
    conference.src=overview.src;
    if(overview.captions){const tr=el('track'); Object.assign(tr,{kind:'captions',srclang:'en',label:'English',src:overview.captions});conference.append(tr)}
  } else {conference.hidden=true; conference.removeAttribute('controls'); const msg=conference.nextElementSibling; msg.textContent='Conference film coming soon.'; msg.hidden=false;}
  $('#links').replaceChildren(...resources.map(({name,url})=>{
    const li=el('li');
    if(url){const a=el('a',name),arrow=el('span','↗');a.href=url;arrow.className='resource-arrow';arrow.setAttribute('aria-hidden','true');a.append(arrow);li.append(a)}
    else li.append(el('span',name),el('small','Coming soon'));
    return li;
  }));
  const videos=[conference];
  const viewer = $('#video-viewer');
  const screen = viewer.querySelector('.viewer-screen');
  let expanded = null;

  function expandVideo(video, frame, trigger, title) {
    if (expanded) return;
    expanded = { video, frame, trigger };
    $('#viewer-title').textContent = title;
    viewer.showModal();
    screen.append(video);
    document.documentElement.classList.add('watching-video');
    viewer.querySelector('button').focus();
    video.play().catch(() => {}); // Native controls remain available if autoplay is blocked.
  }

  viewer.querySelector('.viewer-close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer && !screen.contains(event.target)) {
      const bounds = viewer.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right ||
          event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
    }
  });
  viewer.addEventListener('close', () => {
    if (!expanded) return;
    const { video, frame, trigger } = expanded;
    video.pause();
    frame.prepend(video);
    document.documentElement.classList.remove('watching-video');
    expanded = null;
    trigger.focus({ preventScroll: true });
  });

  for (const video of videos) {
    if (video.hidden) continue;
    const error = video.nextElementSibling;
    const title = video === conference ? $('#film-title').textContent : video.getAttribute('aria-label');
    const frame = el('div');
    frame.className = 'video-frame';
    video.before(frame);
    frame.append(video);
    const trigger = el('button');
    trigger.type = 'button';
    trigger.className = 'expand-video';
    trigger.setAttribute('aria-label', 'Expand video: ' + title);
    trigger.setAttribute('aria-haspopup', 'dialog');
    trigger.setAttribute('aria-controls', viewer.id);
    const chip = el('span', 'Expand video');
    const icon = el('span', '⛶');
    icon.setAttribute('aria-hidden', 'true');
    chip.prepend(icon);
    trigger.append(chip);
    frame.append(trigger);
    trigger.addEventListener('click', () => expandVideo(video, frame, trigger, title));
    video.addEventListener('error', () => {
      const link = el('a', 'Open video file');
      link.href = video.src;
      error.replaceChildren(document.createTextNode('Unable to play this recording. '), link);
      if(video===conference&&overview.fallback){const smaller=el('a','Open the smaller 720p copy');smaller.href=overview.fallback;error.append(' · ',smaller)}
      error.hidden = false;
      if (expanded?.video === video) viewer.close();
    });
    video.addEventListener('playing', () => {
      error.hidden = true;
      frame.classList.add('has-played');
      for (const other of videos) if (other !== video && !other.paused) other.pause();
    });
  }
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const video = entry.target;
        if (!entry.isIntersecting && video !== expanded?.video && !video.paused &&
            !document.fullscreenElement && document.pictureInPictureElement !== video) video.pause();
      }
    });
    videos.forEach(video => observer.observe(video));
  }
  const reduce=matchMedia('(prefers-reduced-motion: reduce)'), hero=$('#hero');let raf=0;
  const clamp=(n,a=0,b=1)=>Math.min(b,Math.max(a,n));
  function render(){raf=0;if(reduce.matches){hero.removeAttribute('style');return}
    const h=innerHeight,narrow=innerWidth<=700,hr=hero.getBoundingClientRect();
    // Measure only stable layout boxes. Position depends on document scroll,
    // so reversing the scroll exactly retraces each movement without a timer.
    if(hr.bottom>=0&&hr.top<h){const t=clamp(-hr.top/Math.max(1,hr.height));hero.style.setProperty('--hero-s',(1+t*(narrow?.035:.105)).toFixed(4));hero.style.setProperty('--hero-y',(t*(narrow?8:36)).toFixed(2)+'px')}
  }
  function schedule(){if(!raf)raf=requestAnimationFrame(render)}
  function sync(){window.removeEventListener('scroll',schedule);window.removeEventListener('resize',schedule);if(!reduce.matches){window.addEventListener('scroll',schedule,{passive:true});window.addEventListener('resize',schedule)}render()}
  reduce.addEventListener('change',sync);sync();window.addEventListener('pageshow',schedule);
})();

(() => {
  const strip = document.querySelector('#featured-tasks');
  const [previous, next] = document.querySelectorAll('.sample-controls button');
  function updateControls() {
    previous.disabled = strip.scrollLeft <= 2;
    next.disabled = strip.scrollLeft + strip.clientWidth >= strip.scrollWidth - 2;
  }
  function scrollCards(direction) {
    const gap = parseFloat(getComputedStyle(strip).columnGap);
    const stride = strip.firstElementChild.getBoundingClientRect().width + gap;
    const visible = Math.max(1, Math.floor(strip.clientWidth / stride));
    strip.scrollBy({ left: direction * stride * visible,
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
  }
  previous.addEventListener('click', () => scrollCards(-1));
  next.addEventListener('click', () => scrollCards(1));
  strip.addEventListener('scroll', updateControls, { passive: true });
  window.addEventListener('resize', updateControls);
  updateControls();
})();

const copyCitation = document.getElementById('copy-citation');
if (copyCitation && navigator.clipboard) {
  copyCitation.hidden = false;
  copyCitation.addEventListener('click', async () => {
    const status = document.getElementById('citation-status');
    try {
      await navigator.clipboard.writeText(document.getElementById('bibtex').textContent + '\n');
      status.textContent = 'Citation copied.';
    } catch {
      status.textContent = 'Select the BibTeX text to copy it, or download the .bib file.';
    }
  });
}
