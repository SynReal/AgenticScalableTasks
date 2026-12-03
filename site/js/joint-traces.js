/* Shared-clock, recorded-frame telemetry. No wall-clock playback or interpolation. */
(() => {
  'use strict';
  const host=document.querySelector('[data-joint-study]');
  if(!host)return;
  const heading=host.closest('#recordings')?'h3':'h2';
  host.innerHTML=`
  <div id="run-tabs" role="tablist" aria-label="Recorded executions"></div>
  <div class="rollout-window"><section id="run-panel" role="tabpanel">
    <div class="footage"><${heading} id="clip-title"></${heading}><div id="clip"></div><p id="clip-error" role="status" hidden></p></div>
    <div class="signals"><div class="signal-heading"><${heading}>Joint signals</${heading}><span>Simulation · <span id="frequency">20 Hz</span></span></div>
      <p id="trace-status" role="status">Loading joint data…</p>
      <div id="trace-body" hidden>
        <div class="trace-tools"><div id="metric" role="group" aria-label="Signal to display"></div><label class="metric-choice">Signal <select id="metric-picker" aria-label="Signal"></select></label><span class="scale-choice">Shared axis</span></div>
        <div class="stage-head"><label for="stage-menu">Stage</label><select id="stage-menu" aria-label="Jump to recorded stage"></select><span id="sample-time"></span></div>
        <div class="trace-grid">
          <div class="trace-key"><span id="scale-note"></span><span class="seek-hint" aria-hidden="true">Drag to seek</span></div><div class="y-axis" id="y-axis" aria-hidden="true"></div>
          <div class="stage-band" id="stage-band" aria-hidden="true"></div>
          <div id="plot" role="slider" tabindex="0" aria-label="Seek video by joint trace" aria-valuemin="0" aria-orientation="horizontal" aria-describedby="seek-help">
            <svg id="waves" viewBox="0 0 1000 220" preserveAspectRatio="none" aria-hidden="true"></svg>
            <div id="trace-cursor" aria-hidden="true"></div>
          </div>
          <div class="axis" id="time-axis"></div>
          <div class="trace-legend" id="legend" aria-label="Joint traces"></div>
        </div>
        <p class="sr" id="seek-help">Click or drag a trace to seek. Use the arrow keys to step one frame.</p>
      </div>
    </div>
  </section></div>
  <p class="source-note">Recorded in RoboCasa / MuJoCo. Values are simulated joint states and actuator torques, not hardware measurements or an independent task verdict.</p>
  `;
  const $=id=>document.getElementById(id), node=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text||''});
  const svg=(tag,attrs)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);return e};
  const metrics={torque:['Torque','N·m'],angle:['Angle','rad'],velocity:['Angular velocity','rad/s']};
  const colors=['#17636b','#a24572','#bf762e','#4e6395','#66893d','#8b5b91','#a44b4c'];
  const fmt=n=>n.toFixed(2).replace(/^-0\.00$/,'0.00').replace('-','−');
  function domain(lo,hi){
    if(lo===hi){const pad=Math.max(Math.abs(lo)*.05,.01);lo-=pad;hi+=pad}
    const raw=(hi-lo)/8,base=10**Math.floor(Math.log10(raw)),step=([1,2,5,10].find(n=>base*n>=raw)||10)*base;
    return [Number((Math.floor(lo/step)*step).toPrecision(10)),Number((Math.ceil(hi/step)*step).toPrecision(10))];
  }
  const axisText=n=>String(n).replace('-','−'), pretty=s=>s[0].toUpperCase()+s.slice(1).replaceAll('_',' ');
  const y=(value,[lo,hi])=>10+(hi-value)*200/(hi-lo), cache=new Map(),runs=window.RESEARCH.recordings;
  let session,video,data,frame=-1,metric='torque',phase=-1,decodeId=null,raf=null,drag=null,pendingSeek=null,domainRange=[0,1],visible=new Set([0,1,2,3,4,5,6]),legendButtons=[];
  const deck=host.querySelector('.rollout-window'),panel=$('run-panel'),reduced=matchMedia('(prefers-reduced-motion: reduce)');
  let active=-1,requested=-1,preparing,slide;
  window.ProjectMotion?.watch(deck,{threshold:.24,ready:()=>active!==-1});
  const tabs=runs.map((r,i)=>{
    const b=node('button');b.id='run-'+i;b.setAttribute('role','tab');b.setAttribute('aria-controls','run-panel');const prefix=node('span',String(i+1).padStart(2,'0'));prefix.className='tab-index';prefix.setAttribute('aria-hidden','true');b.append(prefix,r.tab||r.title);
    b.onclick=e=>open(i,false,e.detail!==0);b.onkeydown=e=>{let next=({ArrowRight:(i+1)%runs.length,ArrowLeft:(i+runs.length-1)%runs.length,Home:0,End:runs.length-1})[e.key];if(next==null)return;e.preventDefault();tabs[next].focus();open(next,false,false)};$('run-tabs').append(b);return b;
  });
  const dots=Array.from({length:7},(_,j)=>{const dot=node('i');dot.style.setProperty('--joint-color',colors[j]);$('trace-cursor').append(dot);return dot});
  function setMetric(key){metric=key;$('metric-picker').value=key;draw()}
  for(const [key,[label]] of Object.entries(metrics)){const b=node('button',label);b.dataset.metric=key;b.onclick=()=>setMetric(key);$('metric').append(b);$('metric-picker').add(new Option(label,key))}
  $('metric-picker').onchange=e=>setMetric(e.target.value);
  function buildLegend(){
    const legend=$('legend');legend.replaceChildren();legendButtons=[];
    const all=node('button','All joints');all.className='legend-all';all.onclick=()=>{visible=new Set([0,1,2,3,4,5,6]);draw()};legend.append(all);
    for(let j=0;j<7;j++){
      const b=node('button'),swatch=node('i'),name=node('b','J'+(j+1)),reading=node('span','—');reading.className='joint-reading';b.type='button';b.dataset.joint=j;b.title=`Highlight joint ${j+1}`;swatch.className='legend-dot';swatch.style.background=colors[j];b.append(swatch,name,reading);b.onclick=()=>{if(visible.size===1&&visible.has(j))visible=new Set([0,1,2,3,4,5,6]);else visible=new Set([j]);draw()};legend.append(b);legendButtons.push({b,reading})
    }
  }
  function validate(d,ref){
    if(!d||d.task!==ref.task||d.videoSha256!==ref.videoSha256||!Number.isFinite(d.fps)||d.fps<=0||!Number.isInteger(d.frames)||d.frames<2||
       !d.stages?.length||d.stages[0].first!==0||!d.stages.every((s,i)=>typeof s.name==='string'&&s.name.length&&Number.isInteger(s.first)&&s.first>=0&&s.first<d.frames-1&&(!i||s.first>d.stages[i-1].first))||
       !Object.keys(metrics).every(k=>d.signals?.[k]?.length===7&&d.signals[k].every(v=>Array.isArray(v)&&v.length===d.frames&&v.every(Number.isFinite))))throw Error('Invalid telemetry');return d;
  }
  function draw(){
    if(!data)return;const rows=data.signals[metric],unit=metrics[metric][1];
    const bounds=rows.map(row=>row.reduce(([lo,hi],v)=>[Math.min(lo,v),Math.max(hi,v)],[Infinity,-Infinity]));
    domainRange=domain(Math.min(...bounds.map(b=>b[0])),Math.max(...bounds.map(b=>b[1])));
    $('scale-note').textContent=`${metrics[metric][0]} (${unit})`;
    const [lo,hi]=domainRange, ticks=[hi,...(lo<0&&hi>0?[0]:[]),lo];
    const shapes=ticks.map(v=>svg('line',{class:v===0?'baseline':'guide',x1:0,x2:1000,y1:y(v,domainRange),y2:y(v,domainRange)}));
    $('y-axis').replaceChildren(...ticks.map(v=>{const label=node('span',axisText(v));label.style.top=`${y(v,domainRange)/2.2}%`;return label}));
    $('legend').querySelector('.legend-all').setAttribute('aria-pressed',String(visible.size===7));
    rows.forEach((row,j)=>{const d=row.map((v,i)=>(i?'L':'M')+(i*1000/(data.frames-1)).toFixed(2)+' '+y(v,domainRange).toFixed(3)).join('');shapes.push(svg('path',{class:`trace joint-${j}`,d,stroke:colors[j],opacity:visible.has(j)?1:.1}));legendButtons[j].b.setAttribute('aria-pressed',String(visible.size===1&&visible.has(j)));});
    $('waves').replaceChildren(...shapes);for(const b of $('metric').children)b.setAttribute('aria-pressed',String(b.dataset.metric===metric));if(frame>=0)paint(frame,true);
  }
  function paint(i,force=false){
    if(!data)return;i=Math.max(0,Math.min(data.frames-1,i));if(i===frame&&!force)return;frame=i;
    $('trace-cursor').style.left=`${i*100/(data.frames-1)}%`;
    legendButtons.forEach(({reading},j)=>{const v=data.signals[metric][j][i];reading.textContent=fmt(v);dots[j].style.top=`${y(v,domainRange)/2.2}%`;dots[j].hidden=!visible.has(j)});
    const time=(i/data.fps).toFixed(2)+' s';$('sample-time').textContent=time;$('sample-time').title='Video frame '+i;$('plot').setAttribute('aria-valuenow',i);$('plot').setAttribute('aria-valuetext',`${time}, frame ${i}`);
    const k=i===data.frames-1?data.stages.length:data.stages.findLastIndex(s=>s.first<=i);if(k!==phase||force){phase=k;$('stage-menu').selectedIndex=k;Array.from($('stage-band').children).forEach((b,j)=>b.classList.toggle('active',j===k))}
  }
  function atTime(t){if(data)paint(Math.floor(t*data.fps+1e-5))}
  function seek(i){if(!data||video.error)return;i=Math.max(0,Math.min(data.frames-1,i));if(video.readyState===0){pendingSeek=i;return}video.currentTime=i/data.fps;paint(i)}
  function stopClock(){if(decodeId!==null)video.cancelVideoFrameCallback(decodeId);decodeId=null;if(raf!==null)cancelAnimationFrame(raf);raf=null}
  function spin(){stopClock();if(!data||!video||video.paused||video.ended||video.seeking)return;if(video.requestVideoFrameCallback)decodeId=video.requestVideoFrameCallback((_,m)=>{decodeId=null;if(!video.seeking)atTime(m.mediaTime);spin()});else raf=requestAnimationFrame(()=>{raf=null;atTime(video.currentTime);spin()})}
  function setup(){
    phase=-1;frame=-1;visible=new Set([0,1,2,3,4,5,6]);$('frequency').textContent=`${data.fps} Hz`;$('plot').setAttribute('aria-valuemax',data.frames-1);buildLegend();
    const options=[],bands=[];data.stages.forEach((s,i)=>{const label=pretty(s.name),o=node('option',`${label} · ${(s.first/data.fps).toFixed(2)} s`);o.value=s.first;options.push(o);const b=node('button');b.tabIndex=-1;b.title=`Jump to ${label}`;b.style.flexGrow=(data.stages[i+1]?.first??data.frames-1)-s.first;b.onclick=()=>seek(s.first);bands.push(b)});const end=node('option','End of recording');end.value=data.frames-1;options.push(end);$('stage-menu').replaceChildren(...options);$('stage-band').replaceChildren(...bands);$('time-axis').replaceChildren(...[0,.5,1].map(f=>node('span',`${((data.frames-1)*f/data.fps).toFixed(f?2:0)} s`)));$('trace-status').hidden=true;$('trace-body').hidden=false;draw();atTime(video.currentTime);spin();
  }
  function status(text,retry){const s=$('trace-status');$('trace-body').hidden=true;s.hidden=false;s.replaceChildren(text);if(retry){const b=node('button','Retry');b.onclick=retry;s.append(' ',b)}}
  function installTrace(i,d,pending){
    if(d){data=d;setup()}else if(pending){status('Loading joint data…')}else if(runs[i].trace){status('Joint data unavailable. The video can still play.',()=>open(i,true))}else status('Video only. No joint data is available for this recording.');
  }
  function present(i,d,pending){
    session?.abort();session=new AbortController();const {signal}=session;if(video){stopClock();video.pause();video.removeAttribute('src');video.load()}
    active=i;data=null;drag=null;pendingSeek=null;frame=-1;phase=-1;const r=runs[i];tabs.forEach((b,j)=>{b.setAttribute('aria-selected',i===j);b.tabIndex=i===j?0:-1});panel.setAttribute('aria-labelledby',tabs[i].id);panel.dataset.run=String(i);$('clip-title').textContent=r.title;$('clip-error').hidden=true;video=node('video');Object.assign(video,{controls:true,playsInline:true,preload:'metadata',poster:r.poster||''});video.setAttribute('aria-label',r.title);$('clip').replaceChildren(video);
    const listen=(evt,fn)=>video.addEventListener(evt,fn,{signal});listen('loadedmetadata',()=>{if(pendingSeek!==null){seek(pendingSeek);pendingSeek=null}});listen('playing',spin);listen('pause',()=>{stopClock();atTime(video.currentTime)});listen('seeking',()=>{stopClock();atTime(video.currentTime)});listen('seeked',()=>{atTime(video.currentTime);spin()});listen('timeupdate',()=>{if(video.paused||video.seeking||!video.requestVideoFrameCallback)atTime(video.currentTime)});listen('ended',()=>{stopClock();atTime(video.currentTime)});listen('error',()=>{stopClock();const e=$('clip-error');e.hidden=false;const b=node('button','Retry video');b.onclick=()=>open(i,true);e.replaceChildren('Video unavailable. ',b);status('No synchronized frame to display.')});video.src=r.src;
    installTrace(i,d,pending);
    window.ProjectMotion?.flush();
  }
  async function open(i,retry=false,animate=true){
    if(requested===i&&!retry)return;
    preparing?.abort();slide?.skipTransition();requested=i;
    const controller=preparing=new AbortController(),{signal}=controller,r=runs[i];
    if(i===active&&!retry&&(data||!runs[i].trace)){panel.removeAttribute('aria-busy');return}
    panel.setAttribute('aria-busy','true');video?.pause();
    // Prepare the incoming chart before capturing. Never hold a document
    // transition open across a fetch or display a prior run under a new label.
    let d=r.trace&&cache.get(r.trace.file),pending=false,receipt;
    if(!d&&r.trace){
      pending=true;
      receipt=(async()=>{try{const res=await fetch(r.trace.file,{signal});if(!res.ok)throw Error('Unavailable');d=validate(await res.json(),r.trace);cache.set(r.trace.file,d)}catch{/* Show an explicit status in the matching panel. */}finally{pending=false}})();
      // A slow or lost data request must not hold the recording hostage.
      let timer;await Promise.race([receipt,new Promise(resolve=>{timer=setTimeout(resolve,280)})]);clearTimeout(timer);
    }
    if(signal.aborted)return;
    const commit=()=>{if(signal.aborted)return;present(i,d,pending);panel.removeAttribute('aria-busy');if(pending)receipt.then(()=>{if(active===i&&!signal.aborted&&!video.error)installTrace(i,d,false)})};
    if(active<0||retry||!animate||reduced.matches||!document.startViewTransition){commit();return}
    window.ProjectMotion?.settle(deck);const root=document.documentElement;
    root.dataset.rolloutTravel=i>active?'next':'previous';
    const transition=slide=document.startViewTransition(commit);
    const finish=()=>{if(slide===transition){delete root.dataset.rolloutTravel;slide=null}};
    transition.finished.then(finish,finish);
  }
  reduced.addEventListener('change',()=>{if(reduced.matches)slide?.skipTransition()});
  window.addEventListener('scroll',()=>slide?.skipTransition(),{passive:true});
  $('stage-menu').onchange=e=>seek(Number(e.target.value));const plot=$('plot');function scrub(e){const box=plot.getBoundingClientRect();seek(Math.round((e.clientX-box.left)/box.width*(data.frames-1)))}
  plot.onpointerdown=e=>{if(!data||e.button!==0||!e.isPrimary)return;e.preventDefault();plot.focus({preventScroll:true});drag={id:e.pointerId,resume:!video.paused};video.pause();plot.setPointerCapture(e.pointerId);scrub(e)};plot.onpointermove=e=>{if(data&&drag?.id===e.pointerId)scrub(e)};plot.onlostpointercapture=e=>{if(drag?.id===e.pointerId){const resume=drag.resume;drag=null;if(resume)video.play().catch(()=>{})}};plot.onkeydown=e=>{if(!data)return;const n=e.shiftKey?data.fps:1;const target=({ArrowRight:frame+n,ArrowLeft:frame-n,ArrowUp:frame+n,ArrowDown:frame-n,Home:0,End:data.frames-1})[e.key];if(target!==undefined){e.preventDefault();video.pause();seek(target)}};document.addEventListener('visibilitychange',()=>{if(document.hidden)video?.pause()});
  if(host.hasAttribute('data-lazy')&&'IntersectionObserver' in window){
    const lazy=new IntersectionObserver(entries=>{if(entries.some(e=>e.isIntersecting)){lazy.disconnect();if(requested<0)open(0)}},{rootMargin:'320px 0px'});lazy.observe(host);
  }else open(0);
})();
