'use strict';
(() => {
  const byId = id => document.getElementById(id);
  const set = (id, text) => {byId(id).textContent = text;};
  const fmt = (n, places=2) => n.toLocaleString('en-US', {minimumFractionDigits:places,maximumFractionDigits:places});
  const units = n => n == null ? '—' : fmt(n)+' mm';
  const methods = {spring:'Spring',phase:'First-visit ToF fit',stored:'Stored map',matched:'Paired probe',nominal:'No angle update',static:'Frozen shape',rim:'Stripe motion only',tof:'ToF motion only',dark:'Projector off',live:'Live calibration',guarded:'Guarded live'};
  const groups = {
    clean:['Stable errors','The two visits share the same depth errors. The live estimate starts from the current approach alone.'],
    constant:['Before the visit','The target bias changes by ±4 mm between visits. The probe bias stays fixed.'],
    early:['During the sweep','A ±4 mm change develops from 0.12 to 0.36 s, during the initial thirteen exposures.'],
    ramp:['During approach','Target errors develop over time with independent onset and duration. The final change is between 2 and 6 mm in either direction.'],
    mount:['Mounting error','Projection angle errors have a standard deviation equivalent to 1.5 mm at the target.'],
    outage:['Rim outage','The initial stripe and probe reference are present. Rim images are unavailable while the target bias changes.'],
    late:['Late step','Target depth changes by ±4 mm between 2.16 and 2.20 s, near occlusion.'],
    original:['Original sites','The 80 development cases used to select the method.'],
    repeat:['Repeated sites','The earlier sites with independent new motion.'],
    new:['Previous new sites','The disjoint sites from the earlier occlusion study.'],
    drift:['Shared drift','A common offset affects both surfaces on the earlier study sites.'],
    changed:['Target changes alone','The target-only perturbation that defeated the paired probe in the earlier study.']
  };
  const primary=['clean','constant','early','ramp'];
  const phases={sweep:'Surface',cap:'Probe',rim:'Rim',off:'Off'};
  let traces, result, example, timer;
  const chart=byId('trend'), canvas=byId('image'), ctx=canvas.getContext('2d');
  const width=canvas.width, height=canvas.height;
  function svg(type, attrs, label=''){
    const el=document.createElementNS('http://www.w3.org/2000/svg',type);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    el.textContent=label;
    chart.append(el);
    return el;
  }
  const x=t=>43+491*t/3100;
  function plot(){
    chart.replaceChildren();
    const data=example.frames;
    const limit=Math.max(2,Math.ceil(Math.max(...data.flatMap(f=>[f.cmd,f.rim,f.raw].map(Math.abs)))));
    const y=v=>91-65*v/limit;
    for(const v of [-limit,0,limit]){
      svg('line',{x1:43,x2:534,y1:y(v),y2:y(v),stroke:v?'#3c5352':'#86a39d'});
      svg('text',{x:34,y:y(v)+5,fill:'#bfd4ce','font-size':15,'text-anchor':'end'},v);
    }
    for(let j=0;j<4;j++)svg('text',{x:x(j*1000),y:190,fill:'#bfd4ce','font-size':15,'text-anchor':'middle'},j+' s');
    for(const [t,label] of [[1600,'Fit'],[example.touch,'Touch']]){
      svg('line',{x1:x(t),x2:x(t),y1:20,y2:161,'stroke-dasharray':'5 4',stroke:'#87a19a'});
      svg('text',{x:x(t),y:14,fill:'#cadad4','font-size':14,'text-anchor':'middle'},label);
    }
    for(const [key,color] of [['raw','#a0b6bf'],['rim','#ffad69'],['cmd','#66e0be']]){
      let start=true,d='';
      data.forEach((f,k)=>{
        if(f[key]==null){start=true;return;}
        d+=(start?'M':'L')+x(k*traces.period+traces.delay)+' '+y(f[key])+' ';
        start=false;
      });
      if(d)svg('path',{d,fill:'none',stroke:color,'stroke-width':key==='cmd'?3.2:2.2});
    }
    svg('line',{id:'cursor',y1:22,y2:161,stroke:'#ffffff','stroke-width':1.6});
  }
  function show(k){
    const t=traces.delay+k*traces.period,f=example.frames[k];
    byId('frame').value=k;
    for(const key of ['x1','x2'])byId('cursor').setAttribute(key,x(t));
    const pixels=ctx.createImageData(width,height);
    if(f.image){
      const raw=atob(f.image);
      for(let i=0;i<raw.length;i++){
        const intensity=raw.charCodeAt(i);
        pixels.data.set([intensity*.91,6+intensity,9+intensity*.96,255],4*i);
      }
    }
    ctx.putImageData(pixels,0,0);
    byId('missing').hidden=!!f.image;
    set('missing',f.phase==='off'?'Between exposures':'Stripe unavailable');
    set('phase',phases[f.phase]);
    set('clock',fmt(t/1000,3)+' s');
    set('bias',units(f.bias));set('cmd',units(f.cmd));set('force',fmt(f.force)+' N');
    document.querySelectorAll('.jumps button').forEach(b=>b.setAttribute('aria-pressed',example.frames[+b.dataset.k].phase===f.phase));
  }
  function stop(){clearInterval(timer);timer=null;set('play','Play');}
  function jump(k){stop();show(k);}
  function loadTrace(){
    example=traces.traces[+byId('trace').value];
    plot();
    jump(53);
    set('when','Seed '+example.seed+'  ·  First touch at '+fmt(example.touch/1000,3)+' s');
  }
  function elem(type,label){
    const tag=document.createElement(type);
    tag.textContent=label;
    return tag;
  }
  function row(tbody,items,active=false){
    const tr=document.createElement('tr');
    if(active)tr.className='current';
    tr.append(...items.map(v=>elem('td',v)));
    byId(tbody).append(tr);
  }
  function results(){
    const src=byId('source').value, key=byId('condition').value;
    const guarded=key.startsWith('guarded_'), group=key.replace(/^guarded_/,'');
    const candidate=guarded?'guarded':'live';
    const ds=guarded?result.followup:result.confirmation.summary[src][group]?result.confirmation:result.replay;
    const summary=ds.summary[src][group],m=summary.metrics;
    const kind=guarded?'Guarded follow-up':primary.includes(group)?'Confirmation':ds===result.confirmation?'Stress test':'Replay';
    const lost=guarded&&group==='outage';
    const check=summary.checks;
    const verdict=lost?'The controller returned to spring feedback.':primary.includes(group)
      ? Object.values(check).every(Boolean)?'All criteria passed for this source and condition.':'One or more criteria failed. See methods and limits.'
      :'';
    set('context',kind+' · '+groups[group][1]+' '+verdict);
    byId('numbers').replaceChildren();
    for(const [title,value] of [['Spring',fmt(m.spring.timing_ms)+' ms'],['Stored map',fmt(m.stored.timing_ms)+' ms'],['Live',fmt(m[candidate].timing_ms)+' ms'],['Pre-contact use',summary.active+' / 40']]){
      const tile=elem('div',title);tile.append(elem('strong',value));byId('numbers').append(tile);
    }
    const high=Math.max(...Object.values(m).map(v=>v.timing_ms));
    for(const id of ['bars','methods','cases'])byId(id).replaceChildren();
    for(const [key,label] of Object.entries(methods)){
      if(!m[key])continue;
      const v=m[key],b=elem('div',label),line=document.createElement('span');
      b.className=key===candidate?'bar live':'bar';
      line.style.width=(100*v.timing_ms/high)+'%';
      b.append(line,elem('b',fmt(v.timing_ms)+' ms'));
      byId('bars').append(b);
      row('methods',[label,fmt(v.timing_ms),fmt(v.mae_n,4),fmt(v.axial_p95,3),v.loss_ms],key===candidate);
    }
    const stat=summary.effects.stored,range=stat.interval;
    set('interval','Live calibration reduced absolute error against the map in '+stat.wins+' of 40 cases. Mean gain '+fmt(stat.mean)+' ms. The paired interval spans '+fmt(range[0])+' to '+fmt(range[1])+' ms. '+(primary.includes(group)?'The 99.6875% intervals account for 16 primary comparisons.':'This interval is descriptive.'));
    const gain=r=>Math.abs(r.stored.touch_ms)-Math.abs(r[candidate].touch_ms);
    const cases=ds.records.filter(r=>r.source===src&&r.groups[group]).map(r=>r.groups[group]).sort((a,b)=>gain(a)-gain(b));
    for(const a of cases)row('cases',[a[candidate].seed,a.spring.touch_ms,a.stored.touch_ms,a[candidate].touch_ms,gain(a)]);
  }
  function init([confirmation,replay,frames,followup,guardedFrames]){
    traces=guardedFrames;
    for(const t of traces.traces)t.group='guarded_'+t.group;
    traces.traces.push(...frames.traces);
    result={confirmation,replay,followup};
    for(const key of Object.keys(followup.summary.S4)){
      groups['guarded_'+key]=['Guarded · '+groups[key][0],groups[key][1]];
    }
    traces.traces.forEach((v,i)=>byId('trace').add(new Option(v.source+' · '+groups[v.group][0],i)));
    for(const id of [...Object.keys(followup.summary.S4).map(k=>'guarded_'+k),...Object.keys(groups).filter(k=>!k.startsWith('guarded_'))]){
      byId('condition').add(new Option(groups[id][0],id));
    }
    byId('trace').value=traces.traces.findIndex(v=>v.group==='guarded_ramp');
    byId('condition').value='guarded_ramp';
    byId('trace').onchange=()=>{
      loadTrace();
      byId('source').value=example.source;byId('condition').value=example.group;results();
    };
    for(const id of ['source','condition'])byId(id).onchange=()=>{
      results();
      const j=traces.traces.findIndex(v=>v.group===byId('condition').value&&v.source===byId('source').value);
      if(j>=0){byId('trace').value=j;loadTrace();}
      else set('when','Earlier sites have tables only. The replay above is unchanged.');
    };
    byId('frame').oninput=e=>jump(+e.target.value);
    byId('touch').onclick=()=>jump(Math.min(example.frames.length-1,Math.ceil((example.touch-traces.delay)/traces.period)));
    for(const btn of document.querySelectorAll('.jumps button'))btn.onclick=()=>jump(+btn.dataset.k);
    byId('play').onclick=()=>{
      if(timer){stop();return;}
      let k=+byId('frame').value;
      if(k===example.frames.length-1)k=0;
      set('play','Pause');
      timer=setInterval(()=>{show(k++);if(k===example.frames.length)stop();},85);
    };
    results();loadTrace();
    byId('status').hidden=true;byId('content').hidden=false;
  }
  Promise.all(['confirmation','replay','trace','followup','guarded-trace'].map(async n=>{
    const r=await fetch('data/first-visit/'+n+'.json');
    if(!r.ok)throw Error(n);
    return r.json();
  })).then(init).catch(()=>set('status','The study files could not be loaded. Serve the docs directory over HTTP and reload.'));
})();
