'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const tell = (id, value) => { $(id).textContent = value; };
  const fmt = (v,d=2) => v.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
  const signed = (v,d=1) => (v>0?'+':'')+fmt(v,d);
  const colors = ['#4c6264','#66e0be','#ffad69','#ebc5ec'];
  const info = {
    original:'The original 40 sites for this source were used in development. Each has a separate spring calibration visit.',
    repeat:'Keep the same sites and calibration records. Change the motion, pose, surface shape and measurement noise.',
    new:'Use disjoint regions from the same captures and new trajectories with a second motion harmonic. Each region has its own calibration.',
    drift:'Repeat the new trajectories with a common shift of ±4 mm plus per-pixel noise on both materials. The same-pixel difference cancels this simulated drift.',
    changed:'Shift only the target error by ±4 mm. A fresh probe reading cannot reveal this shift. The earlier material difference is now stale.'
  };
  const names = {spring:'Spring only',relative:'Relative motion',phase:'First-visit sinusoid',pose:'Previous pose',
    probe:'Probe only',stored:'Stored correction',static:'Matched without motion',reversed:'Reversed ray order',matched:'Matched correction'};
  let evidence, replay, registration, active, timer;
  const trials = new Map();
  const cells = [];
  function element(parent,tag,attrs,content) {
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    if(content!==undefined) el.textContent=content;
    parent.append(el);
    return el;
  }
  const line=(root,x1,y1,x2,y2,stroke,width=1,dash='none')=>
    element(root,'line',{x1,y1,x2,y2,stroke,'stroke-width':width,'stroke-dasharray':dash});
  const label=(root,x,y,content,fill,sz=12,anchor='start')=>
    element(root,'text',{x,y,fill,'font-size':sz,'text-anchor':anchor},content);
  const xAxis=ms=>40+495*ms/3100;
  function plotCommand(){
    const svg=$('command');
    svg.replaceChildren();
    const limit=Math.max(1,Math.ceil(Math.max(...active.visual_mm.map(Math.abs))));
    const y=v=>102-v*73/limit;
    for(const value of [-limit,0,limit]){
      line(svg,40,y(value),535,y(value),value?'#435554':'#8ca7a1');
      label(svg,29,y(value)+5,signed(value,0),'#bbceca',14,'end');
    }
    for(let i=0;i<=3;i++) label(svg,xAxis(i*1000),202,i+' s','#bbceca',14,'middle');
    const locked=xAxis(active.freeze_ms),touch=xAxis(2650+active.touch_ms);
    line(svg,locked,24,locked,176,'#83a39a',1,'4 3');
    label(svg,locked-6,16,'Lock','#b1c9c3',13,'end');
    line(svg,touch,24,touch,176,'#ffad69',1,'4 3');
    label(svg,touch+4,16,'Touch','#ffad69',13);
    const pts=active.visual_mm.map((v,k)=>xAxis(replay.delay+k*replay.period)+','+y(v));
    element(svg,'polyline',{points:pts.join(' '),stroke:'#66e0be','stroke-width':3,fill:'none'});
    element(svg,'line',{id:'cursor',y1:25,y2:176,stroke:'#e4efeb','stroke-width':1.3});
    element(svg,'circle',{id:'handle',r:6,fill:'#f6fcf8',stroke:'#143e35','stroke-width':1.8});
    active.y=y;
  }
  function show(k){
    const t=replay.delay+k*replay.period;
    $('frame').value=k;
    const m=active.masks[k];
    let paired=0;
    for(let c=0;c<m.length;c++){
      const code=Number(m[c]);
      const match=(code&4)!==0;
      cells[c].setAttribute('fill',colors[code&3]);
      cells[c].setAttribute('stroke',match?'#f9fff8':'none');
      paired+=Number(match);
    }
    const value=active.visual_mm[k];
    for(const x of ['x1','x2']) $('cursor').setAttribute(x,xAxis(t));
    $('handle').setAttribute('cx',xAxis(t));
    $('handle').setAttribute('cy',active.y(value));
    tell('time',fmt(t/1000,3)+' s');
    tell('pairs',paired);
    tell('delta',signed(value,2)+' mm');
    tell('force',fmt(active.force_n[k])+' N');
    tell('phase',t>=2650+active.touch_ms?'Contact':t>=active.freeze_ms?'Locked':paired?'Matching':'Observing');
  }
  function stop(){
    clearInterval(timer);
    timer=null;
    tell('play','Play');
  }
  function select(){
    stop();
    active=trials.get(Number($('site').value));
    const {spring,matched}=active.arms;
    const ms=r=>r.touch_ms===0?'on time':Math.abs(r.touch_ms)+' ms '+(r.touch_ms<0?'early':'late');
    tell('case','First touch · Spring '+ms(spring)+' · Matched '+ms(matched));
    plotCommand();
    show(Math.round((active.freeze_ms-replay.delay)/replay.period));
  }
  function groupPlot(groups){
    const root=$('plot'), small=window.innerWidth<680;
    const width=small?365:710, left=small?39:76, end=width-(small?10:28), bottom=258;
    root.setAttribute('viewBox','0 0 '+width+' 274');
    root.replaceChildren();
    const max=Math.max(...groups.flat());
    const step=Math.max(25,Math.ceil(max/200)*50),limit=4*step;
    const x=v=>left+(end-left)*v/limit;
    for(let i=0;i<=4;i++){
      line(root,x(step*i),28,x(step*i),bottom,'#c8d6d0');
      label(root,x(step*i),17,step*i,'#34564c',small?11:14,'middle');
    }
    groups.forEach(([spring,matched],i)=>{
      const y=43+i*29;
      label(root,left-12,y+4,'#'+i,'#34564c',small?11:14,'end');
      line(root,x(spring),y,x(matched),y,'#83aa9c',2);
      element(root,'circle',{cx:x(spring),cy:y,r:6,fill:'#e6eee9',stroke:'#006455','stroke-width':2});
      element(root,'circle',{cx:x(matched),cy:y,r:5.5,fill:matched<spring?'#006455':'#ab522b'});
      element(root,'title',{},'Scene '+i+' · spring '+fmt(spring)+' ms · matched '+fmt(matched)+' ms');
    });
  }
  function report(){
    const source=$('source').value, g=$('group').value;
    const {metrics:m,effects:e,geometry:q}=evidence.summary[source][g];
    tell('description',info[g]);
    $('numbers').replaceChildren();
    for(const [title,v] of [['Spring MAE',fmt(m.spring.timing_ms)+' ms'],['Matched MAE',fmt(m.matched.timing_ms)+' ms'],
        ['Visual input used',q.active+' / 40'],['Minimum pairs',q.min_matches]]){
      const box=document.createElement('div'), strong=document.createElement('strong');
      box.textContent=title;
      strong.textContent=v;
      box.append(strong);
      $('numbers').append(box);
    }
    const records=evidence.records.filter(r=>r.source===source&&r.groups[g]);
    const groups=Array.from({length:8},(_,i)=>['spring','matched'].map(a=>
      records.filter(r=>r.scene===i).reduce((s,r)=>s+Math.abs(r.groups[g][a].touch_ms),0)/5));
    groupPlot(groups);
    tell('wins',e.spring.wins+' / 40 trials improved');
    const interval=effect=>'['+effect.interval.map(v=>fmt(v)).join(', ')+'] ms';
    tell('effect','Spring minus matched was '+signed(e.spring.mean,2)+' ms. The 99.17% interval was '+interval(e.spring)+
      '. Each scene contributes five trials. Orange marks a scene where matching did not improve the mean.');
    $('comparison').replaceChildren();
    for(const [arm,r] of Object.entries(m)){
      const row=$('comparison').insertRow();
      if(arm==='matched') row.className='current';
      for(const value of [names[arm],fmt(r.timing_ms),fmt(r.mae_n,4),fmt(r.axial_p95,3),r.loss_cases]) row.insertCell().textContent=value;
    }
    tell('stored',e.stored?'Stored minus matched was '+signed(e.stored.mean,2)+' ms, with interval '+interval(e.stored)+
      '. Positive values favor live matching.':'No stored-only arm was run in this stress test.');
  }
  function alignment(){
    const region=$('regions').value;
    $('alignment').replaceChildren();
    const labels={same:'No shift',one:'1 pixel',three:'3 pixels',diagonal:'2 × 2 diagonal'};
    for(const condition of Object.keys(labels)){
      for(const source of ['S4','S5']){
        const s=registration.summary[[source,region,condition].join('-')];
        if(!s) continue;
        const row=$('alignment').insertRow();
        if(condition==='diagonal')row.className='current';
        const cells=[source+' · '+labels[condition],...['spring','matched','registered'].map(a=>fmt(s.metrics[a].timing_ms)),s.correct+' / 40'];
        for(const value of cells) row.insertCell().textContent=value;
      }
    }
    const diagonal=['S4','S5'].map(k=>registration.summary[k+'-new-diagonal']);
    const n=diagonal.reduce((sum,s)=>sum+s.correct,0);
    tell('diagonal',region==='new'?'The diagonal challenge recovered the exact translation in '+n+' of 80 trials. Both sources beat spring feedback. For S5, the interval for the extra gain over fixed pixels includes zero. The full challenge did not pass.':'The original sites informed development. Select New sites to see the diagonal challenge.');
  }
  async function load(name){
    const res=await fetch('data/occlusion/'+name+'.json');
    if(!res.ok) throw Error('Unavailable data');
    return res.json();
  }
  async function init(){
    [evidence,replay,registration]=await Promise.all([load('results'),load('trace'),load('alignment')]);
    for(const item of replay.traces) trials.set(item.seed,item);
    for(const r of evidence.records.filter(r=>!r.fresh)){
      const arms=r.groups.original;
      const seed=arms.matched.seed;
      trials.get(seed).arms=arms;
      $('site').add(new Option(r.source+' · Scene '+r.scene+' · Site '+(r.site+1),seed));
    }
    for(let i=0;i<121;i++){
      cells.push(element($('grid'),'rect',{x:30*(i%11)+3,y:30*Math.floor(i/11)+3,width:24,height:24,rx:5,'stroke-width':2.4}));
    }
    $('frame').max=replay.traces[0].masks.length-1;
    $('frame').oninput=()=>{stop();show(Number($('frame').value));};
    $('site').onchange=select;
    $('freeze').onclick=select;
    $('play').onclick=()=>{
      if(timer){ stop();return; }
      let k=Number($('frame').value);
      if(k>=Number($('frame').max)||k===52) k=0;
      show(k);
      tell('play','Pause');
      timer=setInterval(()=>{show(++k);if(k>=Number($('frame').max))stop();},100);
    };
    $('source').onchange=report;
    $('group').onchange=report;
    $('failure').onclick=()=>{$('group').value='changed';report();$('results').scrollIntoView();};
    window.addEventListener('resize',report);
    window.addEventListener('pagehide',stop);
    $('regions').onchange=alignment;
    select();report();alignment();
    $('content').hidden=false;
    $('status').hidden=true;
    if(location.hash==='#results') $('results').scrollIntoView();
  }
  init().catch(()=>tell('status','Could not load the study. Reload the page to retry.'));
})();
