'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const sum = values => values.reduce((x,y)=>x+y,0);
  const mean = values => sum(values)/values.length;
  async function read(name) {
    const response=await fetch('data/transfer/'+name+'.json');
    if(!response.ok) throw Error('Study unavailable');
    return response.json();
  }
  const node = (parent,tag,attributes,content) => {
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [name,value] of Object.entries(attributes)) el.setAttribute(name,value);
    if(content!==undefined) el.textContent=content;
    parent.append(el);
  };
  function chart(id,rows,colors,ink) {
    const plot=$(id), w=Math.max(plot.clientWidth,215), small=w<550;
    const left=small?86:154, step=small?46:41;
    const max=Math.max(0.01,...rows.flatMap(row=>row.slice(1)));
    const font=small?11:14;
    plot.setAttribute('viewBox','0 0 '+w+' '+step*rows.length);
    plot.replaceChildren();
    rows.forEach(([label,...values],index)=>{
      const y=step*(index+.5);
      node(plot,'text',{x:0,y:y+4,'font-size':font,fill:ink},label);
      values.forEach((value,k)=>{
        const top=y+(k-(values.length-1)/2)*16;
        const width=(w-left-(small?50:72))*value/max;
        const fill=values.length===1?colors[index]:colors[k];
        node(plot,'rect',{x:left,y:top-5,width,height:10,rx:2,fill});
        node(plot,'text',{x:left+width+6,y:top+4,'font-size':font,fill:ink},value.toFixed(2));
      });
    });
  }
  function row(id,fields,current=false) {
    const tr=$(id).insertRow();
    if(current) tr.className='current';
    for(const value of fields) tr.insertCell().textContent=value;
  }
  const names={fabric:'Fabric',ceramic:'Ceramic',fakeleather:'Synthetic leather',whiteglass:'White glass',
    epvc:'Expanded PVC',pp:'Polypropylene',mdf:'MDF',blackpaper:'Black paper',acryl:'Acrylic',
    acryl1mm:'Acrylic · 1 mm',acryl2mm:'Acrylic · 2 mm',acryl3mm:'Acrylic · 3 mm'};
  const materialName=k=>names[k]||k[0].toUpperCase()+k.slice(1);
  const methods=['raw_mm','full_mm','half_mm','lookup_mm'];
  function summarize(rows) {
    const perMaterial=new Map();
    for(const r of rows) {
      if(!r.n) continue;
      if(!perMaterial.has(r.material)) perMaterial.set(r.material,{n:0,values:[0,0,0,0]});
      const current=perMaterial.get(r.material);
      current.n+=r.n;
      methods.forEach((key,i)=>current.values[i]+=r[key]*r.n);
    }
    const collected=Array.from(perMaterial.values());
    return methods.map((_,i)=>mean(collected.map(m=>m.values[i]/m.n)));
  }
  function stage(data) {
    const material=$('material').value, gap=+$('gap').value, mhz=parseInt($('frequency').value,10);
    const rows=data.stage.filter(r=>r.gap===gap && r.mhz===mhz && (material==='all'||material===r.material));
    const values=summarize(rows);
    const labels=['Raw','Full transfer','Half transfer','Lookup'];
    chart('stageBars',labels.map((name,i)=>[name,values[i]]),['#91a8b0','#ffc290','#dda778','#6be5bf'],'#f6faf6');
    const delta=values[0]-values[3];
    $('stageNote').textContent='Lookup '+(delta>0?'lowered':'raised')+' error by '+Math.abs(delta).toFixed(2)+' mm compared with raw readings. Lowest error here came from '+labels[values.indexOf(Math.min(...values))].toLowerCase()+'.';
    $('bands').replaceChildren();
    [[650,'650–790 mm'],[800,'800–990 mm'],[1000,'1,000–1,150 mm']].forEach(([lo,label])=>{
      const subset=rows.filter(r=>r.start===lo);
      row('bands',[label,...summarize(subset).map(v=>v.toFixed(2)),sum(subset.map(r=>r.n)).toLocaleString('en-US')]);
    });
    const poses=Array.from({length:13},(_,i)=>summarize(rows.filter(r=>r.pose===i))[3]);
    $('orientation').textContent='Across 13 orientation IDs, lookup error ranged from '+Math.min(...poses).toFixed(2)+' to '+Math.max(...poses).toFixed(2)+' mm. The archive does not specify the angle of each ID.';
  }
  function sensor(data) {
    const source=$('source').value, split=$('split').value, focal=$('focal').value;
    const summary=data.summary[source], scores=summary.scores;
    $('focalLabel').hidden=split!=='angles';
    $('overall').replaceChildren();
    for(const [key,name] of [['raw','Raw'],['pixel','Pixel median'],['nearest','Nearest range'],['combined','Combined']]) {
      const el=document.createElement('div'), value=document.createElement('strong');
      el.textContent=name;value.textContent=scores[key].mae.toFixed(2)+' mm';
      el.append(value);$('overall').append(el);
    }
    let rows, note;
    if(split==='scenes') {
      rows=data[source].map(r=>['Scene '+r.scene,r.metrics.raw.mae,r.metrics.combined.mae]);
      note='Each scene has equal weight. '+summary.effects.raw.wins+' of 8 improved over raw readings. '+summary.effects.pixel.wins+' of 8 improved over the pixel median.';
    } else {
      const angle=split==='angles';
      const entries=angle?summary.angles[focal]:summary.ranges;
      const labels=angle?['0–25°','25–45°','45–65°','65–90°']:['<0.65 m','0.65–0.85 m','0.85–1.05 m','1.05–1.25 m','≥1.25 m'];
      rows=entries.map((r,i)=>[labels[i],r.raw,r.combined]).filter(r=>r[1]!==undefined);
      note='Each bin includes scenes with at least 200 usable pixels. Values above the chart are overall means. ';
      note+=angle?'Angles are estimates from the reference surfaces. Change the focal length in pixels to check their sensitivity.':'Range comes from registered stereo. Bins use the lower edge and exclude the upper edge.';
    }
    $('detail').textContent=note;
    chart('sceneBars',rows,['#808f90','#006455'],'#18362f');
  }
  function control(data) {
    const id=$('cohort').value;
    const labels={spring:'Spring only',released:'Released rim',paired:'Probe pairing',full_motion:'Full motion',
      half_motion:'Half motion',guarded:'Guarded',bank:'Offline correction',hybrid:'Offline + probe',bank_guarded:'Offline + guard'};
    const m=data.summary[id].metrics;
    $('controllers').replaceChildren();
    for(const [arm,s] of Object.entries(m))
      row('controllers',[labels[arm],s.timing_ms.toFixed(1),s.mae_n.toFixed(4),s.saturated],arm==='guarded');
    const n=id==='measured'?80:40;
    $('decision').textContent='The guard accepted absolute readings at least once in '+m.guarded.accepted+' of '+n+' cases. Otherwise it used half the measured change at the rim. Near limit counts cases with a visual correction over 10.9 mm in magnitude.';
  }
  function anchors(data) {
    const group=$('challenge').value;
    const {metrics,effects}=data.summary[group];
    const labels={spring:'Spring only',released:'Original rim',paired:'Pairing',regularized:'Regularized',
      half_motion:'Half motion',guarded:'Guarded',split:'Two anchors'};
    const keys=Object.keys(labels);
    chart('anchorBars',keys.map(key=>[labels[key],metrics[key].timing_ms]),
      keys.map(k=>k==='split'?'#6be5bf':k==='guarded'?'#ffc290':'#91a8b0'),'#f6faf6');
    const n=group==='S4'||group==='uniform'?40:80;
    const delta=effects.guarded.mean;
    const [left,right]=effects.guarded.interval;
    const message=delta===0?'The two methods tied.':'Two anchors '+(delta>0?'lowered':'raised')+
      ' timing error by '+Math.abs(delta).toFixed(1)+' ms compared with the original guard.';
    $('anchorNote').textContent=message+' Both anchors passed at least once in '+metrics.split.accepted+' of '+n+' cases.';
    const unit=group==='S4'?'eight scene pairs':'trajectories';
    $('contrast').textContent='Guarded minus two anchors, 98.33% interval across '+unit+' ['+
      left.toFixed(1)+', '+right.toFixed(1)+'] ms. Positive values favor two anchors. '+
      (group==='uniform'?'This counterexample uses the same uniform offset on the tool and surface.':'');
  }
  function support(data) {
    const names={joint:'Shared spatial',transfer:'Different by ±3 mm',variable:'Variable difference',
      uniform:'Shared uniform',S4:'S4 errors',S5:'S5 errors'};
    for(const [key,label] of Object.entries(names)){
      const scores=data.summary[key].metrics;
      const n=key==='joint'||key==='transfer'||key==='variable'?80:40;
      row('supportRows',[label,...['spring','regularized','supported'].map(k=>scores[k].timing_ms.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})),
        scores.supported.accepted+' / '+n]);
    }
    const checks=Object.values(data.summary.criteria);
    $('verdict').textContent=checks.filter(Boolean).length+' of '+checks.length+
      ' engineering criteria passed. '+(data.summary.passed?'All prespecified margins held in this test.':'The final rule missed at least one prespecified margin.');
  }
  Promise.all([read('evaluation'),read('motion'),read('split'),read('support')]).then(([data,motion,split,finalTest])=>{
    for(const k of Object.keys(data.summary.stage.materials).sort())
      $('material').add(new Option(materialName(k),k));
    $('content').hidden=false;
    support(finalTest);
    const draw=()=>{stage(data);sensor(data);control(motion);anchors(split);};
    draw();
    $('status').hidden=true;
    document.querySelectorAll('select').forEach(el=>el.addEventListener('change',draw));
    window.addEventListener('resize',draw);
    if(location.hash==='#control') $('control').scrollIntoView();
  }).catch(()=>{ $('status').textContent='Could not open the measurements. Reload to retry.'; });
})();
