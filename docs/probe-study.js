'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const folder = 'data/probe/';
  async function load(name) {
    const response = await fetch(folder + name + '.json');
    if (!response.ok) throw Error('Data unavailable');
    return response.json();
  }
  const svg = (parent, type, attributes, value) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', type);
    for (const [key, v] of Object.entries(attributes)) node.setAttribute(key, v);
    if (value !== undefined) node.textContent = value;
    parent.append(node);
    return node;
  };
  const xy = (el, e) => new DOMPoint(e.clientX, e.clientY).matrixTransform(el.getScreenCTM().inverse());
  const signed = (x, digits=2) => (x > 0 ? '+' : '') + x.toFixed(digits);
  const color = ['#536865','#a0b6bf','#ffad69','#66e0be','#ffffff'];
  const label = ['Missing','Surface','Side','Rear','Disk'];
  const distance = (a,b) => (a.x-b.x)**2 + (a.y-b.y)**2;
  const closest = (p, samples) => samples.reduce((best,q,i) =>
    distance(p,q)<distance(p,samples[best]) ? i : best,0);

  async function trace() {
    const {frames,pixels,truth,bias} = await load('example');
    const grid = $('rays'), plot = $('series'), slider = $('frame');
    const locations = pixels.map(([u,v]) => ({x:180+(u-276.5)*5.6,y:143+(v-196)*5.6}));
    const dots = locations.map(({x,y}) => svg(grid,'circle',{cx:x,cy:y,r:6.8}));
    const ring = svg(grid,'circle',{r:11,stroke:'white','stroke-width':1.8,fill:'none'});
    let pixel = 60, timer = null;
    const x = i => 42 + 453*frames[i].ms/3000;
    const y = z => 114 - (z-390)*0.67;
    const cursor = svg(plot,'line',{y1:7,y2:116,stroke:'#f8f8f4','stroke-width':1});
    const samples = svg(plot,'g',{});
    for (const z of [400,450,500,550]) {
      svg(plot,'line',{x1:42,x2:495,y1:y(z),y2:y(z),stroke:'#395150'});
      svg(plot,'text',{x:0,y:y(z)+4,fill:'#b7ccc6'},z);
    }
    for (let i=0;i<=3;i++) {
      svg(plot,'text',{x:42+i*151,y:138,'text-anchor':'middle',fill:'#b7ccc6'},i+' s');
    }
    function render() {
      const t = Number(slider.value), f = frames[t], mode = +f.labels[pixel];
      dots.forEach((dot,i) => {
        const k = +f.labels[i];
        dot.setAttribute('fill',k ? color[k] : 'none');
        dot.setAttribute('stroke',color[k]);
      });
      ring.setAttribute('cx',locations[pixel].x);
      ring.setAttribute('cy',locations[pixel].y);
      $('pix').textContent = 'Pixel '+pixels[pixel].join(', ');
      $('clock').textContent = (f.ms/1000).toFixed(2)+' s';
      $('phase').textContent = label[mode] + (mode ? ' · '+f.z[pixel].toFixed(1) : '');
      $('cross').textContent = f.crossings;
      $('matched').textContent = f.matches+' / 45 on disk';
      $('radius').textContent = f.radius===null ? '—' : signed(f.radius)+' mm';
      $('radiusTruth').textContent = 'True '+signed(truth)+' mm';
      $('bias').textContent = f.bias ? signed(f.bias[pixel])+' mm' : '—';
      $('biasTruth').textContent = 'True '+signed(bias[pixel])+' mm';
      cursor.setAttribute('x1',x(t));
      cursor.setAttribute('x2',x(t));
      samples.replaceChildren();
      frames.forEach((frame,i) => {
        if (frame.z[pixel]===null) return;
        svg(samples,'circle',{cx:x(i),cy:y(frame.z[pixel]),r:i===t ? 5 : 2.5,
          fill:color[frame.labels[pixel]],opacity:i<=t ? 1 : 0.32});
      });
    }
    const pause = () => {
      clearInterval(timer);
      timer = null;
      $('play').textContent='Play';
    };
    const step = () => {
      slider.valueAsNumber++;
      render();
      if (slider.valueAsNumber===frames.length-1) pause();
    };
    $('play').onclick=() => {
      if (timer) return pause();
      if (slider.valueAsNumber===frames.length-1) slider.value=0;
      timer=setInterval(step,100);
      $('play').textContent='Pause';
    };
    grid.onclick=e => { pixel=closest(xy(grid,e),locations);render(); };
    grid.onkeydown=e => {
      const shift={ArrowLeft:1,ArrowRight:-1,ArrowUp:11,ArrowDown:-11}[e.key];
      if (!shift) return;
      e.preventDefault();
      if (Math.abs(shift)===1 && Math.floor(pixel/11)!==Math.floor((pixel+shift)/11)) return;
      if (pixel+shift<0 || pixel+shift>=pixels.length) return;
      pixel+=shift;
      render();
    };
    plot.onclick=e => {
      pause();
      slider.value=Math.round((xy(plot,e).x-42)/453*3000/frames[1].ms);
      render();
    };
    slider.oninput=() => { pause(); render(); };
    slider.disabled=$('play').disabled=false;
    $('status').hidden=true;
    $('instrument').hidden=false;
    render();
  }

  const methods = {combined:'Shrinkage + lead',released_lead:'Released + lead',spring:'Damping only',released:'Released controller',shared:'Shared offset',
    affine:'Affine fit',smooth:'Gaussian kernel',fixed:'Fixed radius',shuffled:'Reversed pixels',
    paired:'Same-ray method',centered:'Centered',regularized:'Shrinkage',lead:'Motion lead',
    ideal:'Known bias removed',cylinder:'Mismatched cylinder',cap:'Flat faces only'};
  const groups = {stepped_joint:'Stepped · spatial + radius',stepped_transfer:'Stepped · different returns',joint:'Spatial bias + radius error',clean:'No added bias',uniform:'Uniform bias',
    spatial:'Spatial bias',transfer:'Different return biases',outage:'Camera outage'};
  const notes = {
    joint:'A spatially varying depth bias and an unknown housing radius shift occur together.',
    clean:'The camera still has noise, dropped samples and delay. The true radius is nominal.',
    uniform:'All pixels share a constant +3 or −3 mm offset. A single estimated offset may suffice.',
    spatial:'Offsets vary across pixels. The nominal radius is correct in this condition.',
    transfer:'The tool has an additional +3 or −3 mm offset. Transferring that offset to the surface can make timing worse.',
    outage:'Exposures stop from 1.20 s until the controller hands off. Too few matched pixels leave the correction inactive.'
  };
  const fill=(id,keys,names,selected) => {
    const el=$(id);
    el.replaceChildren(...keys.map(k=>new Option(names[k]??String(k),k)));
    if (keys.includes(selected)) el.value=selected;
  };
  let data, version=0, redraw;
  function results() {
    const group=$('group').value, base=$('base').value;
    const {metrics, effects, released_98_75_ms: adjusted}=data.summary[group];
    const follow=$('run').value==='followup';
    const method=follow ? 'combined' : 'paired';
    const effect=effects[base];
    const rows=name=>data.trials.filter(r=>r.group===group && r.arm===name);
    const ref=rows(base), pair=rows(method);
    const delta=ref.map((r,i)=>Math.abs(r.touch_ms)-Math.abs(pair[i].touch_ms));
    $('ref').textContent=metrics[base].timing_ms.toFixed(1)+' ms';
    $('method').textContent=methods[method];
    $('test').textContent=metrics[method].timing_ms.toFixed(1)+' ms';
    $('reference').textContent=methods[base];
    $('delta').textContent=signed(effect.mean_ms,1)+' ms';
    $('wins').textContent=[effect.wins,effect.ties,effect.losses].join(' / ');
    const adjust=follow && base==='released';
    const bounds=adjust ? adjusted : effect.interval_ms;
    $('interval').textContent=(adjust?'98.75%':'97.5%')+' paired interval · '+bounds.map(d=>signed(d,1)).join(' to ')+' ms';
    $('context').textContent=notes[group.replace('stepped_','')] + (follow
      ? ' The follow-up uses fresh scenes. It applies partial bias correction and predicts rim motion 160 ms ahead.'
      : $('run').value==='stepped'
      ? ' This secondary challenge uses eight layers and two unmodeled bushings.'
      : ' Only the joint condition against released and affine in MuJoCo 3.10 determines the timing decision.');
    $('table').replaceChildren();
    for(const [key,m] of Object.entries(metrics)) {
      const row=$('table').insertRow();
      if(key===method) row.className='current';
      for(const v of [methods[key],m.timing_ms.toFixed(2),m.mae_n.toFixed(4),m.peak_p95_n.toFixed(3),m.loss_cases])
        row.insertCell().textContent=v;
    }
    fill('seed',ref.map(r=>String(r.seed)),{},$('seed').value);
    const plot=$('points');
    function draw() {
      const index=$('seed').selectedIndex;
      const stamp=r=>r.touch_ms===7350 ? 'missed' : signed(r.touch_ms,0)+' ms';
      $('outcome').textContent='Touch relative to target · '+stamp(ref[index])+' → '+stamp(pair[index]);
      plot.replaceChildren();
      const width=Math.max(plot.clientWidth,260);
      const extent=Math.max(10,Math.ceil(Math.max(...delta.map(Math.abs))/10)*10);
      const scale=d=>width/2+(width/2-28)*d/extent;
      const marks=[];
      plot.setAttribute('viewBox','0 0 '+width+' 146');
      for(const d of [-extent,0,extent]) {
        svg(plot,'line',{x1:scale(d),x2:scale(d),y1:7,y2:118,stroke:d?'#bfcec6':'#63776f'});
        svg(plot,'text',{x:scale(d),y:139,'text-anchor':'middle','font-size':12,fill:'#46594f'},signed(d,0));
      }
      delta.forEach((d,i)=>{
        const x=scale(d),y=10+i*2.7;
        marks.push({x,y});
        svg(plot,'circle',{cx:x,cy:y,r:3.9,fill:d<0?'#b14a23':'#006455'});
      });
      const {x,y}=marks[index];
      svg(plot,'circle',{cx:x,cy:y,r:7,stroke:'#111f1c','stroke-width':1.8,fill:'none'});
      plot.onclick=e=>{ $('seed').selectedIndex=closest(xy(plot,e),marks); draw(); };
    }
    $('seed').onchange=redraw=draw;
    $('scores').hidden=false;
    draw();
  }
  async function change() {
    const v=++version, name=$('run').value;
    $('scores').hidden=true;
    $('error').textContent='Loading trials…';
    $('base').disabled=$('group').disabled=true;
    try {
      const bundle=await load(name);
      if(v!==version) return;
      data=bundle;
      const selected=$('group').value;
      fill('group',Object.keys(groups).filter(k=>k in data.summary),groups,selected in groups && selected in data.summary ? selected : 'joint');
      const choices=Object.keys(data.summary.joint.effects);
      fill('base',choices,methods,choices.includes($('base').value) ? $('base').value : 'released');
      $('download').href=folder+name+'.json';
      $('error').textContent='';
      $('base').disabled=$('group').disabled=false;
      results();
    } catch {
      if (v===version) $('error').textContent='Could not open the trials. Reload to retry.';
    }
  }
  $('run').onchange=change;
  $('group').onchange=$('base').onchange=results;
  window.addEventListener('resize',()=>{ if (!$('scores').hidden) redraw(); });
  trace().catch(()=>{ $('status').textContent='Could not open the trace. Reload to retry.'; });
  change();
})();
