'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const load = async url => {
    const response = await fetch(url);
    if (!response.ok) throw Error('Data unavailable');
    return response.json();
  };
  const folder = 'data/contact/';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  async function replay() {
    const [{pixels}, {panels, camera, frames, fps}] = await Promise.all([
      load(folder + 'transfer.json'), load('assets/contact/robotcam.json')
    ]);
    const canvas = $('crop'), ctx = canvas.getContext('2d');
    const video = document.createElement('video');
    const [x, y, width, height] = panels.rgb;
    const scale = canvas.width / 280;
    const left = 138, top = 117;
    video.playsInline = video.muted = video.loop = true;
    const paint = (time = video.currentTime) => {
      if (video.readyState < 2) return;
      ctx.drawImage(video, x + left * width / camera.width, y + top * height / camera.height,
        280 * width / camera.width, 157.5 * height / camera.height, 0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#101d1d';
      for (const group of ['rim', 'center']) {
        ctx.fillStyle = group === 'rim' ? '#77f7cb' : '#ffad60';
        for (const [u, v] of pixels[group]) {
          ctx.beginPath();
          ctx.arc((u + .5 - left) * scale, (v + .5 - top) * scale, 5.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      const f = Math.min(frames.length - 1, Math.floor(time * fps + .0001));
      $('label').textContent = frames[f].visible ? 'Site visible' : 'Site occluded';
    };
    const play = () => video.play().catch(() => { $('motion').textContent = 'Play'; });
    function next(_, info) {
      paint(info.mediaTime);
      video.requestVideoFrameCallback(next);
    }
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(next);
    else video.ontimeupdate = () => paint();
    video.onseeked = video.onloadeddata = () => paint();
    video.onplay = () => { $('motion').textContent = 'Pause'; };
    video.onpause = () => { $('motion').textContent = 'Play'; };
    let paused = reduced;
    $('motion').textContent = paused ? 'Play' : 'Pause';
    $('motion').onclick = () => {
      paused = !video.paused;
      if (paused) video.pause();
      else play();
    };
    video.onerror = () => { $('label').textContent = 'Open full replay below'; };
    const url = 'assets/contact/cycle.mp4';
    if (['localhost', '127.0.0.1'].includes(location.hostname)) {
      const media = await fetch(url);
      video.src = URL.createObjectURL(await media.blob());
    } else video.src = url;
    if (reduced) video.currentTime = 5;
    new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) video.pause();
      else if (!paused) play();
    }).observe(canvas);
  }

  const labels = {
    position: 'Position only', original: 'Original loop', spring: 'Spring feedback',
    frozen: 'Frozen depth', center: 'Center depth', rim: 'Rim depth', compensated: 'Damping only',
    combined: 'Depth + damping', low: 'Combined · b = 12', high: 'Combined · b = 24'
  };
  const groups = ['Standard', 'Delayed', 'Blackout', 'Shifted'];
  const files = {evaluation: 'replication', damping: 'damping-replication'};
  const number = (v, digits) => v.toFixed(digits).replace(/^-0\.0000$/, '0.0000');
  let data, pairs = [], request = 0;
  function inspect(index) {
    const pair = pairs[index];
    if (!pair) return;
    $('case').selectedIndex = index;
    $('plot').querySelector('.active')?.classList.remove('active');
    $('plot').querySelectorAll('g')[index]?.classList.add('active');
    const {a, b} = pair;
    $('details').textContent = labels[a.mode] + ' → ' + labels[b.mode] + '   ·   ' +
      'Force ' + number(a.mae_n, 4) + ' → ' + number(b.mae_n, 4) + ' N   ·   ' +
      'Touch error ' + Math.abs(a.touch_ms) + ' → ' + Math.abs(b.touch_ms) + ' ms   ·   ' +
      'Peak ' + number(a.peak_n, 2) + ' → ' + number(b.peak_n, 2) + ' N';
  }

  function plot() {
    if (!pairs.length) return;
    const svg = $('plot');
    const w = Math.max(svg.clientWidth, 240);
    const mobile = w < 550;
    const ceiling = Math.max(...pairs.map(p => Math.abs(p.delta)), 1e-8);
    const pos = d => 147 - d / ceiling * 110;
    const step = w / pairs.length;
    let content = '';
    for (let n = 0; n < groups.length; n++) {
      const x = n * w / 4;
      content += '<text x="' + (x + w / 8) + '" y="290" text-anchor="middle">' + groups[n] + '</text>';
      if (n) content += '<path stroke="#dce4df" stroke-dasharray="3 5" d="M' + x + ' 29V265"/>';
    }
    content += '<path stroke="#72837c" d="M0 147H' + w + '"/>';
    const fm = $('measure').value === 'touch_ms' ? 0 : 4;
    content += '<text x="0" y="17">+' + ceiling.toFixed(fm) + '</text><text x="0" y="272">−' + ceiling.toFixed(fm) + '</text>';
    pairs.forEach(({delta}, i) => {
      const y = pos(delta), thickness = Math.max(.8, step * .76);
      const color = delta > 0 ? '#006957' : delta < 0 ? '#b14016' : '#76817f';
      content += '<g transform="translate(' + step * i + ' 0)"><rect x="0" y="28" width="' + step +
        '" height="232" fill="transparent"/><rect x="' + (step-thickness)/2 + '" y="' + Math.min(y,147) +
        '" width="' + thickness + '" height="' + Math.max(.7, Math.abs(147-y)) + '" fill="' + color + '"/></g>';
    });
    svg.innerHTML = content;
    svg.style.fontSize = mobile ? '10px' : '12px';
    svg.querySelectorAll('g').forEach((node, i) => {
      node.onclick = () => inspect(i);
      node.onpointerenter = e => { if (e.pointerType === 'mouse') inspect(i); };
    });
    inspect(Math.max(0, $('case').selectedIndex));
  }

  function update() {
    if (!data) return;
    const first = $('study').value === 'evaluation';
    const base = $('base').value, method = first ? 'rim' : 'combined';
    const key = $('measure').value;
    const timing = key === 'touch_ms';
    const unit = timing ? ' ms' : ' N', digits = timing ? 1 : 4;
    const field = timing ? 'timing_ms' : key;
    const summary = data.summary;
    const {metrics, effects} = summary.pooled;
    const effect = (first ? effects : effects[base])[key];
    const a = metrics[base][field], b = metrics[method][field];
    $('base-name').textContent = labels[base];
    $('method').textContent = labels[method];
    $('before').textContent = number(a, digits) + unit;
    $('after').textContent = number(b, digits) + unit;
    $('reduction').textContent = number(100 * (1 - b/a), 1) + '%';
    $('wins').textContent = effect.wins + ' / ' + effect.n;
    $('ylabel').textContent = 'Reduction per case (' + unit.trim() + ')';
    $('interval').textContent = 'Mean ' + number(effect.reduction, digits) + unit +
      '  ·  95% CI [' + effect.interval.map(v => number(v,digits)).join(', ') + ']';
    const rows = mode => data.trials.filter(row => !row.blind && row.mode === mode);
    const comparison = rows(method);
    pairs = rows(base).map((row, i) => {
      const other = comparison[i];
      if (row.seed !== other.seed) throw Error('Unpaired trials');
      return {a:row,b:other,delta:Math.abs(row[key])-Math.abs(other[key])};
    }).sort((a, b) => Math.floor(a.a.seed/100)-Math.floor(b.a.seed/100) || b.delta-a.delta);
    $('case').replaceChildren(...pairs.map(({a}) => new Option(a.regime + ' · ' + a.seed)));
    $('case').selectedIndex = pairs.reduce((best,p,i) => p.b.peak_n > pairs[best].b.peak_n ? i : best,0);
    $('scores').replaceChildren(...Object.entries(metrics).map(([id, v]) => {
      const tr = document.createElement('tr');
      if (id === method) tr.className = 'highlight';
      for (const val of [labels[id],number(v.mae_n,4),number(v.hold_n,4),number(v.timing_ms,1),
        number(v.peak_p95_n,2),number(v.worst_peak_n,2),v.loss_cases]) tr.insertCell().textContent = val;
      return tr;
    }));
    $('verdict').textContent = 'Primary comparison against spring feedback · ' +
      (summary.passed ? 'All four criteria met.' : 'Criteria not met.') +
      ' The target was a 20% reduction in force error with a positive confidence interval and limits on hold error and peak force.';
    $('analysis').hidden = false;
    plot();
  }
  async function refresh() {
    const ticket = ++request;
    const study = $('study').value;
    const filename = $('engine').value ? files[study] : study;
    $('base').disabled = study === 'evaluation';
    if ($('base').disabled) $('base').value = 'spring';
    $('error').hidden = true;
    $('analysis').hidden = true;
    data = null;
    try {
      const url = folder + filename + '.json';
      const result = await load(url);
      if (ticket !== request) return;
      data = result;
      $('download').href = url;
      update();
    } catch {
      if (ticket === request) $('error').hidden = false;
    }
  }
  $('study').onchange = $('engine').onchange = refresh;
  $('base').onchange = $('measure').onchange = update;
  $('case').onchange = () => inspect($('case').selectedIndex);
  new ResizeObserver(plot).observe($('plot'));
  refresh();
  replay().catch(() => { $('label').textContent = 'Replay unavailable'; });
})();
