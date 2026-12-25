'use strict';

(() => {
  const get = id => document.getElementById(id);
  const video = get('cycle');
  const local = document.querySelector('meta[name="session"]');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let trace, lastIndex = -1, inView = true, userPaused = reduced.matches;
  let animation;
  const play = () => {
    if (!video.src || !inView || document.hidden || userPaused) return;
    video.play().catch(e => {
      if (e.name !== 'AbortError') showStatus();
    });
  };
  const showStatus = () => {
    get('motion').setAttribute('aria-label', video.paused ? 'Play simulation' : 'Pause simulation');
    get('motion').querySelector('path').setAttribute('d', video.paused ?
      'M6 3v18l15-9z' : 'M5 4h5v16H5zm9 0h5v16h-5z');
    get('sound').setAttribute('aria-pressed', String(!video.muted));
    get('sound').querySelector('span').textContent = video.muted ? 'Sound off' : 'Sound on';
  };
  const position = (i, force) => [320 * i / (trace.force_n.length - 1), 99 - 74 * force / trace.goal_n];
  function draw() {
    if (!trace) return;
    const t = video.currentTime;
    const i = Math.min(trace.force_n.length - 1, Math.floor(t * trace.hz));
    if (lastIndex === i) return;
    lastIndex = i;
    get('stamp').textContent = t.toFixed(2) + ' s';
    get('seek').value = t;
    get('newtons').textContent = trace.force_n[i].toFixed(2);
    get('travel').textContent = Math.max(trace.travel_mm[i], 0).toFixed(2);
    get('phase').textContent = t < trace.touch_s ? 'Approach' : t < trace.hold[0] ? 'Contact' :
      t < trace.hold[1] ? 'Hold' : t < trace.release_s ? 'Release' : 'Retract';
    const [x, y] = position(i, trace.force_n[i]);
    get('dot').setAttribute('cx', x);
    get('dot').setAttribute('cy', y);
    get('cursor').setAttribute('transform', 'translate(' + x + ',0)');
  }
  function animate() {
    draw();
    if (!video.paused) animation = requestAnimationFrame(animate);
  }
  function toggle() {
    userPaused = !video.paused;
    if (userPaused) video.pause();
    else play();
  }
  function syncVisibility() {
    if (document.hidden || !inView) video.pause();
    else play();
  }
  get('sound').onclick = () => {
    video.muted = !video.muted;
    if (!video.muted && video.paused) toggle();
    showStatus();
  };
  get('compare').onclick = () => {
    const hidden = get('chart').classList.toggle('hide');
    get('compare').setAttribute('aria-pressed', String(!hidden));
    get('open-stat').hidden = hidden;
  };
  get('motion').onclick = video.onclick = toggle;
  get('seek').oninput = e => {
    video.currentTime = Number(e.target.value);
    draw();
  };
  get('slow').onclick = () => {
    video.playbackRate = ({1: .5, .5: .25, .25: 1})[video.playbackRate] || 1;
    get('slow').textContent = video.playbackRate + '×';
  };
  get('expand').onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (video.requestFullscreen) video.requestFullscreen().catch(() => video.webkitEnterFullscreen?.());
    else video.webkitEnterFullscreen?.();
  };
  video.onplay = () => {
    cancelAnimationFrame(animation);
    animate();
    showStatus();
  };
  video.onpause = video.onvolumechange = showStatus;
  video.onseeked = draw;
  video.onerror = () => { get('media-error').hidden = false; };
  document.addEventListener('visibilitychange', syncVisibility);
  async function load() {
    const path = 'assets/contact/cycle.mp4';
    if (local || ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) {
      const media = await fetch(path);
      if (!media.ok) throw Error('Missing contact movie');
      video.src = URL.createObjectURL(await media.blob());
    } else video.src = path;
    const response = await fetch('assets/contact/trace.json');
    if (!response.ok) throw Error('Missing contact measurements');
    trace = await response.json();
    const line = values => 'M' + values.map((v, i) => position(i, v).join(',')).join('L');
    get('feedback').setAttribute('d', line(trace.force_n));
    get('baseline').setAttribute('d', line(trace.open_loop_n));
    get('mae').textContent = trace.mae_n[0].toFixed(2) + ' N';
    get('open-mae').textContent = trace.mae_n[1].toFixed(2) + ' N';
    get('waveform').setAttribute('d', trace.audio_rms.map((v, i) => {
      if (i % 4) return '';
      const height = Math.min(21, 1 + 45 * Math.sqrt(v));
      return 'M' + i + ' ' + (22 - height) + 'v' + (2 * height);
    }).join(''));
    draw();
    play();
  }
  let loading;
  function visible(on) {
    inView = on;
    if (on && !loading) loading = load().catch(() => { get('media-error').hidden = false; });
    syncVisibility();
  }
  if (window.IntersectionObserver) {
    new IntersectionObserver(([entry]) => visible(entry.intersectionRatio >= .15),
      {threshold: [.15]}).observe(get('contact'));
  } else visible(true);
})();
