'use strict';

(() => {
  const get = id => document.getElementById(id);
  const video = get('cycle');
  const local = document.querySelector('meta[name="session"]');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const eventLinks = new Map([['#occlusion', 'loss'], ['#clear', 'return']]);
  let trace, camera, lastIndex = -1, inView = true, userPaused = reduced.matches || eventLinks.has(location.hash);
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
  const sample = time => Math.min(camera.frames.length - 1, Math.floor(time * camera.fps + .00001));
  function draw(t = video.currentTime) {
    if (!trace || !camera) return;
    // Select the same solver sample as the visible film frame, also during slow seeking.
    const frame = sample(t);
    const i = Math.round(frame * trace.hz / camera.fps);
    if (lastIndex === i) return;
    lastIndex = i;
    video.dataset.frame = frame;
    get('previous-frame').disabled = frame === 0;
    get('next-frame').disabled = frame === camera.frames.length - 1;
    const probe = camera.frames[frame];
    get('visibility').textContent = probe.visible ? 'Site visible' : 'Site occluded';
    get('visibility').parentElement.classList.toggle('blocked', !probe.visible);
    get('depth-mm').textContent = Math.round(probe.first_mm);
    get('stamp').textContent = (frame / camera.fps).toFixed(3) + ' s';
    get('seek').style.setProperty('--progress', (100*t/trace.duration) + '%');
    get('seek').value = t;
    get('newtons').textContent = trace.force_n[i].toFixed(2);
    get('travel').textContent = Math.max(trace.travel_mm[i], 0).toFixed(2);
    const time = frame / camera.fps;
    get('phase').textContent = time < trace.touch_s ? 'Approach' : time < trace.hold[0] ? 'Contact' :
      time < trace.hold[1] ? 'Hold' : time < trace.release_s ? 'Release' : 'Retract';
    const [x, y] = position(i, trace.force_n[i]);
    get('dot').setAttribute('cx', x);
    get('dot').setAttribute('cy', y);
    get('cursor').setAttribute('transform', 'translate(' + x + ',0)');
  }
  // The audio clock can run ahead of the picture. Read the actual presentation
  // timestamp, including the last decoded picture when pausing between frames.
  function presented(now, {mediaTime}) {
    if (!video.seeking) draw(mediaTime);
    video.requestVideoFrameCallback(presented);
  }
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(presented);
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
    else if (get('stage').parentElement.requestFullscreen) {
      get('stage').parentElement.requestFullscreen().catch(() => video.webkitEnterFullscreen?.());
    }
    else video.webkitEnterFullscreen?.();
  };
  // Keep the camera selector reachable when the rest of the page is hidden.
  document.addEventListener('fullscreenchange', () => {
    const selector = document.querySelector('.view-switch');
    if (document.fullscreenElement === get('stage').parentElement) get('stage').before(selector);
    else get('sound').before(selector);
  });
  video.onplay = () => {
    if (!video.requestVideoFrameCallback) {
      cancelAnimationFrame(animation);
      animate();
    }
    showStatus();
  };
  video.onpause = video.onvolumechange = showStatus;
  video.onseeked = video.onloadeddata = () => draw();
  video.onloadedmetadata = () => {
    if (video.videoWidth !== 1920 || video.videoHeight !== 1080 || Math.abs(video.duration - 10) > .05) {
      userPaused = true;
      video.pause();
      get('media-error').hidden = false;
    } else if (userPaused && !eventLinks.has(location.hash)) {
      // A paused preview should show the first frame, not the wide poster at 1.25 s.
      video.currentTime = .001;
    }
  };
  video.onerror = () => { get('media-error').hidden = false; };
  document.addEventListener('visibilitychange', syncVisibility);
  // All views share one encoded frame and one audio clock. Change only the viewport.
  let view = 'all';
  function selectView(name) {
    view = name;
    document.querySelectorAll('[data-view]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.view === name));
    });
    if (!camera) return;
    const [x, y, w, h] = camera.panels[name] || [0, 0, 1920, 1080];
    const stage = get('stage');
    stage.style.setProperty('--size', 100 * 1920 / w + '%');
    stage.style.setProperty('--x', -100 * x / w + '%');
    stage.style.setProperty('--y', -100 * y / h + '%');
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.onclick = () => selectView(button.dataset.view);
  }

  function inspect(frame) {
    if (!camera || frame < 0 || frame >= camera.frames.length) return;
    userPaused = true;
    video.pause();
    // Seek just inside the requested frame to avoid timestamp rounding at a cut.
    video.currentTime = (frame + .03) / camera.fps;
    draw();
  }
  function bindEvents() {
    get('previous-frame').onclick = () => inspect(Number(video.dataset.frame) - 1);
    get('next-frame').onclick = () => inspect(Number(video.dataset.frame) + 1);
    const loss = camera.frames.findIndex(p => !p.visible);
    const back = camera.frames.findIndex((p, i) => i > loss && p.visible);
    if (loss < 0 || back < 0) return;
    const marker = get('obscured');
    marker.style.left = 100 * loss / camera.frames.length + '%';
    marker.style.width = 100 * (back - loss) / camera.frames.length + '%';
    for (const [id, frame] of [['loss', loss], ['return', back]]) {
      const button = get(id);
      button.disabled = false;
      button.onclick = () => {
        if (view === 'scene' || view === 'all') selectView('rgb');
        inspect(frame);
      };
    }
  }

  async function load() {
    const path = 'assets/contact/cycle.mp4';
    if (local || ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) {
      const media = await fetch(path);
      if (!media.ok) throw Error('Missing contact movie');
      video.src = URL.createObjectURL(await media.blob());
    } else video.src = path + '?v=robotcam1';
    const read = async name => {
      const response = await fetch('assets/contact/' + name + '.json');
      if (!response.ok) throw Error('Missing measurements');
      return response.json();
    };
    [trace, camera] = await Promise.all([read('trace'), read('robotcam')]);
    if (camera.frames.length !== trace.duration * camera.fps) throw Error('Sensor clocks differ');
    selectView(view);
    bindEvents();
    function openEvent() {
      const id = eventLinks.get(location.hash);
      if (id) get(id).click();
    }
    window.addEventListener('hashchange', openEvent);
    if (video.readyState >= 1) openEvent();
    else video.addEventListener('loadedmetadata', openEvent, {once: true});
    const line = values => 'M' + values.map((v, i) => position(i, v).join(',')).join('L');
    get('feedback').setAttribute('d', line(trace.force_n));
    get('baseline').setAttribute('d', line(trace.open_loop_n));
    get('mae').textContent = trace.mae_n[0].toFixed(2) + ' N';
    get('open-mae').textContent = trace.mae_n[1].toFixed(2) + ' N';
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
