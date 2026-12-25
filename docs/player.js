'use strict';

const $ = id => document.getElementById(id);
const film = $('film');
const ctx = $('view').getContext('2d');
const session = document.querySelector('meta[name="session"]')?.content;
const historyURL = session ? 'https://williamqiuzy.github.io/robotic-auscultation/history.html' : 'history.html';
if (['#training', '#benchmark', '#astra', '#questions'].includes(location.hash)) {
  location.replace(historyURL + location.hash);
}
for (const link of document.querySelectorAll('.history')) link.href = historyURL + link.hash;

const frames = { HOME: 0, PARKED: 305, DETAIL: 305, RELEASED: 669, END: 1122 };
const actions = {
  approach_target: ['Approach', 'PARKED'],
  inspect: ['Inspect view', 'DETAIL'],
  continue_local_control: ['Contact & release', 'RELEASED'],
  retract: ['Return home', 'END'],
  abort: ['Stop', 'STOPPED'],
};
const videoSHA = 'eea1cf26db62ded7f762c9c5585187313f5c0d9cc78c1a6ccd47cf8eaa5c8b10';
// Decode a verified, local blob so seeks work even on hosts without HTTP Range.
async function loadMovie() {
  const response = await fetch(film.dataset.src);
  check(response.ok);
  const bytes = await response.arrayBuffer();
  const hash = await crypto.subtle.digest('SHA-256', bytes);
  check(Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('') === videoSHA);
  film.src = URL.createObjectURL(new Blob([bytes], {type: 'video/mp4'}));
}
let movie;
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const segments = document.querySelectorAll('progress');
let run, rate = 10;

function check(ok) {
  if (!ok) throw new Error('Playback contract mismatch');
}

// A receipt can stop early. A missing, stale or out-of-order step cannot unlock a segment.
function validate(step, r) {
  const cancelled = !r.goal && r.mission === 'cancel' && r.view === 'PARKED';
  const expected = {HOME: 'approach_target', PARKED: 'continue_local_control',
    DETAIL: 'continue_local_control', RELEASED: 'retract'};
  check(step.view === r.view && step.frame === frames[r.view] &&
    step.operator === (cancelled ? 'cancel' : 'active') &&
    typeof step.reason === 'string' && step.reason.trim() && step.reason.length <= 220 &&
    (r.plan || (Number.isFinite(step.inference_s) && step.inference_s >= 0)));
  check(step.skill === 'abort' || (!cancelled && (
    (step.skill === 'inspect' && r.view === 'PARKED') ||
    (step.skill === expected[r.view] && !(r.view === 'PARKED' && !r.goal && r.mission === 'inspect'))
  )));
  check(step.next_view === actions[step.skill][1]);
}

async function nextStep(r) {
  if (r.plan) {
    if (!r.trace) {
      const response = await fetch('/plan', {
        method: 'POST', headers: {'Content-Type': 'application/json', 'X-Session': session},
        body: JSON.stringify({mission: r.goal ? 'custom' : r.mission, ticket: null,
          goal: r.goal || undefined}), signal: r.abort.signal,
      });
      check(response.ok);
      const data = await response.json();
      check(data.schema === 'r3-plan-v1' && data.model === 'gpt-6.3-astra' &&
        data.playback_only === true && data.video_sha256 === videoSHA &&
        Number.isFinite(data.inference_s) && data.inference_s >= 0 && data.steps.length <= 4);
      // Validate the entire plan before showing the first moving frame.
      const trial = {...r};
      for (const step of data.steps) {
        validate(step, trial);
        trial.view = step.next_view;
      }
      check(['END', 'STOPPED'].includes(trial.view));
      r.trace = data.steps;
      r.planTime = data.inference_s;
    }
    return r.trace[r.steps.length];
  }
  if (r.live) {
    const response = await fetch('/step', {
      method: 'POST', headers: {'Content-Type': 'application/json', 'X-Session': session},
      body: JSON.stringify({mission: r.goal ? 'custom' : r.mission, ticket: r.ticket,
        goal: r.goal && !r.ticket ? r.goal : undefined}), signal: r.abort.signal,
    });
    check(response.ok);
    const data = await response.json();
    check(data.ticket || ['END', 'STOPPED'].includes(data.step.next_view));
    r.ticket = data.ticket;
    return data.step;
  }
  if (!r.trace) {
    const response = await fetch('data/agent-' + r.mission + '.json', {signal: r.abort.signal});
    check(response.ok);
    const data = await response.json();
    check(data.schema === 'r3-playback-v1' && data.mission === r.mission &&
      data.model === 'gpt-6.3-astra' && data.backend === 'codex_exec' && data.playback_only === true &&
      data.video_sha256 === videoSHA && data.steps.length <= 4);
    r.trace = data.steps;
  }
  return r.trace[r.steps.length];
}

let replayFrame;
function updatePanel() {
  const r = run;
  cancelAnimationFrame(replayFrame);
  if (!r.ended && !r.paused && !r.waiting) {
    r.lastTick = performance.now();
    replayFrame = requestAnimationFrame(tick);
  }
  const latest = r.steps.at(-1);
  const active = !r.ended && r.live;
  $('mode').textContent = r.plan ?
    (r.planTime == null ? 'Planning replay' : 'One call · ' + r.planTime.toFixed(1) + 's') :
    r.live ? 'Live checkpoints' : 'Recorded decisions';
  $('mode').classList.toggle('live', r.live);
  $('run').hidden = active;
  $('stop').hidden = !active;
  if (session) $('run').firstElementChild.textContent = 'Run GPT-6.3';
  $('trace').hidden = r.live;
  $('trace').href = 'data/agent-' + r.mission + '.json';
  $('camera').textContent = r.detail ? 'Detail' : 'CAM 01';
  $('play').setAttribute('aria-label', r.paused || r.ended ? 'Play replay' : 'Pause');
  $('symbol').setAttribute('d', r.paused || r.ended ? 'M6 3l15 9L6 21z' : 'M5 4h5v16H5zm9 0h5v16h-5z');
  $('log').replaceChildren();
  const planned = ['approach_target', 'continue_local_control', 'retract'];
  if ((!r.goal && r.mission === 'inspect') || r.steps.some(s => s.skill === 'inspect')) planned.splice(1, 0, 'inspect');
  if (!r.goal && r.mission === 'cancel') planned.splice(1, 2, 'abort');
  if (r.plan && r.trace) planned.splice(0, planned.length, ...r.trace.map(s => s.skill));
  else if (r.goal) planned.splice(0, planned.length, ...r.steps.map(s => s.skill));
  if (latest?.skill === 'abort') planned.length = r.steps.length;
  planned.forEach((skill, i) => {
    const step = r.steps[i];
    const item = document.createElement('li');
    const done = step && (step !== latest || r.success);
    item.className = done ? 'done' : step ? 'current' : '';
    const marker = document.createElement('b');
    marker.textContent = done ? '✓' : i + 1;
    item.append(marker, actions[step?.skill || skill][0]);
    if (step && !r.plan) {
      const timing = document.createElement('em');
      timing.textContent = step.inference_s.toFixed(1) + 's';
      timing.title = 'Model inference time';
      item.append(timing);
    }
    $('log').append(item);
  });
  $('caption').textContent = latest?.reason || r.goal || 'Reading the first frame…';
  const notice = r.error ? 'Stopped · Check video or model access' :
    r.success ? 'Replay complete' :
    r.ended ? 'Playback stopped' :
    r.waiting && r.live ? 'Waiting for GPT-6.3…' :
    r.paused ? 'Paused' : '';
  $('notice').textContent = notice;
  $('notice').hidden = !notice;
}

function draw() {
  if (film.readyState < 2 || film.seeking) return;
  ctx.drawImage(film, 0, 0, 1280, 720);
  if (run.detail) {
    // Exact source crop used for the second PARKED observation, at its original aspect ratio.
    ctx.fillStyle = 'rgba(16,22,20,.38)';
    ctx.fillRect(0, 0, 1280, 720);
    ctx.drawImage(film, 288, 204, 192, 156, 576, 408, 384, 312);
    ctx.drawImage(film, 288, 204, 192, 156, 42, 147, 512, 416);
    ctx.strokeStyle = '#ff6537';
    ctx.lineWidth = 3;
    ctx.strokeRect(576, 408, 384, 312);
    ctx.strokeStyle = '#f8f8f4';
    ctx.strokeRect(42, 147, 512, 416);
  }
  const t = Math.min(film.currentTime, run.limit / 10);
  $('time').textContent = [Math.floor(t / 60), Math.floor(t % 60)].map(x => String(x).padStart(2, '0')).join(':');
  segments.forEach((el, i) => { el.value = Math.max(0, t * 10 - [0, 305, 669][i]); });
}

function finish(r, status) {
  if (r !== run || r.ended) return;
  film.pause();
  r.ended = true;
  r.success = status === 'end';
  r.error = status === 'error';
  r.abort.abort();
  updatePanel();
}

function play(r) {
  if (r !== run || r.ended || r.paused || r.waiting || r.detail) return;
  film.playbackRate = rate;
  film.play().catch(error => {
    if (r !== run || error.name === 'AbortError') return;
    if (error.name === 'NotAllowedError') {
      r.paused = true;
      updatePanel();
    } else finish(r, 'error');
  });
}

async function decide(r) {
  if (r.waiting || r.paused || r.ended || r !== run) return;
  r.waiting = true;
  updatePanel();
  try {
    movie ??= loadMovie();
    await movie;
    if (r !== run || r.ended) return;
    const step = await nextStep(r);
    if (r !== run || r.ended) return;
    validate(step, r);
    r.steps.push(step);
    r.waiting = false;
    if (step.skill === 'abort') return finish(r, 'abort');
    r.view = step.next_view;
    r.limit = frames[r.view];
    r.detail = step.skill === 'inspect';
    r.inspectMs = r.detail ? 2800 : 0;
    updatePanel();
    draw();
    play(r);
  } catch {
    finish(r, 'error');
  }
}

function start(mission, live = false, paused = false, goal = '', plan = false) {

  if (run) run.abort.abort();
  film.pause();
  film.currentTime = 0;
  ctx.clearRect(0, 0, 1280, 720);
  run = {mission, live, goal, plan, paused, steps: [], ticket: null, view: 'HOME', limit: 0,
    abort: new AbortController(), lastTick: performance.now()};
  for (const button of document.querySelectorAll('[data-mission]')) {
    button.setAttribute('aria-pressed', !goal && button.dataset.mission === mission);
  }
  updatePanel();
  if (film.error) return finish(run, 'error');
  decide(run);
}

function tick(now) {
  replayFrame = requestAnimationFrame(tick);
  const r = run;
  if (!r) return;
  const elapsed = now - r.lastTick;
  r.lastTick = now;
  if (r.ended || r.paused || r.waiting) return;
  if (r.detail) {
    r.inspectMs -= elapsed;
    if (r.inspectMs <= 0) decide(r);
  } else if (r.limit && film.currentTime * 10 >= r.limit && r.view !== 'END') {
    film.pause();
    film.currentTime = r.limit / 10;
    decide(r);
  } else if (!film.paused && r.lastTime !== Math.floor(film.currentTime * 10)) {
    r.lastTime = Math.floor(film.currentTime * 10);
    draw();
  }
}

function toggle() {
  if (!run) return initializeAgent();
  if (run.ended) return start(run.mission);
  run.paused = !run.paused;
  if (run.paused) film.pause();
  else if (!run.steps.length) decide(run);
  else play(run);
  updatePanel();
}

film.addEventListener('loadeddata', draw);
film.addEventListener('seeked', draw);
film.addEventListener('ended', () => {
  if (run.view === 'END') {
    draw();
    finish(run, 'end');
  }
});
film.addEventListener('error', () => finish(run, 'error'));
for (const button of document.querySelectorAll('[data-mission]')) {
  button.onclick = () => start(button.dataset.mission);
}
$('play').onclick = toggle;
$('reset').onclick = () => start(run?.mission || 'cycle');
$('stop').onclick = () => finish(run, 'operator');
$('run').onclick = () => {
  initializeAgent();
  if (!run.paused && !run.ended) toggle();
  $(session ? 'launch' : 'setup').showModal();
};
$('instruction').onsubmit = event => {
  event.preventDefault();
  if (!session) return;
  const goal = $('goal').value.trim();
  $('goal').value = '';
  $('launch').close();
  start(run.mission, true, false, goal, $('instruction').elements.method.value === 'plan');
};
$('rate').onclick = () => {
  rate = ({1: 3, 3: 6, 6: 10, 10: 1})[rate];
  film.playbackRate = rate;
  $('rate').textContent = rate + '×';
};
document.addEventListener('visibilitychange', () => {
  if (document.hidden && run?.live && !run.ended && !run.paused) toggle();
});
// Load the archived movie only when its player enters the viewport.
function initializeAgent() {
  if (!run) start('cycle', false, motion.matches);
}
if (session && !location.hash) $('agent').scrollIntoView();
if (window.IntersectionObserver) {
  const viewport = new IntersectionObserver(([entry]) => {
    // Scrolling to the sensor controls can expose the top of this next section.
    if (entry.intersectionRatio >= .55) initializeAgent();
    else if (entry.intersectionRatio < .15 && run && !run.ended && !run.paused) toggle();
  }, {threshold: [.15, .55]});
  viewport.observe($('view'));
} else initializeAgent();
