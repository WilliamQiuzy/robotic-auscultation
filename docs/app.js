'use strict';
const videos = {
  "expert": {
    "src": "drafts/assets/matched-v3-expert.mp4",
    "poster": "drafts/assets/matched-v3-expert-poster.png",
    "evidence": "evidence/rebuilt-matched-20261106-v3.json",
    "tone": "pass",
    "kind": "Analytic expert · matched R3",
    "result": "Independently qualified",
    "caption": "Preselected held-out p001030 / known pose 2 / R3. Independently qualified analytic expert; 112.2 simulated seconds. All three tabs show this same case."
  },
  "act": {
    "src": "drafts/assets/matched-v3-act.mp4",
    "poster": "drafts/assets/matched-v3-act-poster.png",
    "evidence": "evidence/rebuilt-act-causes-20261106.public.json",
    "tone": "fail",
    "kind": "State-only ACT · matched R3",
    "result": "Original posture-envelope rejection",
    "caption": "Same p001030 / pose 2 / R3, selected step 4,500. 54 actual model responses, then the original posture-envelope stop before contact; 27.5 simulated seconds."
  },
  "astra": {
    "src": "drafts/assets/matched-v3-astra.mp4",
    "poster": "drafts/assets/matched-v3-astra-poster.png",
    "evidence": "drafts/evidence/matched-v3-astra-postflight.public.json",
    "tone": "pass",
    "kind": "Astra + analytic expert · matched R3",
    "result": "Independently qualified · analytic motors",
    "caption": "Same p001030 / pose 2 / R3. Three real gpt-6-astra decisions with GivenContactExpert local motor/contact execution; independently qualified. 112.2 simulated seconds; inference waiting omitted."
  }
};
const initialTagline = document.querySelector('#tagline').innerHTML;
const video = document.querySelector('#main-video');
const videoBox = document.querySelector('.video-box');
const stateMessage = document.querySelector('#video-state-message');
const retry = document.querySelector('#video-retry');
let selected='expert', videoState='loading', loadingTimer;
const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
let taglineObserver;

function updateVideoCopy(){
  const data=videos[selected];
  document.querySelector('#video-caption').textContent=data.caption;
  document.querySelector('#video-kind').textContent=data.kind;
  const result=document.querySelector('#video-result');
  result.textContent=data.result; result.className=data.tone;
  document.querySelector('#video-evidence').href=data.evidence;
  video.setAttribute('aria-label',`${data.kind} actual Isaac Sim recording`);
  const messages={
    loading:'Loading the actual recording…',
    buffering:'Loading more of the recording…',
    error:'The recording could not load. Try again, or open the video file below.'
  };
  if(messages[videoState]) stateMessage.textContent=messages[videoState];
  retry.textContent='Try loading again';
  document.querySelector('#video-file-link')?.remove();
  if(videoState==='error'){
    const link=document.createElement('a'); link.id='video-file-link'; link.href=data.src;
    link.className='caption-1'; link.textContent='Open the actual video file ↗';
    document.querySelector('#video-state').append(link);
  }
}
function setVideoState(state){
  videoState=state; videoBox.dataset.state=state==='buffering'?'loading':state;
  videoBox.setAttribute('aria-busy',String(state==='loading'||state==='buffering'));
  retry.hidden=state!=='error';
  if(state==='ready'||state==='error') clearTimeout(loadingTimer);
  updateVideoCopy();
}
function beginLoading(){
  clearTimeout(loadingTimer); setVideoState('loading');
  loadingTimer=setTimeout(()=>{if(video.readyState===0)setVideoState('error');},15000);
}
video.addEventListener('loadedmetadata',()=>{if(video.readyState>=2)setVideoState('ready');});
video.addEventListener('canplay',()=>setVideoState('ready'));
video.addEventListener('playing',()=>setVideoState('ready'));
video.addEventListener('waiting',()=>setVideoState('buffering'));
video.addEventListener('error',()=>setVideoState('error'));
video.addEventListener('stalled',()=>{if(video.readyState<2)setVideoState('buffering');});
retry.addEventListener('click',()=>{beginLoading();video.load();});
for(const button of document.querySelectorAll('[data-video]'))button.addEventListener('click',()=>{
  if(button.dataset.video===selected) return;
  selected=button.dataset.video;
  video.pause(); video.poster=videos[selected].poster;
  beginLoading(); video.src=videos[selected].src; video.load();
  for(const tab of document.querySelectorAll('[data-video]')){
    const active=tab===button;tab.classList.toggle('active',active);tab.setAttribute('aria-pressed',String(active));
  }
});

function prepareTagline(){
  taglineObserver?.disconnect();
  const tagline=document.querySelector('#tagline');
  const walker=document.createTreeWalker(tagline,NodeFilter.SHOW_TEXT);
  const nodes=[]; while(walker.nextNode()) nodes.push(walker.currentNode);
  let wordIndex=0;
  for(const node of nodes){
    const parts=node.textContent.split(/(\s+)/u);const fragment=document.createDocumentFragment();
    for(const part of parts){
      if(!part)continue;
      if(/^\s+$/u.test(part)){fragment.append(part);continue;}
      const span=document.createElement('span');span.className='tagline-word';span.textContent=part;span.dataset.order=wordIndex++;
      fragment.append(span);
    }
    node.replaceWith(fragment);
  }
  const words=[...tagline.querySelectorAll('.tagline-word')];
  if(motionPreference.matches||!('IntersectionObserver' in window)){
    words.forEach(word=>word.classList.add('is-active'));return;
  }
  taglineObserver=new IntersectionObserver(entries=>{
    entries.filter(entry=>entry.isIntersecting).sort((a,b)=>a.target.dataset.order-b.target.dataset.order).forEach((entry,index)=>{
      setTimeout(()=>entry.target.classList.add('is-active'),index*80);
      taglineObserver.unobserve(entry.target);
    });
  },{rootMargin:'0px 0px -22% 0px',threshold:1});
  words.forEach(word=>taglineObserver.observe(word));
}
for(const button of document.querySelectorAll('[data-copy]'))button.addEventListener('click',async()=>{
  try{await navigator.clipboard.writeText(document.getElementById(button.dataset.copy).textContent);button.textContent='Copied';}
  catch{button.textContent='Select text to copy';}
});

const menu=document.querySelector('#mobile-menu');
const menuToggle=document.querySelector('#menu-toggle');
function closeMenu(){
  menu.close();menuToggle.setAttribute('aria-expanded','false');delete document.body.dataset.menuOpen;
}
menuToggle.addEventListener('click',()=>{
  if(menu.open){closeMenu();return;}
  menuToggle.setAttribute('aria-expanded','true');document.body.dataset.menuOpen='';menu.showModal();
});
document.querySelector('#menu-close').addEventListener('click',closeMenu);
menu.addEventListener('keydown',event=>{
  if(event.key!=='Tab')return;
  const items=[...menu.querySelectorAll('a[href],button:not([disabled])')].filter(el=>!el.hidden);
  const first=items[0],last=items[items.length-1];
  if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}
  else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}
});
menu.addEventListener('cancel',()=>{menuToggle.setAttribute('aria-expanded','false');delete document.body.dataset.menuOpen;});
menu.addEventListener('close',()=>{menuToggle.setAttribute('aria-expanded','false');delete document.body.dataset.menuOpen;});
menu.querySelectorAll('nav a').forEach(link=>link.addEventListener('click',()=>closeMenu()));
window.matchMedia('(min-width: 801px)').addEventListener('change',event=>{if(event.matches&&menu.open)closeMenu();});

if('IntersectionObserver' in window){
  if(!motionPreference.matches) document.documentElement.classList.add('js-motion');
  const sectionObserver=new IntersectionObserver(entries=>{
    for(const entry of entries)if(entry.isIntersecting){entry.target.classList.add('is-visible');sectionObserver.unobserve(entry.target);}
  },{threshold:.08});
  document.querySelectorAll('.reveal').forEach(el=>sectionObserver.observe(el));
  const navObserver=new IntersectionObserver(entries=>{
    const visible=entries.filter(entry=>entry.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top);
    if(!visible.length)return;
    const href='#'+visible[0].target.id;
    document.querySelectorAll('.desktop-nav a,.mobile-menu nav a').forEach(link=>{
      if(link.getAttribute('href')===href)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');
    });
  },{rootMargin:'-15% 0px -50% 0px',threshold:0});
  ['demo','training','rebuilt-comparison','benchmark','astra','questions'].forEach(id=>navObserver.observe(document.getElementById(id)));
}
motionPreference.addEventListener('change',()=>{
  document.documentElement.classList.toggle('js-motion',!motionPreference.matches);
  if(motionPreference.matches)document.querySelectorAll('.reveal').forEach(el=>el.classList.add('is-visible'));
  // Rebuild from the untranslated source, avoiding nested word spans.
  document.querySelector('#tagline').innerHTML=initialTagline;
  prepareTagline();
});
prepareTagline();
document.documentElement.classList.add('js-video');
beginLoading();
if(video.error)setVideoState('error');
else if(video.readyState>=2)setVideoState('ready');
