'use strict';

const select = selector => document.querySelector(selector);
const nav = [...document.querySelectorAll('nav a')];
const sections = nav.map(link => select(link.hash));

function updateNavigation() {
  const threshold = window.innerWidth <= 1050 ? 110 : 64;
  const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const current = bottom ? nav.length - 1 :
    Math.max(0, sections.findLastIndex(section => section.getBoundingClientRect().top <= threshold));
  if (nav[current].hasAttribute('aria-current')) return;
  nav.forEach(link => link.removeAttribute('aria-current'));
  nav[current].setAttribute('aria-current', 'location');
  const bar = select('nav');
  if (bar.scrollWidth > bar.clientWidth) {
    bar.scrollLeft = nav[current].offsetLeft - bar.clientWidth / 2;
  }
}
window.addEventListener('scroll', updateNavigation, {passive: true});
window.addEventListener('resize', updateNavigation);
updateNavigation();

const player = select('.player');
const hq = select('#hq');
const lq = select('#lq');
const videos = [hq, lq];
const split = select('#split');
const play = select('#play');
const time = select('#time');
const hint = select('#hint');
const instruction = hint.textContent;
const clips = document.querySelectorAll('[data-scene]');
const base = 'https://github.com/H-oliday/SwiftVR/releases/download/demo_videos/';
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let inView = false;
let autoPlay = !reducedMotion.matches;
let playing = false;
let loading = false;
let pendingSeek = 0;
let generation = 0;

function stamp(seconds) {
  return Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
}

function showTime(position) {
  time.value = position;
  select('output').textContent = stamp(position) + ' / ' + stamp(Number(time.max));
}

function setPlaying(value) {
  playing = value;
  play.setAttribute('aria-label', value ? 'Pause comparison' : 'Play comparison');
  play.querySelector('path').setAttribute('d', value ?
    'M5 3h5v18H5zM14 3h5v18h-5z' : 'M6 3v18l15-9z');
}

function stop() {
  generation++;
  setPlaying(false);
  videos.forEach(video => video.pause());
}

function start() {
  const request = ++generation;
  setPlaying(true);
  hint.textContent = instruction;
  Promise.all(videos.map(video => video.play())).catch(error => {
    if (generation !== request || error.name === 'AbortError') return;
    stop();
    if (error.name !== 'NotAllowedError') {
      hint.textContent = 'Video unavailable. Try the GitHub downloads below.';
    }
  });
}

// The release files have slightly different frame rates. Use the restored
// track as the clock and match the relative position in the input track.
function inputTime(seconds) {
  return seconds * lq.duration / hq.duration;
}

function seek(seconds) {
  pendingSeek = seconds;
  showTime(seconds);
  if (loading) {
    // Scrubbing before the first play also needs both tracks' durations.
    for (const video of videos) video.preload = 'auto';
    return;
  }
  hq.currentTime = seconds;
  lq.currentTime = inputTime(seconds);
}

function changeScene(button) {
  if (button.getAttribute('aria-pressed') === 'true' && hq.src) return;
  stop();
  loading = true;
  pendingSeek = 0;
  const id = button.dataset.scene;
  clips.forEach(clip => clip.setAttribute('aria-pressed', String(clip === button)));
  player.style.setProperty('--ratio', button.dataset.ratio);
  hint.textContent = instruction;
  time.max = button.dataset.seconds;
  showTime(0);
  for (const video of videos) {
    const name = 'demo_' + id + '_' + video.id;
    video.preload = 'none';
    video.poster = 'static/video/' + name + '.jpg';
    video.src = base + name + '.mp4';
    video.load();
  }
  select('#original').href = lq.src;
  select('#restored').href = hq.src;
  if (autoPlay && inView) start();
}

for (const video of videos) {
  video.addEventListener('loadedmetadata', () => {
    if (!videos.every(track => Number.isFinite(track.duration) && track.duration > 0)) return;
    loading = false;
    player.style.setProperty('--ratio', hq.videoWidth + ' / ' + hq.videoHeight);
    time.max = hq.duration;
    lq.playbackRate = lq.duration / hq.duration;
    if (pendingSeek) seek(pendingSeek);
    else showTime(hq.currentTime);
  });
  video.addEventListener('error', () => {
    if (!video.error) return;
    stop();
    hint.textContent = 'Video unavailable. Try the GitHub downloads below.';
  });
  video.addEventListener('waiting', () => {
    if (!playing || loading || video.seeking || video.readyState >= 3) return;
    for (const other of videos) if (other !== video) other.pause();
  });
  video.addEventListener('canplay', () => {
    if (playing && videos.every(track => track.readyState >= 3) && videos.some(track => track.paused)) start();
  });
}
hq.addEventListener('timeupdate', () => {
  if (loading || hq.seeking) return;
  showTime(hq.currentTime);
  if (playing && !lq.seeking && Math.abs(lq.currentTime - inputTime(hq.currentTime)) > 0.06) {
    lq.currentTime = inputTime(hq.currentTime);
  }
});
hq.addEventListener('ended', () => {
  if (!playing) return;
  seek(0);
  start();
});
clips.forEach(button => button.addEventListener('click', () => changeScene(button)));
play.addEventListener('click', () => {
  autoPlay = !playing && !reducedMotion.matches;
  playing ? stop() : start();
});
time.addEventListener('input', () => seek(time.valueAsNumber));
split.addEventListener('input', () => {
  select('.comparison').style.setProperty('--split', split.value + '%');
  select('.left').hidden = split.valueAsNumber < 18;
  select('.right').hidden = split.valueAsNumber > 78;
});
const expand = select('#expand');
expand.hidden = !document.fullscreenEnabled;
expand.addEventListener('click', () => document.fullscreenElement ?
  document.exitFullscreen() : player.requestFullscreen());
document.addEventListener('fullscreenchange', () => {
  expand.setAttribute('aria-label', document.fullscreenElement ? 'Exit fullscreen' : 'Enter fullscreen');
});
changeScene(clips[0]);
// Keep the full-length comparison idle until it comes into view.
new IntersectionObserver(([entry]) => {
  inView = entry.intersectionRatio >= 0.15;
  if (!inView && playing) stop();
  if (inView && autoPlay && !playing) start();
}, {threshold: 0.15}).observe(player);

const copyButton = select('#copy');
copyButton.addEventListener('click', async () => {
  const code = select('#bibtex-code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    copyButton.textContent = 'Copied!';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    copyButton.textContent = 'Selected for copying';
  }
  setTimeout(() => { copyButton.textContent = 'Copy BibTeX'; }, 2200);
});
