import { FaceLandmarker, FilesetResolver, DrawingUtils } from '../vendor/tasks-vision/vision_bundle.mjs';
import { DriverMonitor, STATES, ALARM_STATES } from './detector.js';
import { CnnRunner, listModels } from './cnn.js';

const $ = (id) => document.getElementById(id);
const WASM_URL = new URL('../vendor/tasks-vision/wasm', import.meta.url).href;
const MODEL_URL = new URL('../models/face_landmarker.task', import.meta.url).href;

// Chỉ số landmark MediaPipe Face Mesh (468 điểm)
const L_EYE = [33, 160, 158, 133, 153, 144];   // p1..p6
const R_EYE = [362, 385, 387, 263, 373, 380];
const MOUTH_H = [78, 308];
const MOUTH_V = [[81, 178], [13, 14], [311, 402]];

// ---------- Cài đặt (lưu trong trình duyệt) ----------
const SETTINGS_KEY = 'dg-settings';
const HISTORY_KEY = 'dg-history';
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* bỏ qua */ } },
};
const settings = Object.assign(
  { mode: 'fusion', sensitivity: 'mid', eyeSec: 1.5, volume: 0.8, vibrate: true, mesh: true, muted: false, cnnModel: null, view: 'drive' },
  store.get(SETTINGS_KEY, {}),
);
const saveSettings = () => store.set(SETTINGS_KEY, settings);

if (!['landmark', 'model', 'cnn', 'fusion'].includes(settings.mode)) settings.mode = 'fusion';
const monitor = new DriverMonitor({ mode: settings.mode, sensitivity: settings.sensitivity, eyeSec: settings.eyeSec });
const cnn = new CnnRunner();

// ---------- Âm thanh + rung ----------
class Alarm {
  constructor() { this.ctx = null; this.kind = null; this.timer = null; }
  ensure() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === 'suspended') this.ctx.resume();
  }
  tone(freq, at, dur, type = 'square', vol = 1) {
    const ctx = this.ctx;
    if (!ctx || settings.muted || settings.volume <= 0) return;
    const o = ctx.createOscillator(), g = ctx.createGain();
    const v = vol * settings.volume * 0.5;
    o.type = type; o.frequency.value = freq;
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(v, at + 0.012);
    g.gain.setValueAtTime(v, at + dur - 0.03);
    g.gain.linearRampToValueAtTime(0, at + dur);
    o.connect(g).connect(ctx.destination);
    o.start(at); o.stop(at + dur + 0.02);
  }
  burst(kind) {
    if (this.ctx) {
      const t = this.ctx.currentTime + 0.01;
      if (kind === 'drowsy') { this.tone(988, t, 0.18); this.tone(740, t + 0.22, 0.18); this.tone(988, t + 0.44, 0.18); }
      else { this.tone(784, t, 0.25, 'sawtooth', 0.8); this.tone(784, t + 0.36, 0.25, 'sawtooth', 0.8); }
    }
    if (settings.vibrate && navigator.vibrate) navigator.vibrate(kind === 'drowsy' ? [350, 120, 350] : [250, 200, 250]);
  }
  start(kind) {
    if (this.kind === kind) return;
    this.stop();
    this.kind = kind;
    this.burst(kind);
    this.timer = setInterval(() => this.burst(kind), kind === 'drowsy' ? 900 : 1400);
  }
  stop() {
    clearInterval(this.timer); this.timer = null; this.kind = null;
    if (navigator.vibrate) navigator.vibrate(0);
  }
  chime() {
    if (!this.ctx) return;
    const t = this.ctx.currentTime + 0.01;
    this.tone(660, t, 0.14, 'sine', 0.7); this.tone(880, t + 0.16, 0.2, 'sine', 0.7);
    if (settings.vibrate && navigator.vibrate) navigator.vibrate(120);
  }
}
const alarm = new Alarm();

// ---------- Hình học ----------
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
function toPx(lm, w, h) { return lm.map((p) => ({ x: p.x * w, y: p.y * h })); }
function ear(p, idx) {
  const [p1, p2, p3, p4, p5, p6] = idx.map((i) => p[i]);
  return (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4));
}
function mar(p) {
  const w = dist(p[MOUTH_H[0]], p[MOUTH_H[1]]);
  const v = MOUTH_V.reduce((s, [a, b]) => s + dist(p[a], p[b]), 0) / MOUTH_V.length;
  return v / w;
}
// Ma trận 4x4 (column-major) -> góc Euler (độ)
function headPose(m) {
  const d = m.data;
  const r00 = d[0], r10 = d[1], r20 = d[2], r21 = d[6], r22 = d[10];
  const deg = 180 / Math.PI;
  return {
    pitch: Math.atan2(r21, r22) * deg,
    yaw: Math.atan2(-r20, Math.hypot(r21, r22)) * deg,
    roll: Math.atan2(r10, r00) * deg,
  };
}
function extract(res, w, h) {
  if (!res.faceLandmarks || !res.faceLandmarks.length) return { face: false };
  const lm = res.faceLandmarks[0];
  const p = toPx(lm, w, h);
  const bs = {};
  for (const c of res.faceBlendshapes?.[0]?.categories || []) bs[c.categoryName] = c.score;
  const pose = res.facialTransformationMatrixes?.[0] ? headPose(res.facialTransformationMatrixes[0]) : { yaw: 0, pitch: 0, roll: 0 };
  return {
    face: true,
    ear: (ear(p, L_EYE) + ear(p, R_EYE)) / 2,
    mar: mar(p),
    blink: ((bs.eyeBlinkLeft ?? 0) + (bs.eyeBlinkRight ?? 0)) / 2,
    jaw: bs.jawOpen ?? 0,
    yaw: pose.yaw, pitch: pose.pitch, roll: pose.roll,
    lm,
  };
}

// ---------- Trạng thái ứng dụng ----------
const video = $('video'), overlay = $('overlay'), octx = overlay.getContext('2d');
const viewport = $('viewport');
let landmarker = null, drawer = null, backend = '';
let running = false, source = null, stream = null, lastVideoTime = -1, rafId = 0;
let fps = 0, lat = 0, lastFrameT = 0, lastUi = 0, lastChart = 0;
const series = [];               // {t, eye, mouth}
let lastOut = null, wakeLock = null;

async function loadModel() {
  const status = $('loadStatus');
  try {
    const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5, minFacePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU')); backend = 'GPU'; }
    catch (e) { console.warn('GPU delegate lỗi, chuyển CPU', e); landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU')); backend = 'CPU'; }
    drawer = new DrawingUtils(octx);
    $('chipBackend').textContent = `WASM · ${backend}`;
    $('btnStart').disabled = false;
    $('fileInput').disabled = false;
    $('btnUpload').classList.remove('is-disabled');
    $('btnUpload').textContent = 'Phân tích video có sẵn';
    status.textContent = 'Mô hình đã sẵn sàng (Face Landmarker, 478 điểm + 52 blendshape).';
    initCnn();
  } catch (e) {
    console.error(e);
    status.textContent = 'Không tải được mô hình: ' + (e.message || e);
    $('btnUpload').textContent = 'Lỗi tải mô hình';
  }
}

let mode = null;                 // 'camera' | 'analyze' | 'review'
let tsCounter = 0;
const nextTs = () => (tsCounter = Math.max(tsCounter + 1, performance.now()));
const ANA_FPS = 12;              // số khung lấy mẫu mỗi giây video khi phân tích
let ana = null;

const fmt = (s) => {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60), r = s - m * 60;
  return `${String(m).padStart(2, '0')}:${r.toFixed(1).padStart(4, '0')}`;
};
function waitEvent(el, ev, ms = 4000) {
  return new Promise((res) => {
    let done = false;
    const h = () => { if (done) return; done = true; el.removeEventListener(ev, h); res(true); };
    el.addEventListener(ev, h);
    setTimeout(() => { if (!done) { done = true; el.removeEventListener(ev, h); res(false); } }, ms);
  });
}
async function seekTo(t) {
  if (Math.abs(video.currentTime - t) < 1e-4) return;
  const p = waitEvent(video, 'seeked', 3000);
  video.currentTime = t;
  await p;
}

// ---------- Camera trực tiếp ----------
async function startCamera() {
  alarm.ensure();
  if (!window.isSecureContext) {
    $('loadStatus').textContent = 'Camera chỉ mở được qua HTTPS (link GitHub Pages / Netlify) hoặc localhost. Địa chỉ http://192.168… sẽ bị trình duyệt chặn camera.';
    return;
  }
  try {
    haltAll();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    video.srcObject = stream; video.loop = false;
    viewport.classList.add('mirror');
    source = 'camera';
    await video.play();
    beginCamera();
  } catch (e) {
    console.error(e);
    $('loadStatus').textContent = e.name === 'NotAllowedError'
      ? 'Bạn đã chặn quyền camera. Mở lại quyền camera cho trang này rồi thử lại.'
      : 'Không mở được camera: ' + (e.message || e.name);
  }
}

function beginCamera() {
  mode = 'camera';
  $('startScreen').hidden = true; $('vbar').hidden = true; $('report').hidden = true;
  $('btnStop').disabled = false; $('btnCalib').disabled = false;
  monitor.reset(); cnn.reset(); perf.start('camera');
  series.length = 0;
  monitor.startCalibration(performance.now());
  running = true; lastVideoTime = -1; lastAdvance = performance.now(); stale = false;
  syncView();
  requestWakeLock();
  cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(cameraLoop);
}

// Camera đứng hình (bị app khác chiếm, mất quyền, máy treo) thì KHÔNG được hiện trạng thái cũ như thể vẫn đang giám sát.
const STALE_MS = 1500;
let lastAdvance = 0, stale = false;
function cameraLoop() {
  if (!running || mode !== 'camera') return;
  const t = performance.now();
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime; lastAdvance = t;
    if (stale) { stale = false; monitor.startCalibration(t); cnn.recalibrate(); }
    const f = runDetect();
    if (f) { cnn.step(f, video, t, !!monitor.calib); applyFrame(f, t); }
  } else if (!stale && t - lastAdvance > STALE_MS && document.visibilityState === 'visible') {
    stale = true;
    alarm.stop(); alarm.chime();
    const o = { state: 'nosignal', reason: 'Camera không gửi hình mới: hệ thống đang KHÔNG giám sát. Kiểm tra camera hoặc bấm Dừng rồi mở lại.' };
    renderState(o); renderAlarm(o);
    addHistory({ state: 'nosignal', reason: 'Camera đứng hình' });
    if (video.paused) video.play().catch(() => {});
  }
  rafId = requestAnimationFrame(cameraLoop);
}

// ---------- Phân tích video tải lên ----------
async function startFile(file) {
  if (!file || !landmarker) return;
  alarm.ensure();
  haltAll();
  video.loop = false;
  video.src = URL.createObjectURL(file);
  viewport.classList.remove('mirror');
  source = 'file';
  const ok = await waitEvent(video, 'loadeddata', 15000);
  if (!ok || !isFinite(video.duration) || !video.videoWidth) {
    $('startScreen').hidden = false;
    $('loadStatus').textContent = 'Không đọc được video này. Hãy thử file .mp4 (H.264) hoặc .webm.';
    return;
  }
  video.pause();
  ana = { name: file.name, duration: video.duration, token: 0 };
  analyze();
}

async function analyze() {
  if (!ana) return;
  const token = ++ana.token;
  Object.assign(ana, { t: 0, paused: false, done: false, timeline: [], events: [], wall0: performance.now(), pausedMs: 0 });
  mode = 'analyze'; running = true;
  $('startScreen').hidden = true; $('vbar').hidden = false; $('report').hidden = true;
  $('btnStop').disabled = false; $('btnCalib').disabled = true;
  $('btnPause').textContent = 'Tạm dừng';
  video.pause();
  monitor.reset(); series.length = 0; cnn.reset();
  monitor.startCalibration(0);
  const step = 1 / ANA_FPS;
  while (ana && ana.token === token && ana.t <= ana.duration) {
    if (ana.paused) { const p0 = performance.now(); await new Promise((r) => setTimeout(r, 100)); ana.pausedMs += performance.now() - p0; continue; }
    await seekTo(Math.min(ana.t, ana.duration - 0.001));
    if (!ana || ana.token !== token) return;
    const now = ana.t * 1000;
    const f = runDetect();
    const pending = f ? cnn.step(f, video, now, !!monitor.calib) : null;
    if (pending) await pending;        // chờ CNN để kết quả không phụ thuộc tốc độ máy
    if (!ana || ana.token !== token) return;
    const out = f ? applyFrame(f, now) : null;
    if (out) ana.timeline.push({ t: ana.t, state: out.state, reason: out.reason, face: !!out.raw?.face,
      raw: out.state !== 'calibrating' && (!out.raw?.face || out.closed || (out.offDur || 0) > 0),
      cnnMouth: out.raw?.cnnMouth != null ? +out.raw.cnnMouth.toFixed(3) : null, cnnTop: out.raw?.cnn?.top ?? null, mouthOpen: !!out.mouthOpen });
    ana.t += step;
    if (performance.now() - lastUi > 120) {
      lastUi = performance.now();
      if (out) renderUi(out);
      drawTimeline(); renderProgress();
      await new Promise((r) => setTimeout(r, 0));   // nhường cho trình duyệt vẽ lại
    }
  }
  if (ana && ana.token === token) finishAnalysis();
}

function finishAnalysis() {
  ana.done = true; ana.wallMs = performance.now() - ana.wall0 - ana.pausedMs;
  running = false; mode = 'review';
  alarm.stop();
  for (const e of ana.events) if (e.dur == null && e.state !== 'yawn') e.dur = +(ana.duration - e.t).toFixed(1);
  $('btnPause').textContent = 'Phát lại video';
  renderReport();
  drawTimeline(); renderProgress();
  $('report').scrollIntoView?.({ behavior: 'smooth', block: 'nearest' });
}

function stateAt(t) {
  const tl = ana?.timeline || [];
  if (!tl.length) return null;
  let lo = 0, hi = tl.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (tl[m].t <= t) lo = m; else hi = m - 1; }
  return tl[lo];
}

// Xem lại: vẽ landmark ở khung hiện tại + trạng thái đã tính lúc phân tích
function showReviewFrame() {
  const f = runDetect();
  const e = stateAt(video.currentTime);
  if (!e) return;
  const o = { state: e.state, reason: e.reason };
  renderState(o); renderAlarm(o);
  if (f) drawOverlay(f, { closed: false, mouthOpen: false, dy: 0, dp: 0 });
  drawTimeline(); renderProgress();
}
async function seekReview(t) {
  if (mode !== 'review') return;
  video.pause();
  await seekTo(Math.max(0, Math.min(t, ana.duration - 0.001)));
  showReviewFrame();
}
function reviewLoop() {
  if (mode !== 'review' || video.paused) return;
  if (video.currentTime !== lastVideoTime) { lastVideoTime = video.currentTime; showReviewFrame(); }
  rafId = requestAnimationFrame(reviewLoop);
}
video.addEventListener('ended', () => { if (mode === 'review') $('btnPause').textContent = 'Phát lại video'; });

function renderProgress() {
  if (!ana) return;
  const cur = mode === 'analyze' ? ana.t : video.currentTime;
  $('vTime').textContent = `${fmt(cur)} / ${fmt(ana.duration)}`;
  if (mode === 'analyze') {
    const wall = (performance.now() - ana.wall0 - ana.pausedMs) / 1000;
    const pct = Math.min(100, (ana.t / ana.duration) * 100);
    $('vProg').textContent = ana.paused ? `Đã tạm dừng ở ${pct.toFixed(0)}%`
      : `Đang phân tích ${pct.toFixed(0)}% · ${(ana.t / Math.max(wall, 0.01)).toFixed(1)}× thời gian thực`;
  } else {
    $('vProg').textContent = `Xong · ${ana.name}`;
  }
}

const STATE_COLOR = { alert: '--ok', fatigue: '--warn', distracted: '--distract', drowsy: '--bad', calibrating: '--accent' };

// Gộp các khung bị báo động thành các đoạn "không tập trung" [start, end].
// Đầu đoạn lùi về lúc dấu hiệu thực sự bắt đầu (trước khi đủ ngưỡng thời gian),
// cuối đoạn bỏ phần 1 s giữ cảnh báo sau khi dấu hiệu đã hết.
function cleanReason(r = '') {
  if (r.startsWith('PERCLOS')) return 'Nhắm mắt nhiều (PERCLOS)';
  if (r.startsWith('Nhắm mắt')) return 'Nhắm mắt lâu (buồn ngủ)';
  return r.replace(/\s+\d.*$/, '');
}
function focusIntervals() {
  const tl = ana.timeline, step = 1 / ANA_FPS, out = [];
  let i = 0;
  while (i < tl.length) {
    if (!ALARM_STATES.has(tl[i].state)) { i++; continue; }
    let a = i, b = i;
    while (b + 1 < tl.length && ALARM_STATES.has(tl[b + 1].state)) b++;
    while (a > 0 && tl[a - 1].raw && tl[a - 1].state !== 'calibrating') a--;
    let e = b;
    while (e > a && !tl[e].raw) e--;
    const reasons = [];
    for (let k = i; k <= b; k++) { const r = cleanReason(tl[k].reason); if (r && !reasons.includes(r)) reasons.push(r); }
    const kind = tl.slice(i, b + 1).some((s) => s.state === 'drowsy') ? 'drowsy' : 'distracted';
    const iv = { start: +tl[a].t.toFixed(2), end: +Math.min(ana.duration, tl[e].t + step).toFixed(2), kind, reasons };
    const prev = out[out.length - 1];
    if (prev && iv.start <= prev.end + step) {
      prev.end = iv.end; if (kind === 'drowsy') prev.kind = 'drowsy';
      for (const r of reasons) if (!prev.reasons.includes(r)) prev.reasons.push(r);
    } else out.push(iv);
    i = b + 1;
  }
  for (const iv of out) iv.dur = +(iv.end - iv.start).toFixed(1);
  return out;
}

function drawTimeline() {
  const c = $('timeline');
  if (!ana || c.offsetParent === null) return;
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const css = getComputedStyle(document.documentElement);
  const col = (n) => css.getPropertyValue(n).trim();
  g.fillStyle = col('--surface-2'); g.fillRect(0, 0, W, H);
  const X = (t) => (t / ana.duration) * W;
  const sw = W / ana.duration / ANA_FPS + 0.6;
  const topH = Math.round(H * 0.62), gap = 3, botY = topH + gap, botH = H - botY;
  // Hàng trên: tập trung / không tập trung
  for (const s of ana.timeline) {
    g.fillStyle = col(s.state === 'calibrating' ? '--accent' : '--ok');
    g.fillRect(X(s.t), 0, sw, topH);
  }
  g.fillStyle = col('--bad');
  for (const iv of focusIntervals()) g.fillRect(X(iv.start), 0, Math.max(2, X(iv.end) - X(iv.start)), topH);
  // Hàng dưới: chi tiết trạng thái
  for (const s of ana.timeline) {
    g.fillStyle = col(STATE_COLOR[s.state] || '--muted');
    g.globalAlpha = s.face ? 1 : 0.45;
    g.fillRect(X(s.t), botY, sw, botH);
  }
  g.globalAlpha = 1;
  g.fillStyle = col('--warn');
  for (const e of ana.events) if (e.state === 'yawn') { g.beginPath(); g.arc(X(e.t), botY + botH / 2, 3, 0, Math.PI * 2); g.fill(); }
  const cur = mode === 'analyze' ? ana.t : video.currentTime;
  g.fillStyle = col('--fg'); g.fillRect(Math.min(W - 2, X(cur)), 0, 2, H);
}

const H_LABEL_R = { drowsy: 'Buồn ngủ', distracted: 'Mất tập trung', fatigue: 'Mệt mỏi', yawn: 'Ngáp' };
function summary() {
  const step = 1 / ANA_FPS;
  let calib = 0, noFace = 0;
  for (const s of ana.timeline) { if (s.state === 'calibrating') calib += step; else if (!s.face) noFace += step; }
  const intervals = focusIntervals();
  const watched = Math.max(0, ana.duration - calib);
  const notFocused = intervals.reduce((a, iv) => a + iv.dur, 0);
  const cnt = (st) => ana.events.filter((e) => e.state === st).length;
  return {
    video: ana.name, duration: +ana.duration.toFixed(2), calibrationSeconds: +calib.toFixed(1),
    focusedRatio: watched > 0 ? +Math.max(0, 1 - notFocused / watched).toFixed(3) : 1,
    notFocusedSeconds: +notFocused.toFixed(1),
    notFocusedCount: intervals.length,
    longestSeconds: intervals.reduce((a, iv) => Math.max(a, iv.dur), 0),
    intervals,
    yawns: cnt('yawn'), fatigueSignals: cnt('fatigue'),
    noFaceSeconds: +noFace.toFixed(1),
    calibrated: monitor.base.calibrated,
    processingSpeed: +(ana.duration / Math.max(ana.wallMs / 1000, 0.01)).toFixed(2),
  };
}
function renderReport() {
  const s = summary();
  const rep = $('report');
  const pct = Math.round(s.focusedRatio * 100);
  let v = 'ok', title = 'Tập trung suốt video';
  let sub = `Không có đoạn nào mất tập trung trong ${fmt(ana.duration)} video.`;
  if (s.notFocusedCount) {
    v = s.intervals.some((iv) => iv.kind === 'drowsy') ? 'drowsy' : 'distracted';
    title = `Có ${s.notFocusedCount} đoạn không tập trung`;
    sub = `Tổng ${s.notFocusedSeconds} s không tập trung, tức ${100 - pct}% thời gian được xét (đã bỏ ${s.calibrationSeconds} s hiệu chỉnh đầu video).`;
  }
  if (s.yawns || s.fatigueSignals) sub += ` Có ${s.yawns} lần ngáp, ghi riêng là dấu hiệu mệt mỏi, không tính vào mất tập trung.`;
  if (!s.calibrated) sub += ' Không hiệu chỉnh được ở 3 giây đầu nên đang dùng ngưỡng mặc định.';
  rep.dataset.v = v;
  $('verdict').textContent = title;
  $('verdictSub').textContent = sub;
  const stat = (label, val, small) => `<div class="r-stat"><span>${label}</span><b>${val}${small ? `<small> ${small}</small>` : ''}</b></div>`;
  $('rStats').innerHTML =
    stat('Tỉ lệ tập trung', `${pct}%`) +
    stat('Số đoạn không tập trung', `${s.notFocusedCount}`) +
    stat('Tổng thời gian không tập trung', `${s.notFocusedSeconds}`, 's') +
    stat('Đoạn dài nhất', `${s.longestSeconds}`, 's') +
    stat('Không thấy mặt', `${s.noFaceSeconds}`, 's') +
    stat('Tốc độ so với thời gian thực', `${s.processingSpeed}×`);
  const ol = $('rEvents');
  ol.textContent = '';
  const row = (cls, state, time, label, detail, dur, seek) => {
    const li = document.createElement('li');
    const b = document.createElement('button'); b.type = 'button'; b.dataset.s = state; b.className = cls;
    const t = document.createElement('span'); t.className = 't'; t.textContent = time;
    const w = document.createElement('span'); w.className = 'w';
    const wb = document.createElement('b'); wb.textContent = label;
    const ws = document.createElement('span'); ws.textContent = detail ? ' · ' + detail : '';
    w.append(wb, ws);
    const d = document.createElement('span'); d.className = 'd'; d.textContent = dur;
    b.append(t, w, d);
    b.addEventListener('click', () => seekReview(seek));
    li.append(b); ol.append(li);
  };
  if (!s.intervals.length) {
    const li = document.createElement('li'); li.className = 'r-empty'; li.textContent = 'Không có đoạn nào.'; ol.append(li);
  }
  for (const iv of s.intervals) {
    row('range', iv.kind, `${fmt(iv.start)}–${fmt(iv.end)}`, 'Không tập trung', iv.reasons.join(', '), `${iv.dur} s`, iv.start - 0.3);
  }
  const tired = ana.events.filter((e) => e.state === 'yawn' || e.state === 'fatigue');
  if (tired.length) {
    const li = document.createElement('li'); li.className = 'r-sub'; li.textContent = 'Dấu hiệu mệt mỏi (ghi riêng)'; ol.append(li);
    for (const e of tired) row('range', e.state, fmt(e.t), H_LABEL_R[e.state], e.reason, '', e.t - 0.3);
  }
  rep.hidden = false;
}

// ---------- Dùng chung ----------
function haltAll() {
  running = false; mode = null;
  syncView();
  if (ana) ana.token++;
  cancelAnimationFrame(rafId);
  alarm.stop();
  stopSource(); video.srcObject = null;
}

function stopSource() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  if (video.src && video.src.startsWith('blob:')) { URL.revokeObjectURL(video.src); }
  video.removeAttribute('src');
  video.load();
}

function stopAll() {
  if (mode === 'camera') perf.save();
  haltAll();
  ana = null;
  monitor.reset();
  octx.clearRect(0, 0, overlay.width, overlay.height);
  $('startScreen').hidden = false; $('vbar').hidden = true; $('report').hidden = true;
  $('btnStop').disabled = true; $('btnCalib').disabled = true;
  $('alarm').hidden = true; $('calib').hidden = true; hideAckNotice();
  renderState({ state: 'idle', reason: 'Bấm Bắt đầu giám sát để mở camera' });
  releaseWakeLock();
}

// Chạy mô hình trên khung đang hiển thị
function runDetect() {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h) return null;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  const t0 = performance.now();
  const res = landmarker.detectForVideo(video, nextTs());
  const t1 = performance.now();
  lat = lat ? lat * 0.9 + (t1 - t0) * 0.1 : t1 - t0;
  if (mode === 'camera') perf.frame(t1 - t0, t1);
  if (lastFrameT) { const inst = 1000 / Math.max(1, t1 - lastFrameT); fps = fps ? fps * 0.9 + inst * 0.1 : inst; }
  lastFrameT = t1;
  return extract(res, w, h);
}

// Một bước: phát hiện + cập nhật logic thời gian. `now` là mốc thời gian (ms):
// camera dùng đồng hồ thật, video dùng thời gian trong video.
function applyFrame(f, now) {
  const c = f.face ? cnn.current(now) : null;
  if (c && c.mouth != null) { f.cnnMouth = c.mouth; f.cnnMouthThr = cnn.meta?.mouthThr; }
  f.cnn = c;
  const out = monitor.update(f, now);
  lastOut = out;
  handleEvents(out.events, now);
  drawOverlay(f, out);
  if (out.scores) {
    const s = out.scores[settings.mode] || out.scores.fusion;
    series.push({ t: now, eye: s.eye, mouth: s.mouth });
  } else series.push({ t: now, eye: null, mouth: null });
  while (series.length && series[0].t < now - 10000) series.shift();
  if (mode === 'camera' && now - lastUi > 90) { lastUi = now; renderUi(out); }
  if (Math.abs(now - lastChart) > 60) { lastChart = now; drawChart(now); }
  return out;
}

// ---------- Vẽ landmark ----------
function drawOverlay(f, out) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!f.face || !settings.mesh) return;
  const css = getComputedStyle(document.documentElement);
  const accent = css.getPropertyValue('--accent').trim();
  const warn = css.getPropertyValue('--warn').trim();
  const bad = css.getPropertyValue('--bad').trim();
  const lw = Math.max(1.5, overlay.width / 320);
  const eyeColor = out.closed ? bad : accent;
  const mouthColor = out.mouthOpen ? warn : accent;
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, { color: 'rgba(255,255,255,0.28)', lineWidth: lw * 0.7 });
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, { color: eyeColor, lineWidth: lw });
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, { color: eyeColor, lineWidth: lw });
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_LIPS, { color: mouthColor, lineWidth: lw });
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, { color: 'rgba(255,255,255,0.4)', lineWidth: lw * 0.7 });
  drawer.drawConnectors(f.lm, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, { color: 'rgba(255,255,255,0.4)', lineWidth: lw * 0.7 });
  // Điểm dùng để tính EAR
  octx.fillStyle = '#ffffff';
  for (const i of [...L_EYE, ...R_EYE]) {
    const p = f.lm[i];
    octx.beginPath(); octx.arc(p.x * overlay.width, p.y * overlay.height, lw * 1.1, 0, Math.PI * 2); octx.fill();
  }
  // Mũi tên hướng đầu từ đỉnh mũi
  const nose = f.lm[1];
  const nx = nose.x * overlay.width, ny = nose.y * overlay.height;
  const k = overlay.width / 240;
  const dy = out.dy ?? 0, dp = out.dp ?? 0;
  octx.strokeStyle = monitor.offSince ? bad : 'rgba(255,255,255,0.75)';
  octx.lineWidth = lw * 1.4;
  octx.beginPath(); octx.moveTo(nx, ny);
  octx.lineTo(nx - Math.sin(dy * Math.PI / 180) * 40 * k, ny - Math.sin(dp * Math.PI / 180) * 40 * k);
  octx.stroke();
}

// ---------- Biểu đồ ----------
function drawChart(now) {
  const c = $('chart');
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.documentElement);
  const col = (n) => css.getPropertyValue(n).trim();
  const padL = 26, padR = 4, padT = 6, padB = 16;
  const x = (t) => padL + (1 - (now - t) / 10000) * (W - padL - padR);
  const y = (v) => padT + (1 - v) * (H - padT - padB);
  // lưới
  g.strokeStyle = col('--line'); g.lineWidth = 1;
  g.fillStyle = col('--muted'); g.font = '10px ' + col('--font-mono');
  for (const v of [0, 0.5, 1]) {
    g.beginPath(); g.moveTo(padL, y(v)); g.lineTo(W - padR, y(v)); g.stroke();
    g.fillText(v.toFixed(1), 0, y(v) + 3);
  }
  for (const s of [10, 5, 0]) g.fillText(s ? `-${s}s` : 'nay', x(now - s * 1000) - (s ? 10 : 18), H - 3);
  // ngưỡng 0.5
  g.strokeStyle = col('--muted'); g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(padL, y(0.5)); g.lineTo(W - padR, y(0.5)); g.stroke(); g.setLineDash([]);
  const line = (key, color) => {
    g.strokeStyle = color; g.lineWidth = 2; g.beginPath();
    let pen = false;
    for (const p of series) {
      if (p[key] == null) { pen = false; continue; }
      if (!pen) { g.moveTo(x(p.t), y(p[key])); pen = true; } else g.lineTo(x(p.t), y(p[key]));
    }
    g.stroke();
    const last = series[series.length - 1];
    if (last && last[key] != null) { g.fillStyle = color; g.beginPath(); g.arc(x(last.t), y(last[key]), 3, 0, Math.PI * 2); g.fill(); }
  };
  line('mouth', col('--warn'));
  line('eye', col('--accent'));
}

// ---------- Giao diện ----------
function renderState(out) {
  const st = out.state;
  viewport.dataset.state = st;
  $('statusCard').dataset.state = st;
  $('statePill').parentElement.dataset.state = st;
  const label = STATES[st]?.label || st;
  $('statePillText').textContent = label;
  $('statusValue').textContent = label;
  let reason = out.reason;
  if (!reason) {
    if (st === 'alert') reason = 'Mắt mở, đầu hướng về phía trước';
    if (st === 'calibrating') reason = out.raw && !out.raw.face ? 'Chưa thấy khuôn mặt, chỉnh lại góc điện thoại' : 'Nhìn thẳng, mắt mở tự nhiên';
  }
  $('statusReason').textContent = reason || '';
  $('driveState').textContent = label;
  $('driveReason').textContent = reason || '';
}

// Lái xe (tối giản, toàn màn hình) hay Chi tiết (bảng so sánh, biểu đồ, hiệu năng). Chỉ áp dụng khi đang mở camera.
function syncView() {
  const live = running && mode === 'camera';
  document.body.classList.toggle('live', live);
  document.body.classList.toggle('drive', live && settings.view === 'drive');
}
function setView(v) {
  settings.view = v; saveSettings(); syncView();
  if (v === 'detail') window.scrollTo({ top: 0 });
}

function renderAlarm(out) {
  const alarmOn = ALARM_STATES.has(out.state);
  $('alarm').hidden = !alarmOn;
  if (alarmOn) {
    if (!$('ackNotice').hidden) hideAckNotice();
    $('alarm').classList.toggle('distracted', out.state === 'distracted');
    $('alarmTitle').textContent = out.state === 'drowsy' ? 'BUỒN NGỦ!' : 'MẤT TẬP TRUNG!';
    $('alarmReason').textContent = out.reason;
    $('btnAck').hidden = mode !== 'camera';   // phân tích video thì không cần tắt tay
  }
}

// Người dùng đã tỉnh: tắt còi, kết thúc cảnh báo, theo dõi tiếp với ngữ cảnh mới (lịch sử giữ nguyên).
function acknowledgeAlarm() {
  if (mode !== 'camera' || !running || !ALARM_STATES.has(monitor.state)) return;
  const prev = monitor.state, now = performance.now();
  handleEvents(monitor.acknowledge(now), now);   // exit -> ghi thời lượng; enter 'alert' -> tắt còi
  alarm.stop();
  const rec = history.find((h) => h.state === prev && h.dur != null);
  if (rec) { rec.acked = true; saveHistory(); }
  const o = { ...(lastOut || {}), state: monitor.state, reason: monitor.reason };
  renderState(o); renderAlarm(o);
  showAckNotice(prev);
}
$('btnAck').addEventListener('click', acknowledgeAlarm);

// Lời nhắc sau khi tắt: tự ẩn sau 8 s, chạm để ẩn, nhường chỗ ngay khi có cảnh báo mới.
const ACK_TEXT = { drowsy: 'Còn buồn ngủ?\nDừng xe nghỉ 15 phút.', distracted: 'Hãy tập trung nhìn đường.' };
let ackTimer = null;
function showAckNotice(kind) {
  $('ackTitle').textContent = ACK_TEXT[kind] || ACK_TEXT.drowsy;
  $('ackNotice').hidden = false;
  clearTimeout(ackTimer);
  ackTimer = setTimeout(hideAckNotice, 8000);
}
function hideAckNotice() { clearTimeout(ackTimer); ackTimer = null; $('ackNotice').hidden = true; }
$('ackNotice').addEventListener('click', hideAckNotice);

function setBar(el, frac, hot = 1, warm = 0.6) {
  const v = Math.max(0, Math.min(1, frac));
  el.style.width = (v * 100).toFixed(0) + '%';
  el.classList.toggle('hot', frac >= hot);
  el.classList.toggle('warm', frac >= warm && frac < hot);
}

function renderUi(out) {
  renderState(out);
  $('chipFps').textContent = `${fps.toFixed(0)} FPS`;
  $('chipLat').textContent = `${lat.toFixed(0)} ms`;
  if (cnn.ready) $('chipCnn').textContent = cnn.encMs ? `${cnn.meta.label} ${cnn.encMs.toFixed(0)} ms` : `${cnn.meta.label}`;
  if (cnn.ready && !cnnLoading) {
    const c = out.raw?.cnn;
    if (c) {
      const parts = cnn.meta.clusters.map((k, i) => `<span class="${i === c.top ? 'on' : ''}">${k.label} ${Math.round(c.probs[i] * 100)}%</span>`);
      $('cnnNote').innerHTML = `Nhóm CNN đang thấy: <b>${c.label}</b><div class="cmp-probs">${parts.join('')}</div>`;
    } else $('cnnNote').textContent = `CNN ${cnn.meta.label}: ${out.state === 'calibrating' ? 'đang lấy mốc trong lúc hiệu chỉnh' : cnn.status}`;
  }
  if (mode === 'camera' && performance.now() - (renderUi.perfT || 0) > 1000) { renderUi.perfT = performance.now(); renderPerf(); }

  const calibrating = out.state === 'calibrating';
  $('calib').hidden = !calibrating;
  if (calibrating) $('calibRing').style.strokeDashoffset = (326.7 * (1 - out.calibProgress)).toFixed(1);

  renderAlarm(out);

  const th = out.th;
  const cfg = monitor.cfg;
  if (th) {
    $('gEye').innerHTML = `${out.closedDur.toFixed(1)}<small> s / ${cfg.eyeSec.toFixed(1)} s</small>`;
    setBar($('gEyeBar'), out.closedDur / cfg.eyeSec);
    if (out.perclosReady) {
      $('gPerclos').innerHTML = `${(out.perclos * 100).toFixed(0)}<small> % / ${(th.perclos * 100).toFixed(0)} %</small>`;
    } else {
      $('gPerclos').innerHTML = `${(out.perclos * 100).toFixed(0)}<small> % · đang thu</small>`;
    }
    setBar($('gPerclosBar'), out.perclos / th.perclos);
    $('gYawn').innerHTML = `${out.yawns}<small> / ${cfg.yawnCount}</small>`;
    setBar($('gYawnBar'), out.yawns / cfg.yawnCount);
    $('gHead').textContent = `${out.dy.toFixed(0)}° · ${out.dp.toFixed(0)}°`;
    setBar($('gHeadBar'), Math.max(Math.abs(out.dy) / th.yawDeg, Math.abs(out.dp) / th.pitchDeg), 1, 0.7);
    $('rEarThr').textContent = th.earThr.toFixed(3);
    $('rMarThr').textContent = th.marThr.toFixed(3);
  }
  const f = out.raw || {};
  if (f.face) {
    $('rEar').textContent = f.ear.toFixed(3);
    $('rMar').textContent = f.mar.toFixed(3);
    $('rBlink').textContent = f.blink.toFixed(2);
    $('rJaw').textContent = f.jaw.toFixed(2);
    $('rPose').textContent = `${f.yaw.toFixed(1)}° / ${f.pitch.toFixed(1)}°`;
  }
  const b = out.base;
  $('rBase').textContent = b.calibrated ? `EAR ${b.ear.toFixed(3)} · MAR ${b.mar.toFixed(3)}` : 'mặc định';

  // So sánh trực tiếp 3 phương pháp
  for (const row of document.querySelectorAll('.cmp-row')) {
    const m = row.dataset.m;
    row.classList.toggle('active', m === settings.mode);
    const s = out.scores?.[m];
    const eyeT = row.querySelector('[data-k="eye"]'), mouthT = row.querySelector('[data-k="mouth"]');
    if (!s) { eyeT.textContent = '—'; mouthT.textContent = '—'; eyeT.className = mouthT.className = 'tag'; continue; }
    if (m === 'cnn') {
      eyeT.textContent = '—'; eyeT.className = 'tag';
      if (!s.ready) { mouthT.textContent = cnn.ready ? 'chờ…' : '—'; mouthT.className = 'tag'; continue; }
      mouthT.textContent = `${s.mouth > 0.5 ? 'Há' : 'Ngậm'} ${Math.round(s.mouth * 100)}%`;
      mouthT.className = 'tag' + (s.mouth > 0.5 ? ' on' : '');
      continue;
    }
    eyeT.textContent = `${s.eye > 0.5 ? 'Nhắm' : 'Mở'} ${Math.round(s.eye * 100)}%`;
    mouthT.textContent = `${s.mouth > 0.5 ? 'Há' : 'Ngậm'} ${Math.round(s.mouth * 100)}%`;
    eyeT.className = 'tag' + (s.eye > 0.5 ? ' on' : '');
    mouthT.className = 'tag' + (s.mouth > 0.5 ? ' on' : '');
  }
}

// ---------- Mô hình CNN (ONNX) ----------
let cnnIndex = null, cnnLoading = false;
async function initCnn() {
  try {
    cnnIndex = await listModels();
    const ids = cnnIndex.models.map((m) => m.id);
    renderCnnSeg();
    await switchCnn(ids.includes(settings.cnnModel) ? settings.cnnModel : cnnIndex.default);
  } catch (e) {
    console.error(e);
    $('cnnNote').textContent = 'Không tải được mô hình CNN: ' + (e.message || e) + '. Các chế độ khác vẫn chạy.';
    $('segCnn').innerHTML = '';
  }
}
function renderCnnSeg() {
  const seg = $('segCnn');
  seg.textContent = '';
  for (const m of cnnIndex?.models || []) {
    const b = document.createElement('button');
    b.type = 'button'; b.setAttribute('role', 'radio'); b.dataset.v = m.id;
    b.textContent = `${m.label} · ${m.encoderMB >= 10 ? m.encoderMB.toFixed(0) : m.encoderMB.toFixed(1)} MB`;
    b.setAttribute('aria-checked', String(m.id === settings.cnnModel));
    b.disabled = cnnLoading;
    b.addEventListener('click', () => { if (m.id !== settings.cnnModel || !cnn.ready) switchCnn(m.id); });
    seg.append(b);
  }
}
async function switchCnn(id) {
  const info = cnnIndex.models.find((m) => m.id === id);
  cnnLoading = true; settings.cnnModel = id; saveSettings(); renderCnnSeg();
  $('cnnNote').textContent = `Đang tải ${info?.label || id} (${info?.encoderMB ?? '?'} MB)…`;
  $('chipCnn').textContent = 'CNN …';
  try {
    const meta = await cnn.load(id);
    $('cmpCnnName').textContent = `CNN (${meta.label})`;
    $('cnnNote').textContent = `${meta.label} sẵn sàng. Chạy ${meta.fps} ảnh/giây, mỗi lần nhìn ${meta.window} ảnh (${(meta.window / meta.fps).toFixed(1)} s).`;
    perf.resetCnn();
    // Đặc trưng mốc của CNN lấy trong lúc hiệu chỉnh: đổi mô hình giữa chừng thì phải lấy lại mốc.
    if (mode === 'camera' && running) { monitor.startCalibration(performance.now()); alarm.stop(); }
    else if (mode === 'analyze' && ana) analyze();
  } catch (e) {
    console.error(e);
    $('cnnNote').textContent = 'Không tải được mô hình CNN: ' + (e.message || e);
  } finally {
    cnnLoading = false; renderCnnSeg();
  }
}

// ---------- Đo hiệu năng (FPS, độ trễ) cho báo cáo ----------
const PERF_KEY = 'dg-perf';
const pct = (a, q) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };
const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const r1 = (v) => (v == null ? null : +v.toFixed(1));
const perf = {
  sess: null,
  start(kind) { this.sess = { kind, startedAt: new Date().toISOString(), t0: performance.now(), tLast: null, frames: 0, lm: [] }; this.resetCnn(); },
  resetCnn() { cnn.stats = { enc: [], head: [] }; },
  frame(ms, t) {
    const s = this.sess; if (!s) return;
    s.frames++; s.tLast = t; s.lm.push(ms);
    if (s.lm.length > 5000) s.lm.splice(0, s.lm.length - 5000);
  },
  summary() {
    const s = this.sess;
    if (!s || !s.tLast) return null;
    const sec = (s.tLast - s.t0) / 1000;
    return {
      at: s.startedAt, seconds: r1(sec), frames: s.frames, fps: r1(s.frames / Math.max(sec, 0.001)),
      landmarkMs: { mean: r1(avg(s.lm)), p50: r1(pct(s.lm, 0.5)), p95: r1(pct(s.lm, 0.95)), backend },
      cnn: cnn.ready ? {
        model: cnn.meta.id, label: cnn.meta.label, encoderMB: cnn.meta.encoderMB, threads: cnn.ort?.env.wasm.numThreads,
        encoderMs: { mean: r1(avg(cnn.stats.enc)), p50: r1(pct(cnn.stats.enc, 0.5)), p95: r1(pct(cnn.stats.enc, 0.95)), n: cnn.stats.enc.length },
        headMs: { mean: r1(avg(cnn.stats.head)), p95: r1(pct(cnn.stats.head, 0.95)) },
      } : null,
      mode: settings.mode, sensitivity: settings.sensitivity,
      device: { ua: navigator.userAgent, cores: navigator.hardwareConcurrency || null, memoryGB: navigator.deviceMemory || null,
        screen: `${screen.width}x${screen.height}@${window.devicePixelRatio || 1}`, video: `${video.videoWidth}x${video.videoHeight}` },
    };
  },
  save() {
    const x = this.summary();
    if (!x || x.seconds < 5) return;
    const all = store.get(PERF_KEY, []);
    all.unshift(x); if (all.length > 50) all.length = 50;
    store.set(PERF_KEY, all);
  },
};
function renderPerf() {
  if (!$('perf').open) return;
  const x = perf.summary();
  const rows = [];
  const add = (k, v) => rows.push(`<dt>${k}</dt><dd>${v ?? '—'}</dd>`);
  if (x) {
    add('Thời gian đo', `${x.seconds} s · ${x.frames} khung`);
    add('FPS xử lý', x.fps);
    add(`Landmark (${x.landmarkMs.backend})`, `TB ${x.landmarkMs.mean} · p95 ${x.landmarkMs.p95} ms`);
    if (x.cnn) {
      add(`CNN ${x.cnn.label} encoder`, `TB ${x.cnn.encoderMs.mean} · p95 ${x.cnn.encoderMs.p95} ms`);
      add('CNN head (1,6 s)', `TB ${x.cnn.headMs.mean} ms`);
      add('Luồng WASM', x.cnn.threads);
    }
    add('Video', x.device.video);
  } else add('Chưa đo', 'Mở camera để đo');
  add('Lõi CPU / RAM', `${navigator.hardwareConcurrency || '?'} / ${navigator.deviceMemory ? navigator.deviceMemory + ' GB' : '?'}`);
  add('Phiên đã lưu', store.get(PERF_KEY, []).length);
  $('perfGrid').innerHTML = rows.join('');
}
$('perf').addEventListener('toggle', renderPerf);
$('btnPerfReset').addEventListener('click', () => { if (mode === 'camera') { perf.save(); perf.start('camera'); } renderPerf(); });
$('btnPerfExport').addEventListener('click', () => {
  const data = { current: perf.summary(), saved: store.get(PERF_KEY, []) };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `driveguard-hieu-nang-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.json`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// ---------- Sự kiện + lịch sử ----------
let history = store.get(HISTORY_KEY, []);
function handleEvents(events, now) {
  const vid = mode === 'analyze';
  for (const e of events) {
    if (e.type === 'enter') {
      if (vid) {
        if (ALARM_STATES.has(e.state)) alarm.burst(e.state);
        if (ALARM_STATES.has(e.state) || e.state === 'fatigue') ana.events.push({ t: +(now / 1000).toFixed(2), state: e.state, reason: e.reason });
        continue;
      }
      if (ALARM_STATES.has(e.state)) alarm.start(e.state);
      else alarm.stop();
      if (e.state === 'fatigue') alarm.chime();
      if (ALARM_STATES.has(e.state) || e.state === 'fatigue') addHistory({ state: e.state, reason: e.reason });
    } else if (e.type === 'exit') {
      const list = vid ? ana.events : history;
      const last = vid ? [...list].reverse().find((h) => h.state === e.state && h.dur == null) : list.find((h) => h.state === e.state && h.dur == null);
      if (last) { last.dur = +e.dur.toFixed(1); if (!vid) saveHistory(); }
    } else if (e.type === 'yawn') {
      if (vid) { ana.events.push({ t: +(now / 1000).toFixed(2), state: 'yawn', reason: `lần ${monitor.yawns.length} trong 5 phút`, dur: 0 }); continue; }
      if (monitor.state !== 'fatigue' && !ALARM_STATES.has(monitor.state)) alarm.chime();
      addHistory({ state: 'yawn', reason: `Ngáp (${monitor.yawns.length} lần / 5 phút)`, dur: 0 });
    }
  }
}
const H_LABEL = { drowsy: 'Buồn ngủ', distracted: 'Mất tập trung', fatigue: 'Mệt mỏi', yawn: 'Ngáp', nosignal: 'Mất tín hiệu camera' };
function addHistory(item) {
  history.unshift({ at: new Date().toISOString(), mode: settings.mode, ...item });
  if (history.length > 200) history.length = 200;
  saveHistory();
}
function saveHistory() { store.set(HISTORY_KEY, history); renderHistory(); }
function renderHistory() {
  const ol = $('historyList');
  ol.textContent = '';
  for (const h of history.slice(0, 60)) {
    const li = document.createElement('li');
    li.dataset.s = h.state;
    const t = new Date(h.at);
    const time = document.createElement('span'); time.className = 'h-time mono';
    time.textContent = t.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const what = document.createElement('span'); what.className = 'h-what';
    const b = document.createElement('b'); b.textContent = H_LABEL[h.state] || h.state;
    const r = document.createElement('span'); r.textContent = (h.reason ? ' · ' + h.reason : '') + (h.acked ? ' · đã bấm tắt' : '');
    what.append(b, r);
    const dur = document.createElement('span'); dur.className = 'h-dur mono';
    dur.textContent = h.state === 'yawn' || h.state === 'nosignal' ? '' : (h.dur != null ? `${h.dur} s` : 'đang diễn ra');
    li.append(time, what, dur);
    ol.append(li);
  }
  $('historyEmpty').hidden = history.length > 0;
}

// ---------- Màn hình luôn sáng ----------
async function requestWakeLock() {
  try { if ('wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen'); } catch { /* không hỗ trợ */ }
}
function releaseWakeLock() { try { wakeLock?.release(); } catch { /* */ } wakeLock = null; }
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState !== 'visible' || !running) return;
  requestWakeLock();
  // Quay lại app sau khi chuyển ứng dụng: một số máy tạm dừng camera
  if (mode === 'camera' && video.paused) video.play().catch(() => {});
  lastAdvance = performance.now();
});

// ---------- Điều khiển ----------
function bindSeg(id, key, onChange) {
  const seg = $(id);
  const sync = () => seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.v === settings[key])));
  seg.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b || b.disabled) return;
    settings[key] = b.dataset.v; saveSettings(); sync(); onChange?.(b.dataset.v);
  });
  sync();
}
bindSeg('segMode', 'mode', (v) => { monitor.setConfig({ mode: v }); series.length = 0; });
bindSeg('segSens', 'sensitivity', (v) => monitor.setConfig({ sensitivity: v }));

const eyeSec = $('eyeSec'), volume = $('volume');
eyeSec.value = settings.eyeSec; volume.value = settings.volume;
const syncRanges = () => {
  $('eyeSecVal').textContent = `${(+settings.eyeSec).toFixed(1)} s`;
  $('volumeVal').textContent = `${Math.round(settings.volume * 100)}%`;
};
eyeSec.addEventListener('input', () => { settings.eyeSec = +eyeSec.value; monitor.setConfig({ eyeSec: settings.eyeSec }); syncRanges(); saveSettings(); });
volume.addEventListener('input', () => { settings.volume = +volume.value; syncRanges(); saveSettings(); });
syncRanges();

$('optVibrate').checked = settings.vibrate;
$('optMesh').checked = settings.mesh;
$('optVibrate').addEventListener('change', (e) => { settings.vibrate = e.target.checked; saveSettings(); });
$('optMesh').addEventListener('change', (e) => { settings.mesh = e.target.checked; saveSettings(); });

const syncMute = () => {
  for (const id of ['btnMute', 'btnDriveMute']) {
    $(id).setAttribute('aria-pressed', String(settings.muted));
    $(id).textContent = settings.muted ? 'Tiếng: tắt' : 'Tiếng: bật';
  }
};
const toggleMute = () => { settings.muted = !settings.muted; saveSettings(); syncMute(); alarm.ensure(); };
$('btnMute').addEventListener('click', toggleMute);
$('btnDriveMute').addEventListener('click', toggleMute);
$('btnDetail').addEventListener('click', () => setView('detail'));
$('btnDrive').addEventListener('click', () => setView('drive'));
$('btnDriveStop').addEventListener('click', stopAll);
syncMute();

$('btnStart').addEventListener('click', startCamera);
for (const id of ['fileInput', 'fileInput2']) {
  $(id).addEventListener('change', (e) => { const f = e.target.files[0]; if (f && landmarker) startFile(f); e.target.value = ''; });
}
$('btnPause').addEventListener('click', () => {
  alarm.ensure();
  if (mode === 'analyze' && ana) {
    ana.paused = !ana.paused;
    if (ana.paused) alarm.stop();
    $('btnPause').textContent = ana.paused ? 'Tiếp tục' : 'Tạm dừng';
    renderProgress();
  } else if (mode === 'review') {
    if (video.paused) {
      if (video.ended || video.currentTime >= ana.duration - 0.05) video.currentTime = 0;
      video.play().then(() => { $('btnPause').textContent = 'Dừng phát'; lastVideoTime = -1; rafId = requestAnimationFrame(reviewLoop); });
    } else { video.pause(); $('btnPause').textContent = 'Phát lại video'; }
  }
});
$('timeline').addEventListener('click', (e) => {
  if (mode !== 'review' || !ana) return;
  const r = e.currentTarget.getBoundingClientRect();
  seekReview(((e.clientX - r.left) / r.width) * ana.duration);
});
$('btnReanalyze').addEventListener('click', () => { if (ana) { video.pause(); analyze(); } });
$('btnExportReport').addEventListener('click', () => {
  if (!ana?.done) return;
  const data = { summary: summary(), timeline: ana.timeline.map((x) => ({ t: +x.t.toFixed(2), state: x.state, focused: !ALARM_STATES.has(x.state) })), settings: { ...monitor.cfg }, base: monitor.base, events: ana.events };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `driveguard-bao-cao-${ana.name.replace(/\.[^.]+$/, '')}.json`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
window.addEventListener('resize', () => drawTimeline());
$('btnStop').addEventListener('click', stopAll);
$('btnCalib').addEventListener('click', () => { if (running) { monitor.startCalibration(performance.now()); cnn.recalibrate(); alarm.stop(); } });
$('btnTest').addEventListener('click', () => {
  alarm.ensure();
  alarm.burst('drowsy');
});
$('btnExport').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(history, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `driveguard-lich-su-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$('btnClear').addEventListener('click', () => { $('confirmClear').hidden = false; });
$('btnClearNo').addEventListener('click', () => { $('confirmClear').hidden = true; });
$('btnClearYes').addEventListener('click', () => { history = []; saveHistory(); $('confirmClear').hidden = true; });

renderHistory();
renderState({ state: 'idle', reason: 'Bấm Bắt đầu giám sát để mở camera' });
loadModel();

if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('./sw.js').catch((e) => console.warn('SW', e));
}

// Dùng khi kiểm thử
window.__dg = { get ana() { return ana; }, get mode() { return mode; }, monitor, cnn, perf, get out() { return lastOut; }, get fps() { return fps; }, get backend() { return backend; } };
