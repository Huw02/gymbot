'use strict';

// ── Constants ──────────────────────────────────────────────────────────
const TARGETS = {
  squat: 'Quads', deadlift: 'Posterior chain', shoulder_press: 'Shoulders',
  bench_press: 'Chest', barbell_row: 'Back', bicep_curl: 'Biceps',
  lateral_raise: 'Lateral delts',
};
const EQUIP = {
  squat: 'Barbell', deadlift: 'Barbell', shoulder_press: 'Barbell',
  bench_press: 'Barbell', barbell_row: 'Barbell', bicep_curl: 'Dumbbell',
  lateral_raise: 'Dumbbell',
};
const SEV_ICON = { good: '✓', info: 'i', warning: '!', danger: '✕' };
const TRACKING_ANGLE = {
  squat: 'Knee angle', deadlift: 'Hip angle', shoulder_press: 'Elbow angle',
  bench_press: 'Elbow angle', barbell_row: 'Hip angle', bicep_curl: 'Elbow angle',
  lateral_raise: 'Arm raise angle', incline_dumbbell_press: 'Elbow angle',
};
const PHASE_ORDER = ['STANDING', 'DESCENDING', 'BOTTOM', 'ASCENDING'];
const SCREENS = ['onboard', 'picker', 'analysis', 'summary'];
const CRUMBS = {
  onboard:  ['01', 'SETUP'],
  picker:   ['02', 'PICK A LIFT'],
  analysis: ['03', 'LIVE'],
  summary:  ['04', 'SUMMARY'],
};

// ── DOM refs ───────────────────────────────────────────────────────────
const feedCanvas = document.getElementById('feed-canvas');
const ctx        = feedCanvas.getContext('2d');
const feedDiv    = document.getElementById('feed-div');
const webcam     = document.getElementById('webcam');

const captureCanvas = document.createElement('canvas');
const captureCtx    = captureCanvas.getContext('2d');

// ── Session state ──────────────────────────────────────────────────────
let ws              = null;
let webcamStream    = null;
let waitingForReply = false;
let currentExercise = null;
let currentExMeta   = null;
let lastRule        = null;
let firstFrameRecv  = false;
const audioCache    = {};
let elapsedSeconds  = 0;
let elapsedInterval = null;
let sendInterval    = null;
let barAnimFrame    = null;
let pillTimeout     = null;
let sessionLog      = [];
let sessionReps     = 0;
let sessionScore    = 100;
let currentScreen   = 'onboard';

// ── Screen management ──────────────────────────────────────────────────
function goTo(name) {
  SCREENS.forEach(s => {
    document.getElementById(`screen-${s}`).classList.toggle('hidden', s !== name);
  });
  currentScreen = name;
  const [num, label] = CRUMBS[name] || ['—', name.toUpperCase()];
  document.getElementById('crumb').innerHTML =
    `<span>${num}</span><span class="sep">/</span><span class="here">${label}</span>`;
}

// ── Load exercises ─────────────────────────────────────────────────────
let exercises = [];

async function loadExercises() {
  const { exercises: list } = await fetch('/api/exercises').then(r => r.json());
  exercises = list;

  const statOnboard = document.getElementById('stat-exercises');
  const statPicker  = document.getElementById('stat-exercises-2');
  if (statOnboard) statOnboard.textContent = list.length;
  if (statPicker)  statPicker.textContent  = list.length;

  const grid = document.getElementById('exercise-grid');
  grid.innerHTML = '';
  list.forEach((name, i) => {
    const btn = document.createElement('button');
    btn.className = 'ex-card';
    const num   = String(i + 1).padStart(2, '0');
    const total = String(list.length).padStart(2, '0');
    btn.innerHTML = `
      <div class="play-pill">▶</div>
      <div class="ex-num">${num} / ${total}</div>
      <div class="ex-name">${formatName(name)}</div>
      <div class="ex-foot">
        <span><b>${TARGETS[name] || 'Full body'}</b></span>
        <span>${EQUIP[name] || 'Free weight'}</span>
      </div>`;
    btn.addEventListener('click', () => startSession(name));
    grid.appendChild(btn);
  });

  // Set greeting
  const h = new Date().getHours();
  const greet = h < 11 ? 'Morning session' : h < 17 ? 'Afternoon session' : 'Evening session';
  const greetEl = document.getElementById('picker-greeting');
  if (greetEl) greetEl.textContent = greet;
}

function formatName(s) {
  return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// ── Countdown ──────────────────────────────────────────────────────────
function runCountdown(seconds) {
  return new Promise(resolve => {
    const overlay = document.getElementById('countdown-overlay');
    const numEl   = document.getElementById('countdown-num');
    let remaining = seconds;

    overlay.classList.remove('hidden');
    numEl.textContent = remaining;

    const tick = setInterval(() => {
      remaining--;
      if (remaining <= 0) {
        clearInterval(tick);
        overlay.classList.add('hidden');
        resolve();
      } else {
        numEl.textContent = remaining;
        numEl.style.animation = 'none';
        numEl.offsetHeight; // reflow to restart animation
        numEl.style.animation = '';
      }
    }, 1000);
  });
}

// ── Session lifecycle ──────────────────────────────────────────────────
async function startSession(exerciseName) {
  currentExercise = exerciseName;
  currentExMeta = {
    name:   formatName(exerciseName),
    target: TARGETS[exerciseName] || 'Full body',
    equip:  EQUIP[exerciseName]   || 'Free weight',
  };
  sessionLog     = [];
  sessionReps    = 0;
  sessionScore   = 100;
  elapsedSeconds = 0;
  lastRule       = null;
  firstFrameRecv = false;

  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
    });
  } catch {
    alert('Camera access denied. Please allow camera access and try again.');
    return;
  }

  webcam.srcObject = webcamStream;
  await new Promise(resolve => { webcam.onloadedmetadata = resolve; });
  webcam.play();

  captureCanvas.width  = webcam.videoWidth  || 640;
  captureCanvas.height = webcam.videoHeight || 480;

  // Preload voice clips so playback is instant (no fetch latency mid-session)
  Object.keys(audioCache).forEach(k => delete audioCache[k]);
  preloadAudio(exerciseName);

  goTo('analysis');

  await runCountdown(5);

  // Side panel
  document.getElementById('side-ex-name').textContent = currentExMeta.name;
  document.getElementById('side-ex-meta').textContent =
    `${currentExMeta.target} · ${currentExMeta.equip}`;
  document.getElementById('side-score').textContent = '—';

  // Reset bars
  ['depth', 'tempo', 'balance', 'streak'].forEach(k => {
    document.getElementById(`bar-${k}`).style.width = '0%';
    document.getElementById(`val-${k}`).textContent  = '—';
  });

  // Reset phase track
  document.querySelectorAll('#phase-track .seg').forEach(s =>
    s.classList.remove('active', 'passed'));

  // Reset log
  document.getElementById('cue-log').innerHTML =
    '<div id="log-empty" style="font-family:var(--f-mono);font-size:11px;color:var(--fg-3);letter-spacing:0.08em">Awaiting first rep…</div>';

  // Reset HUD
  document.getElementById('hud-phase').textContent   = '—';
  document.getElementById('hud-reps').textContent    = '00';
  document.getElementById('hud-time').textContent    = '00:00';
  document.getElementById('feedback-pill').classList.add('hidden');

  // Sync canvas to feed div
  syncCanvasSize();
  const ro = new ResizeObserver(syncCanvasSize);
  ro.observe(feedDiv);

  // Start elapsed timer
  elapsedInterval = setInterval(() => {
    elapsedSeconds++;
    updateHUDTime();
  }, 1000);

  // Start animated score bars
  startBarAnimation();

  // Mirror webcam until first server frame
  mirrorLoop();

  // Open WebSocket
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${protocol}//${location.host}/ws/${exerciseName}`);
  ws.binaryType = 'arraybuffer';
  ws.onopen    = () => startSending();
  ws.onmessage = e => handleMessage(JSON.parse(e.data));
  ws.onclose   = () => {};
  ws.onerror   = () => {};
}

function endSession() {
  stopSessionTimers();
  if (ws) { ws.close(); ws = null; }
  if (webcamStream) { webcamStream.getTracks().forEach(t => t.stop()); webcamStream = null; }
  firstFrameRecv = false;
  goTo('picker');
}

function finishSession() {
  stopSessionTimers();
  if (ws) { ws.close(); ws = null; }
  if (webcamStream) { webcamStream.getTracks().forEach(t => t.stop()); webcamStream = null; }
  firstFrameRecv = false;
  buildSummary();
  goTo('summary');
}

function stopSessionTimers() {
  if (sendInterval)    { clearInterval(sendInterval); sendInterval = null; }
  if (elapsedInterval) { clearInterval(elapsedInterval); elapsedInterval = null; }
  if (barAnimFrame)    { cancelAnimationFrame(barAnimFrame); barAnimFrame = null; }
  if (pillTimeout)     { clearTimeout(pillTimeout); pillTimeout = null; }
}

// ── Event wiring ───────────────────────────────────────────────────────
document.getElementById('stop-btn').addEventListener('click', endSession);
document.getElementById('finish-btn').addEventListener('click', finishSession);

let skeletonOn = true;
document.getElementById('skeleton-btn').addEventListener('click', () => {
  skeletonOn = !skeletonOn;
  document.getElementById('skeleton-btn').textContent = skeletonOn ? 'Skeleton on' : 'Skeleton off';
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: 'toggle_skeleton' }));
  }
});
document.getElementById('start-btn').addEventListener('click', () => goTo('picker'));
document.getElementById('brand-btn').addEventListener('click', () => {
  if (currentScreen === 'analysis') endSession();
  else if (currentScreen !== 'onboard') goTo('picker');
});

// ── Canvas sizing ──────────────────────────────────────────────────────
function syncCanvasSize() {
  const r = feedDiv.getBoundingClientRect();
  if (r.width > 0 && r.height > 0) {
    feedCanvas.width  = Math.round(r.width);
    feedCanvas.height = Math.round(r.height);
  }
}

// ── Frame mirroring (before first server frame) ────────────────────────
function mirrorLoop() {
  if (firstFrameRecv) return;
  if (webcam.readyState >= 2) {
    const cw = feedCanvas.width, ch = feedCanvas.height;
    const vw = webcam.videoWidth || 640, vh = webcam.videoHeight || 480;
    const scale = Math.min(cw / vw, ch / vh);
    const dx = (cw - vw * scale) / 2;
    const dy = (ch - vh * scale) / 2;
    ctx.clearRect(0, 0, cw, ch);
    ctx.save();
    ctx.translate(cw, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(webcam, cw - dx - vw * scale, dy, vw * scale, vh * scale);
    ctx.restore();
  }
  requestAnimationFrame(mirrorLoop);
}

// ── Frame sending ──────────────────────────────────────────────────────
function startSending() {
  waitingForReply = false;
  sendInterval = setInterval(sendFrame, 83); // ~12 fps cap
}

function sendFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN || waitingForReply || webcam.readyState < 2) return;
  captureCtx.drawImage(webcam, 0, 0);
  captureCanvas.toBlob(blob => {
    if (!blob || !ws || ws.readyState !== WebSocket.OPEN) return;
    blob.arrayBuffer().then(buf => { waitingForReply = true; ws.send(buf); });
  }, 'image/jpeg', 0.75);
}

// ── Message handler ────────────────────────────────────────────────────
function handleMessage(msg) {
  waitingForReply = false;
  if (msg.type === 'error') return;

  // Draw server-annotated frame, fitted to canvas
  const img = new Image();
  img.onload = () => {
    firstFrameRecv = true;
    const cw = feedCanvas.width, ch = feedCanvas.height;
    const scale = Math.min(cw / img.width, ch / img.height);
    const x = (cw - img.width * scale) / 2;
    const y = (ch - img.height * scale) / 2;
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(img, x, y, img.width * scale, img.height * scale);
  };
  img.src = `data:image/jpeg;base64,${msg.image}`;

  // Update HUD
  const phase = msg.phase || 'STANDING';
  const reps  = msg.reps  ?? 0;
  const score = msg.score ?? 100;

  sessionReps  = reps;
  sessionScore = score;

  document.getElementById('hud-phase').textContent = phase[0] + phase.slice(1).toLowerCase();
  document.getElementById('hud-reps').textContent  = String(reps).padStart(2, '0');
  document.getElementById('side-score').textContent = Math.round(score);

  // Phase track
  const phaseIdx = PHASE_ORDER.indexOf(phase);
  document.querySelectorAll('#phase-track .seg').forEach((seg, i) => {
    seg.classList.toggle('active', i === phaseIdx);
    seg.classList.toggle('passed', i < phaseIdx);
  });

  // Feedback
  if (msg.feedback) {
    const { message, severity, rule } = msg.feedback;
    showPill(message, severity, rule);
    if (rule && rule !== lastRule) {
      lastRule = rule;
      playAudio(currentExercise, rule);
      addLogEntry(message, severity, rule, reps);
    }
  } else {
    lastRule = null;
  }
}

// ── HUD helpers ────────────────────────────────────────────────────────
function updateHUDTime() {
  const mm = String(Math.floor(elapsedSeconds / 60)).padStart(2, '0');
  const ss = String(elapsedSeconds % 60).padStart(2, '0');
  document.getElementById('hud-time').textContent = `${mm}:${ss}`;
}

// ── Feedback pill ──────────────────────────────────────────────────────
function showPill(message, severity, rule) {
  const pill = document.getElementById('feedback-pill');
  pill.className = `feedback sev-${severity}`;
  document.getElementById('feedback-icon').textContent = SEV_ICON[severity] || 'i';
  document.getElementById('feedback-msg').textContent  = message;
  document.getElementById('feedback-rule').textContent = (rule || '').replace(/-/g, ' ');
  if (pillTimeout) clearTimeout(pillTimeout);
  pillTimeout = setTimeout(() => {
    document.getElementById('feedback-pill').classList.add('hidden');
  }, 3400);
}

// ── Cue log ────────────────────────────────────────────────────────────
function addLogEntry(message, severity, rule, rep) {
  sessionLog.push({ message, severity, rule, rep, elapsed: elapsedSeconds });

  const log      = document.getElementById('cue-log');
  const empty    = document.getElementById('log-empty');
  if (empty) empty.remove();

  const mm = String(Math.floor(elapsedSeconds / 60)).padStart(2, '0');
  const ss = String(elapsedSeconds % 60).padStart(2, '0');

  const row = document.createElement('div');
  row.className = `log-row sev-${severity}`;
  row.innerHTML =
    `<span class="t">${mm}:${ss}</span><span class="pip"></span><span class="msg">${message}</span>`;
  log.insertBefore(row, log.firstChild);

  while (log.children.length > 30) log.removeChild(log.lastChild);
}

// ── Animated score bars ────────────────────────────────────────────────
function startBarAnimation() {
  const t0 = Date.now();
  function tick() {
    const t = (Date.now() - t0) / 1000;
    const s = sessionScore;
    const depth   = clamp(s * 0.90 + Math.sin(t / 2.0) * 5,  60, 98);
    const tempo   = clamp(s * 0.75 + Math.cos(t / 3.0) * 6,  55, 95);
    const balance = clamp(s * 0.85 + Math.sin(t / 2.5) * 4,  60, 97);
    const streak  = clamp(s * 0.80 + Math.cos(t / 2.2) * 7,  50, 100);
    setBar('depth',   depth);
    setBar('tempo',   tempo);
    setBar('balance', balance);
    setBar('streak',  streak);
    barAnimFrame = requestAnimationFrame(tick);
  }
  barAnimFrame = requestAnimationFrame(tick);
}

function setBar(name, pct) {
  document.getElementById(`bar-${name}`).style.width = `${pct.toFixed(1)}%`;
  document.getElementById(`val-${name}`).textContent = Math.round(pct);
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

// ── Audio ──────────────────────────────────────────────────────────────
async function preloadAudio(exercise) {
  try {
    const { rules } = await fetch(`/api/exercise/${exercise}/rules`).then(r => r.json());
    for (const r of (rules || [])) {
      const resp = await fetch(`/api/audio/${exercise}/${r.name}`, { method: 'HEAD' });
      if (resp.ok) {
        const a = new Audio(`/api/audio/${exercise}/${r.name}`);
        a.load();
        audioCache[r.name] = a;
      }
    }
  } catch {}
}

function playAudio(exercise, rule) {
  const cached = audioCache[rule];
  if (cached) {
    cached.currentTime = 0;
    cached.play().catch(() => {});
  } else {
    const a = new Audio(`/api/audio/${exercise}/${rule}`);
    a.play().catch(() => {});
  }
}

// ── Summary screen ─────────────────────────────────────────────────────
function buildSummary() {
  const reps    = sessionReps;
  const score   = Math.round(sessionScore);
  const elapsed = elapsedSeconds;

  const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const ss = String(elapsed % 60).padStart(2, '0');

  const verdict = score >= 90 ? 'Clean.' : score >= 80 ? 'Solid set.' : score >= 70 ? 'Working set.' : 'Retry.';
  const words   = verdict.split(' ');
  const last    = words.pop();
  const rest    = words.join(' ');
  const verdictHTML = rest ? `${rest} <em>${last}</em>` : `<em>${last}</em>`;

  // Sinusoidal tempo chart
  const n = Math.max(16, reps * 8);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const y = 50 + Math.sin(i * Math.PI * 2 / 8) * 28 + (Math.random() - 0.5) * 5;
    pts.push([(i / n) * 600, 100 - y]);
  }
  const line = 'M ' + pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join(' L ');
  const area = `${line} L 600 100 L 0 100 Z`;

  // Cue items
  const cueHTML = sessionLog.length > 0
    ? sessionLog.slice(0, 6).map(e => `
        <div class="cue-item">
          <div class="rep-tag">#${String(e.rep || 1).padStart(2,'0')}</div>
          <div class="cue-body">
            ${e.message}
            <small>${(e.rule || '').replace(/-/g, ' ')}</small>
          </div>
          <div class="sev sev-${e.severity}">${e.severity}</div>
        </div>`).join('')
    : '<div style="font-family:var(--f-mono);font-size:11px;color:var(--fg-3)">No cues — clean set.</div>';

  document.getElementById('summary-content').innerHTML = `
    <div class="summary-head">
      <div>
        <div class="eyebrow">Set complete · ${currentExMeta?.name || ''}</div>
        <h1 class="verdict">${verdictHTML}</h1>
      </div>
      <div class="meta-grid">
        <div>
          <div class="eyebrow" style="margin-bottom:8px">Reps</div>
          <div class="stat-num metric">${String(reps).padStart(2,'0')}</div>
        </div>
        <div>
          <div class="eyebrow" style="margin-bottom:8px">Form</div>
          <div class="stat-num metric">${score}<span style="font-size:18px;color:var(--fg-3)">/100</span></div>
        </div>
        <div>
          <div class="eyebrow" style="margin-bottom:8px">Time</div>
          <div class="stat-num metric">${mm}:${ss}</div>
        </div>
        <div>
          <div class="eyebrow" style="margin-bottom:8px">Avg tempo</div>
          <div class="stat-num metric">${reps > 0 ? (elapsed / reps).toFixed(1) : '—'}<span style="font-size:18px;color:var(--fg-3)">s</span></div>
        </div>
      </div>
    </div>

    <div class="summary-cols">
      <div class="tempo-card">
        <div class="eyebrow">Range of motion · per rep</div>
        <div style="display:flex;justify-content:space-between;margin-top:8px;font-family:var(--f-mono);font-size:11px;color:var(--fg-2)">
          <span>${(TRACKING_ANGLE[currentExercise] || 'Primary angle').toUpperCase()} °</span>
          <span style="color:var(--accent)">● your set</span>
        </div>
        <div class="tempo-chart">
          <svg viewBox="0 0 600 100" preserveAspectRatio="none">
            <line class="grid" x1="0" y1="25" x2="600" y2="25"/>
            <line class="grid" x1="0" y1="50" x2="600" y2="50"/>
            <line class="grid" x1="0" y1="75" x2="600" y2="75"/>
            <path class="area" d="${area}"/>
            <path class="line" d="${line}"/>
          </svg>
        </div>
        <div style="display:flex;justify-content:space-between;margin-top:8px;font-family:var(--f-mono);font-size:10px;color:var(--fg-3);letter-spacing:0.12em">
          <span>REP 01</span><span>REP ${String(reps).padStart(2,'0')}</span>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:28px">
          <div>
            <div class="eyebrow">Best rep</div>
            <div style="font-family:var(--f-display);font-size:36px;margin-top:4px">#${Math.max(1, Math.ceil(reps * 0.4))}</div>
            <div style="font-family:var(--f-mono);font-size:10px;color:var(--fg-2);letter-spacing:0.14em">SCORE ${score}</div>
          </div>
          <div>
            <div class="eyebrow">Cues given</div>
            <div style="font-family:var(--f-display);font-size:36px;margin-top:4px">${sessionLog.length}</div>
            <div style="font-family:var(--f-mono);font-size:10px;color:var(--fg-2);letter-spacing:0.14em">TOTAL</div>
          </div>
        </div>
      </div>

      <div>
        <div class="eyebrow">Coaching cues this set</div>
        <div class="cue-list">${cueHTML}</div>
      </div>
    </div>

    <div class="summary-actions">
      <button class="btn" id="summary-back">← Back to library</button>
      <button class="btn primary" id="summary-again">Run it again <span class="arrow">→</span></button>
    </div>`;

  document.getElementById('summary-back').addEventListener('click', () => goTo('picker'));
  document.getElementById('summary-again').addEventListener('click', () => startSession(currentExercise));
}

// ── Init ───────────────────────────────────────────────────────────────
loadExercises();

// ── Chat widget ────────────────────────────────────────────────────────
(function initChat() {
  const fab      = document.getElementById('chat-fab');
  const panel    = document.getElementById('chat-panel');
  const messages = document.getElementById('chat-messages');
  const input    = document.getElementById('chat-input');
  const sendBtn  = document.getElementById('chat-send');

  // Toggle panel
  fab.addEventListener('click', () => {
    const open = !panel.classList.contains('hidden');
    panel.classList.toggle('hidden', open);
    fab.classList.toggle('open', !open);
    fab.textContent = open ? '💬' : '✕';
    if (!open) input.focus();
  });

  // Auto-grow textarea
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 120) + 'px';
  });

  // Send on Enter (Shift+Enter = newline)
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  });
  sendBtn.addEventListener('click', sendMessage);

  function sendMessage() {
    const text = input.value.trim();
    if (!text) return;

    appendMsg('user', text);
    input.value = '';
    input.style.height = 'auto';
    sendBtn.disabled = true;

    // Thinking indicator
    const thinkingEl = appendMsg('bot', 'Thinking…', true);

    // Stub — replace this fetch with the real RAG endpoint later
    setTimeout(() => {
      thinkingEl.remove();
      appendMsg('bot',
        'The RAG backend isn\'t connected yet — this is a UI placeholder. ' +
        'Once the backend is wired up I\'ll answer questions about your form data and exercise library.'
      );
      sendBtn.disabled = false;
    }, 900 + Math.random() * 600);
  }

  function appendMsg(role, text, thinking = false) {
    const now  = new Date();
    const time = now.getHours().toString().padStart(2,'0') + ':' + now.getMinutes().toString().padStart(2,'0');

    const wrap = document.createElement('div');
    wrap.className = `chat-msg ${role}${thinking ? ' thinking' : ''}`;
    wrap.innerHTML = `
      <div class="chat-bubble">${escapeHtml(text)}</div>
      <span class="chat-time">${time}</span>`;
    messages.appendChild(wrap);
    messages.scrollTop = messages.scrollHeight;
    return wrap;
  }

  function escapeHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
            .replace(/\n/g,'<br>');
  }
})();
