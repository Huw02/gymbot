'use strict';

// ── State ─────────────────────────────────────────────────────────────
let selectedExercise = null;
let allExercises     = [];
// Per-rule state: { blob, audioEl, chunks, recorder }
const recState = {};

// ── Load exercises ─────────────────────────────────────────────────────
async function loadExercises() {
  const { exercises } = await fetch('/api/exercises').then(r => r.json());
  allExercises = exercises;

  const list = document.getElementById('studio-list');
  list.innerHTML = '';

  for (const name of exercises) {
    const btn = document.createElement('button');
    btn.dataset.ex = name;
    btn.innerHTML = `
      <span style="display:inline-flex;align-items:center;gap:10px">
        <span class="status-dot" id="dot-ex-${name}"></span>
        ${formatName(name)}
      </span>
      <span class="count" id="count-ex-${name}">—</span>`;
    btn.addEventListener('click', () => selectExercise(name));
    list.appendChild(btn);
  }

  // Auto-select first
  if (exercises.length) selectExercise(exercises[0]);
}

function formatName(s) {
  return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// ── Select exercise ────────────────────────────────────────────────────
async function selectExercise(name) {
  selectedExercise = name;

  // Highlight sidebar button
  document.querySelectorAll('#studio-list button').forEach(b => {
    b.classList.toggle('active', b.dataset.ex === name);
  });

  document.getElementById('studio-eyebrow').textContent = `Voice studio · ${formatName(name)}`;
  document.getElementById('cov-exname').textContent     = formatName(name);

  const res  = await fetch(`/api/exercise/${name}/rules`);
  const data = await res.json();
  const rules = data.rules || [];

  // Check which clips exist
  const exists = await Promise.all(rules.map(r => clipExists(name, r.name)));

  buildCueRows(name, rules, exists);
  updateCoverage(name, rules, exists);
  updateSidebarDot(name, rules, exists);
}

function clipExists(exercise, ruleName) {
  return fetch(`/api/audio/${exercise}/${ruleName}`, { method: 'HEAD' })
    .then(r => r.ok).catch(() => false);
}

// ── Coverage ring ──────────────────────────────────────────────────────
function updateCoverage(name, rules, exists) {
  const ready = exists.filter(Boolean).length;
  const total = rules.length;
  const pct   = total ? Math.round((ready / total) * 100) : 0;
  const circ  = 163.36;

  document.getElementById('cov-arc').setAttribute('stroke-dasharray',
    `${(pct / 100) * circ} ${circ}`);
  document.getElementById('cov-pct').textContent = `${pct}%`;
  document.getElementById('cov-stat').innerHTML  =
    `${ready}<span style="color:var(--fg-3)">/ ${total}</span>`;

  const countEl = document.getElementById(`count-ex-${name}`);
  if (countEl) countEl.textContent = `${ready}/${total}`;
}

function updateSidebarDot(name, rules, exists) {
  const dot = document.getElementById(`dot-ex-${name}`);
  if (!dot) return;
  const ready = exists.filter(Boolean).length;
  const total = rules.length;
  dot.className = 'status-dot' + (total === 0 ? '' : ready === total ? ' ready' : ready > 0 ? ' partial' : '');
}

// ── Build cue table rows ───────────────────────────────────────────────
function buildCueRows(exercise, rules, exists) {
  const container = document.getElementById('cue-rows');
  container.innerHTML = '';

  rules.forEach((rule, i) => {
    const hasClip = exists[i];
    recState[rule.name] = recState[rule.name] || { blob: null, audioEl: null, chunks: [], recorder: null };

    const row = document.createElement('div');
    row.className = `cue-row ${hasClip ? 'has-clip' : 'no-clip'}`;
    row.id = `row-${rule.name}`;
    row.innerHTML = `
      <span class="ch-rep">
        <span class="rep-id">${rule.name.replace(/-/g, ' ')}</span>
        <span class="rep-trigger">when ${rule.name} detected</span>
      </span>
      <span class="ch-text">${rule.feedback}</span>
      <span class="ch-sev"><span class="sev-pill sev-${rule.severity}">${rule.severity}</span></span>
      <span class="ch-time metric" id="dur-${rule.name}">${hasClip ? '~2.4s' : '—'}</span>
      <span class="ch-play" id="play-col-${rule.name}">
        ${hasClip
          ? `<button class="play-btn" id="play-${rule.name}" title="Preview">▶</button>`
          : `<span class="missing-tag">MISSING</span>`}
      </span>
      <span class="ch-play">
        <button class="rec-btn" id="rec-${rule.name}" title="${hasClip ? 'Re-record' : 'Record'}">⏺</button>
      </span>`;

    container.appendChild(row);

    // Wire play button
    const playBtn = document.getElementById(`play-${rule.name}`);
    if (playBtn) playBtn.addEventListener('click', () => previewClip(rule.name));

    // Wire record button
    document.getElementById(`rec-${rule.name}`)
      .addEventListener('click', () => toggleRecord(exercise, rule));
  });
}

// ── Preview ────────────────────────────────────────────────────────────
function previewClip(ruleName) {
  const s = recState[ruleName];
  // Play locally recorded blob if available, otherwise fetch from server
  if (s && s.audioEl) {
    s.audioEl.currentTime = 0;
    s.audioEl.play();
  } else {
    new Audio(`/api/audio/${selectedExercise}/${ruleName}`).play().catch(() => {});
  }
  // Visual feedback
  const btn = document.getElementById(`play-${ruleName}`);
  if (btn) {
    btn.classList.add('playing');
    setTimeout(() => btn.classList.remove('playing'), 2400);
  }
}

// ── Recording ──────────────────────────────────────────────────────────
async function toggleRecord(exercise, rule) {
  const s      = recState[rule.name];
  const recBtn = document.getElementById(`rec-${rule.name}`);
  const row    = document.getElementById(`row-${rule.name}`);

  if (s.recorder && s.recorder.state === 'recording') {
    s.recorder.stop();
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    alert('Microphone access denied.');
    return;
  }

  s.chunks   = [];
  s.recorder = new MediaRecorder(stream);

  s.recorder.ondataavailable = e => { if (e.data.size > 0) s.chunks.push(e.data); };

  s.recorder.onstop = () => {
    stream.getTracks().forEach(t => t.stop());
    s.blob   = new Blob(s.chunks, { type: 'audio/webm' });
    s.audioEl = new Audio(URL.createObjectURL(s.blob));

    recBtn.classList.remove('recording');
    row.classList.remove('recording');
    recBtn.title = 'Re-record';

    // Auto-save
    saveClip(exercise, rule.name);
  };

  s.recorder.start();
  recBtn.classList.add('recording');
  row.classList.add('recording');
  recBtn.title = 'Stop recording';
}

// ── Save to server ─────────────────────────────────────────────────────
async function saveClip(exercise, ruleName) {
  const s = recState[ruleName];
  if (!s || !s.blob) return;

  try {
    const res = await fetch(`/api/audio/${exercise}/${ruleName}`, {
      method: 'POST',
      body: s.blob,
      headers: { 'Content-Type': 'audio/webm' },
    });

    if (res.ok) {
      // Update row to show play button
      const playCol = document.getElementById(`play-col-${ruleName}`);
      if (playCol) {
        playCol.innerHTML = `<button class="play-btn" id="play-${ruleName}" title="Preview">▶</button>`;
        document.getElementById(`play-${ruleName}`)
          .addEventListener('click', () => previewClip(ruleName));
      }

      document.getElementById(`row-${ruleName}`)?.classList.replace('no-clip', 'has-clip');
      document.getElementById(`dur-${ruleName}`).textContent = '~2.4s';

      // Refresh coverage
      const res2  = await fetch(`/api/exercise/${exercise}/rules`);
      const data  = await res2.json();
      const rules = data.rules || [];
      const ex    = await Promise.all(rules.map(r => clipExists(exercise, r.name)));
      updateCoverage(exercise, rules, ex);
      updateSidebarDot(exercise, rules, ex);
    }
  } catch { /* ignore */ }
}

// ── Delete clip ────────────────────────────────────────────────────────
async function deleteClip(exercise, ruleName) {
  if (!confirm(`Delete voice clip for "${ruleName}"?`)) return;
  await fetch(`/api/audio/${exercise}/${ruleName}`, { method: 'DELETE' });

  const playCol = document.getElementById(`play-col-${ruleName}`);
  if (playCol) playCol.innerHTML = `<span class="missing-tag">MISSING</span>`;
  document.getElementById(`row-${ruleName}`)?.classList.replace('has-clip', 'no-clip');
  document.getElementById(`dur-${ruleName}`).textContent = '—';

  const res2  = await fetch(`/api/exercise/${exercise}/rules`);
  const data  = await res2.json();
  const rules = data.rules || [];
  const ex    = await Promise.all(rules.map(r => clipExists(exercise, r.name)));
  updateCoverage(exercise, rules, ex);
  updateSidebarDot(exercise, rules, ex);
}

// ── Export (stub) ──────────────────────────────────────────────────────
document.getElementById('export-btn').addEventListener('click', () => {
  alert('Export: zip the /audio/ directory from your server to share voice packs.');
});

// ── Init ───────────────────────────────────────────────────────────────
loadExercises();
