// SYNQ Neural Lab dashboard. Plain JS + canvas (+ three.js for the 3D stage), no build step.
// Every neural number drawn here comes from the server's simulation.

const $ = (s) => document.querySelector(s);
const S = { meta: null, video: null, events: [], result: null, view: 'B', group: 'integrators', maps: {}, stage: null, brain: null, lastBin: null };
const CONDS = ['A', 'B', 'C', 'D', 'S'];
// plain-language names; the letters stay for exports and the methods
const COND = {
  A: { name: 'No band', what: 'Movie or song only. The baseline everything is compared with.' },
  B: { name: 'Band in sync', what: 'Scene + band reacting at the right moments.' },
  C: { name: 'Band out of sync', what: 'Scene + exactly the same band signal, shifted to the wrong moments.' },
  D: { name: 'Band too strong', what: 'Scene + band turned up, with a constant background buzz.' },
  S: { name: 'Band only', what: 'Band signal without the movie or song. Needed to test whether the two add up.' },
};
// conditions: 3 validated hues (dataviz dark palette, all-pairs CVD-safe) for the band settings, two greys for the
// baselines; line dashes and letters stay as a second cue
const CS = {
  A: { c: '#8c8c8c', dash: [5, 4], w: 1.6 },
  B: { c: '#3987e5', dash: [], w: 2.6 },
  C: { c: '#d95926', dash: [1.5, 3.5], w: 2 },
  D: { c: '#199e70', dash: [10, 3, 2, 3], w: 1.8 },
  S: { c: '#d0d0d0', dash: [], w: 1.4 },
};
const BARFILL = { A: '#6e6e6e', B: '#3987e5', C: '#d95926', D: '#199e70', S: '#c8c8c8' };
const GROUP_NAMES = {
  'in:visual_on': 'Eye input · ON (Mi1, Tm3)', 'in:visual_off': 'Eye input · OFF (Tm1, Tm2)', 'in:auditory': 'Ear input (Johnston’s organ)',
  'in:touch': 'Touch input (band)', 'in:warm': 'Hot-sensing input (band)', 'in:cold': 'Cold-sensing input (band)',
  '2nd:visual': 'Vision, next step', '2nd:auditory': 'Hearing, next step', '2nd:touch': 'Touch, next step', '2nd:thermo': 'Temperature, next step',
  'integrators': 'Scene + band integrators', 'class:central': 'Central brain', 'class:visual_projection': 'Visual projection',
  'class:descending': 'Descending (brain → body)', 'class:motor': 'Motor neurons',
};
const gname = (g) => GROUP_NAMES[g] || g;
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? '—' : (+x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ---------------------------------------------------------------- canvas helpers
function setup(cv) {
  const dpr = window.devicePixelRatio || 1;
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute('height');
  const w = cv.clientWidth, h = +cv.dataset.h;
  cv.style.height = h + 'px';
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
  return { ctx, w, h };
}
function axes(ctx, x0, y0, x1, y1, ymax, unit, xmin, xmax) {
  ctx.strokeStyle = css('--grid'); ctx.fillStyle = css('--muted'); ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = Math.round(y1 - (y1 - y0) * i / 3) + 0.5;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(fmt(ymax * i / 3, ymax * i / 3 >= 10 ? 0 : 1), x0 - 6, y + 3);
  }
  if (unit) { ctx.textAlign = 'left'; ctx.fillText(unit, x0 + 2, y0 - 5); }
  if (xmax !== undefined) {
    ctx.textAlign = 'center';
    const step = niceStep((xmax - xmin) / 6);
    for (let t = Math.ceil(xmin / step) * step; t <= xmax + 1e-9; t += step) ctx.fillText(fmt(t, step < 1 ? 1 : 0) + 's', x0 + (t - xmin) / (xmax - xmin) * (x1 - x0), y1 + 15);
  }
}
function niceStep(x) { const p = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= x) || p * 10; }
function niceMax(x) { if (!(x > 0)) return 1; const p = 10 ** Math.floor(Math.log10(x)); return [1, 1.5, 2, 3, 5, 7.5, 10].map((m) => m * p).find((s) => s >= x * 1.05); }
function line(ctx, xs, ys, st) {
  ctx.strokeStyle = st.c; ctx.lineWidth = st.w; ctx.lineJoin = 'round'; ctx.setLineDash(st.dash || []);
  ctx.beginPath(); xs.forEach((x, i) => (i ? ctx.lineTo(x, ys[i]) : ctx.moveTo(x, ys[i]))); ctx.stroke(); ctx.setLineDash([]);
}
const swatch = (c) => `<svg width="26" height="8" aria-hidden="true"><line x1="1" y1="4" x2="25" y2="4" stroke="${CS[c].c}" stroke-width="${CS[c].w}" stroke-dasharray="${CS[c].dash.join(' ')}"/></svg>`;
function legend(el, conds) { el.innerHTML = conds.map((c) => `<span>${swatch(c)}${COND[c].name}</span>`).join(''); }
const tip = $('#tip');
function hover(cv, fn) {
  cv.addEventListener('mousemove', (e) => {
    const r = cv.getBoundingClientRect(); const html = fn(e.clientX - r.left, e.clientY - r.top, r.width);
    if (!html) { tip.hidden = true; return; }
    tip.innerHTML = html; tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
  });
  cv.addEventListener('mouseleave', () => { tip.hidden = true; });
}
function b64(s) { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; }

// ---------------------------------------------------------------- init / videos
async function init() {
  S.meta = await api('/api/meta');
  if (S.meta.static) { // hosted demo: no server, only precomputed runs
    document.querySelectorAll('.live-only').forEach((e) => { e.hidden = true; });
    $('#demoNote').hidden = false;
  }
  $('#newType').innerHTML = Object.entries(S.meta.event_types).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('');
  $('#condSeg').innerHTML = CONDS.map((c) => `<button role="tab" data-c="${c}"><span class="k" style="color:${CS[c].c}">${c}</span>${COND[c].name}</button>`).join('');
  $('#condSeg').onclick = (e) => { const c = e.target.closest('button')?.dataset.c; if (c) setView(c); };
  $('#condCards').innerHTML = CONDS.map((c) => `<div class="cond-card"><div class="top"><span class="letter" style="border-color:${CS[c].c};color:${CS[c].c}">${c}</span><b>${COND[c].name}</b></div>
    <p>${COND[c].what}</p>${swatch(c)}</div>`).join('');
  const v = S.meta.validation;
  if (v) $('#validation').textContent = `Model check (sugar taste neurons at 100 Hz → feeding motor neuron MN9, Shiu et al. 2024): original ${v.shiu2024.mn9_hz} Hz / ${v.shiu2024.active} active neurons; stabilized ${v.stabilized.mn9_hz} Hz / ${v.stabilized.active} active. After 1 s of hot-cell input stops, the original model still produces ${v.shiu2024.spikes_after_thermo_offset.toLocaleString()} spikes (runaway) and the stabilized one ${v.stabilized.spikes_after_thermo_offset}.`;
  initStage();
  await refreshRuns();
  await refreshVideos();
  setView('B');
  loop();
}
async function initStage() {
  try {
    const m = await import('./stage.js');
    S.stage = m.createStage($('#fly3d'), $('#video'), $('#bandLabel'));
    const b = await api('/api/brain_points');
    S.brain = m.createBrain($('#brain3d'), b.points, b.extent);
    S.lastBin = null; updateBrain();
  } catch (err) {
    console.error(err); $('#stageMsg').hidden = false;
  }
}
async function refreshVideos(select) {
  const vids = await api('/api/videos');
  $('#videoSelect').innerHTML = vids.length ? vids.map((v) => `<option value="${v.id}">${esc(v.name)} (${v.duration.toFixed(1)} s)</option>`).join('') : '<option>No videos yet</option>';
  const id = select || (S.video && S.video.id) || (vids[0] && vids[0].id);
  if (id) { $('#videoSelect').value = id; await loadVideo(id); }
}
async function refreshRuns() {
  S.runs = await api('/api/results');
  $('#runSelect').innerHTML = '<option value="">Saved results…</option>' + S.runs.map((r) => `<option value="${r.job_id}">${r.created.slice(5, 16)} · ${esc(r.video_name).slice(0, 28)}</option>`).join('');
}
async function loadVideo(id) {
  S.video = await api('/api/video/' + id);
  S.events = S.video.events.map((e) => ({ ...e }));
  const v = $('#video'); v.src = '/media/' + id; $('#noVideo').hidden = true;
  $('#pLen').value = Math.min(20, Math.floor(S.video.duration));
  renderEvents();
  const mine = (S.runs || []).find((r) => r.video_id === id);
  if (!S.result || S.result.video_id !== id) { if (mine) await loadResult(mine.job_id); else clearResult(); }
  drawTimeline();
}
$('#videoSelect').onchange = (e) => loadVideo(e.target.value);
$('#runSelect').onchange = async (e) => {
  if (!e.target.value) return; const r = S.runs.find((x) => x.job_id === e.target.value);
  if (r.video_id !== S.video?.id) { $('#videoSelect').value = r.video_id; S.result = null; await loadVideo(r.video_id); }
  await loadResult(r.job_id);
};
function status(msg) { const st = $('#uploadStatus'); st.hidden = !msg; st.textContent = msg || ''; }
$('#upload').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  status(`Uploading and analysing ${f.name} (${(f.size / 1e6).toFixed(1)} MB)…`);
  try {
    const r = await api('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(f.name).replace(/%20/g, ' ') }, body: f });
    status(`${r.name}: ${r.duration.toFixed(1)} s analysed, ${r.events.length} story cues suggested. Check them in step 1.`);
    S.result = null; await refreshVideos(r.id);
  } catch (err) { status('Upload failed: ' + err.message); }
  e.target.value = '';
};
$('#urlForm').onsubmit = async (e) => {
  e.preventDefault();
  const url = $('#urlIn').value.trim(), btn = e.target.querySelector('button');
  status('Downloading and analysing the linked video… (can take a minute)'); btn.disabled = true;
  try {
    const r = await api('/api/fetch_url', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url }) });
    status(`${r.name}: ${r.duration.toFixed(1)} s analysed, ${r.events.length} story cues suggested. Check them in step 1.`);
    $('#urlIn').value = ''; S.result = null; await refreshVideos(r.id);
  } catch (err) { status('Link failed: ' + err.message); }
  btn.disabled = false;
};

// ---------------------------------------------------------------- story cues
function renderEvents() {
  const types = S.meta.event_types;
  $('#eventTable tbody').innerHTML = S.events.map((e, i) => `<tr data-i="${i}">
    <td><select data-k="type">${Object.entries(types).map(([k, v]) => `<option value="${k}" ${k === e.type ? 'selected' : ''}>${v.label}</option>`).join('')}</select></td>
    <td><input data-k="start" type="number" step="0.1" value="${e.start}"></td><td><input data-k="end" type="number" step="0.1" value="${e.end}"></td>
    <td><input data-k="intensity" type="number" step="0.1" min="0" max="2" value="${e.intensity ?? 1}"></td>
    <td class="muted small">${e.source === 'auto' ? 'suggested' : 'yours'}</td><td><button class="btn ghost" data-del="${i}" aria-label="Delete cue">×</button></td></tr>`).join('')
    || '<tr><td colspan="6" class="muted">No cues yet. Pause the movie and add one at the playhead.</td></tr>';
}
$('#eventTable').addEventListener('change', (e) => {
  const tr = e.target.closest('tr'); const k = e.target.dataset.k; if (!tr || !k) return;
  const ev = S.events[+tr.dataset.i]; ev[k] = k === 'type' ? e.target.value : +e.target.value; ev.source = 'manual'; drawTimeline();
});
$('#eventTable').addEventListener('click', (e) => { const i = e.target.dataset.del; if (i !== undefined) { S.events.splice(+i, 1); renderEvents(); drawTimeline(); } });
$('#addEvent').onclick = () => {
  const t = +$('#video').currentTime.toFixed(2), type = $('#newType').value;
  const len = { impact: 0.3, explosion: 0.8, touch: 0.3 }[type] || 3;
  const ev = { type, start: t, end: +(t + len).toFixed(2), intensity: 1, source: 'manual' };
  if (type === 'beat') ev.bpm = S.video.bpm || 120; // detected tempo, or a default for clips without a steady beat
  S.events.push(ev);
  S.events.sort((a, b) => a.start - b.start); renderEvents(); drawTimeline();
};
$('#autoEvents').onclick = async () => { const v = await api('/api/video/' + S.video.id); S.events = v.events.filter((e) => e.source === 'auto'); renderEvents(); drawTimeline(); };
$('#saveEvents').onclick = saveEvents;
async function saveEvents() { if (S.video && !S.meta.static) await api(`/api/video/${S.video.id}/events`, { method: 'POST', body: JSON.stringify(S.events) }); }

// ---------------------------------------------------------------- transport / timeline
const video = $('#video');
$('#playBtn').onclick = () => (video.paused ? video.play() : video.pause());
video.addEventListener('play', () => { $('#playBtn').textContent = '❚❚'; $('#playBtn').setAttribute('aria-label', 'Pause'); });
video.addEventListener('pause', () => { $('#playBtn').textContent = '▶'; $('#playBtn').setAttribute('aria-label', 'Play'); });

function drawTimeline() {
  const cv = $('#timeline'); const { ctx, w, h } = setup(cv);
  if (!S.video) return;
  const f = S.video.features, T = S.video.duration, X = (t) => t / T * w;
  const win = winRange();
  ctx.fillStyle = css('--surface-2'); ctx.fillRect(X(win[0]), 0, X(win[1]) - X(win[0]), h);
  // sound envelope as a centred waveform
  const a = f.audio_band, n = a.length, m = Math.max(...a) || 1, mid = 20;
  ctx.fillStyle = '#4a4a4a';
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / w))) { const v = a[i] / m * 16; ctx.fillRect(i / n * w, mid - v, Math.max(1, w / n), 2 * v + 1); }
  // story cues
  S.events.forEach((e) => {
    const x0 = X(e.start), x1 = Math.max(X(e.end), x0 + 3);
    ctx.fillStyle = '#d8d8d8'; ctx.beginPath(); ctx.roundRect(x0, 42, x1 - x0, 10, 3); ctx.fill();
    if (x1 - x0 > 46) { ctx.fillStyle = '#0a0a0a'; ctx.textAlign = 'left'; ctx.font = '9px Inter, sans-serif'; ctx.fillText(S.meta.event_types[e.type].label.split(' ')[0], x0 + 4, 50); }
  });
  const t = video.currentTime; ctx.fillStyle = '#ffffff'; ctx.fillRect(X(t) - 1, 0, 2, h);
  $('#clock').textContent = `${mmss(t)} / ${mmss(T)}`;
}
$('#timeline').addEventListener('click', (e) => { if (!S.video) return; const r = e.target.getBoundingClientRect(); video.currentTime = (e.clientX - r.left) / r.width * S.video.duration; });
hover($('#timeline'), (x, y, w) => {
  if (!S.video) return null; const t = x / w * S.video.duration;
  const ev = S.events.filter((e) => e.start <= t && t <= e.end).map((e) => S.meta.event_types[e.type].label).join(', ');
  const [a, b] = winRange();
  return `<b>${t.toFixed(1)} s</b>${ev ? ' · ' + ev : ''}${t >= a && t <= b ? '<br><span class="muted">inside the simulated window</span>' : ''}`;
});
function winRange() {
  if (S.result) return [S.result.params.t_start, S.result.params.t_start + S.result.duration];
  const a = +$('#pStart').value || 0; return [a, Math.min(S.video ? S.video.duration : 1e9, a + (+$('#pLen').value || 20))];
}
['#pStart', '#pLen'].forEach((s) => $(s).addEventListener('input', drawTimeline));
$('#pInt').oninput = (e) => { $('#pIntO').textContent = (+e.target.value).toFixed(1) + '×'; };

// ---------------------------------------------------------------- view / band
function setView(c) {
  if (S.result && !S.result.metrics[c]) return;
  S.view = c; S.lastBin = null;
  document.querySelectorAll('#condSeg button').forEach((b) => b.setAttribute('aria-selected', b.dataset.c === c));
  $('#hudCond').textContent = COND[c].name;
  $('#condExplain').textContent = COND[c].what;
  drawNeural(); if (S.result) explainRaster();
}

function bandAt(t) {
  const c = S.view;
  if (S.result) {
    const r = S.result, tr = t - r.params.t_start; if (tr < 0 || tr >= r.duration || c === 'A') return { vib: 0, temp: 0, cmd: null };
    const i = Math.min(r.band.vibration.length - 1, Math.floor(tr * 20));
    let vib = (c === 'C' ? r.band.vibration_C : r.band.vibration)[i], temp = (c === 'C' ? r.band.temperature_C : r.band.temperature)[i];
    if (c === 'D') { vib = vib * r.params.excess_gain + r.params.excess_background; temp *= r.params.excess_gain; }
    const cmds = c === 'C' ? r.commands_C : r.commands;
    return { vib, temp, cmd: cmds.filter((k) => k.t <= tr && tr < k.t + k.duration) };
  }
  if (c === 'A') return { vib: 0, temp: 0, cmd: null };
  const act = S.events.filter((e) => e.start <= t && t < e.end), ty = S.meta.event_types;
  return { vib: Math.max(0, ...act.map((e) => ty[e.type].intensity * (e.intensity ?? 1))), temp: act.reduce((s, e) => s + ty[e.type].thermal * (e.intensity ?? 1), 0), cmd: null, preview: true };
}
function drawBand(t) {
  const b = bandAt(t);
  $('#roVib').textContent = `${Math.round(b.vib * 100)}%`;
  $('#roTemp').textContent = `${b.temp > 0.005 ? '+' : b.temp < -0.005 ? '−' : '±'}${Math.abs(b.temp).toFixed(1)} °C`;
  const v = b.cmd && b.cmd.find((k) => k.stim === 'vibration');
  $('#roPattern').textContent = v ? `${v.pattern} ${v.freq_hz}Hz` : '—';
  const ev = S.events.filter((e) => e.start <= t && t <= e.end).map((e) => S.meta.event_types[e.type].label);
  $('#hudEvent').textContent = ev.length ? ev.join(' · ') : '—';
  $('#hudCondSub').textContent = S.view === 'A' ? 'band switched off' : S.view === 'S' ? 'band without the scene' : b.preview ? 'preview from cues' : '';
  if (S.stage) {
    const f = S.video?.features, i = f ? Math.min(f.n - 1, Math.floor(t * f.fps)) : 0;
    S.stage.update({ vib: Math.min(1.5, b.vib), temp: b.temp, lum: f ? f.luminance[i] : 0.3, on: S.view !== 'A' });
  }
}

// ---------------------------------------------------------------- results
function clearResult() {
  S.result = null; $('#resultBody').hidden = true; $('#noResults').hidden = false; $('#runInfo').textContent = '';
  $('#brainCount').textContent = '—'; $('#brainSub').textContent = 'run the experiment to see spikes';
  if (S.brain) S.brain.setActive([], []);
  document.querySelectorAll('#condSeg button').forEach((b) => { b.disabled = false; });
}
async function loadResult(id) {
  const r = await api(`/api/results/${id}.json`);
  S.result = r; S.maps = {}; S.lastBin = null;
  for (const c in r.brain_map) {
    if (c === 'bin_s') continue;
    const m = r.brain_map[c];
    S.maps[c] = { idx: new Uint32Array(b64(m.idx)), counts: new Uint16Array(b64(m.counts)), nb: m.n_bins };
  }
  $('#runSelect').value = id;
  $('#noResults').hidden = true; $('#resultBody').hidden = false;
  $('#groupSelect').innerHTML = Object.keys(r.group_sizes).map((g) => `<option value="${g}">${gname(g)} (${r.group_sizes[g].toLocaleString()})</option>`).join('');
  $('#groupSelect').value = S.group in r.group_sizes ? S.group : 'integrators';
  $('#dlJson').href = `/api/results/${id}.json?download`; $('#dlCsv').href = `/api/results/${id}.csv?download`;
  $('#runInfo').textContent = `Showing run ${id}: ${r.model.name} model, ${r.params.t_start}–${(r.params.t_start + r.duration).toFixed(1)} s, ${r.params.trials} repeat(s).`;
  $('#pModel').value = r.params.model;
  document.querySelectorAll('#condSeg button').forEach((b) => { b.disabled = !r.metrics[b.dataset.c]; });
  if (!r.metrics[S.view]) S.view = 'B';
  setView(S.view); drawCompare(); drawTimeline();
}
$('#groupSelect').onchange = (e) => { S.group = e.target.value; drawNeural(); drawEla(); explainRates(); explainEla(); };

$('#runBtn').onclick = async () => {
  if (!S.video) return;
  await saveEvents();
  const params = { model: $('#pModel').value, t_start: +$('#pStart').value, max_seconds: +$('#pLen').value, trials: +$('#pTrials').value,
    intensity: +$('#pInt').value, excess_gain: +$('#pEx').value, shift_s: $('#pShift').value === '' ? null : +$('#pShift').value };
  $('#runBtn').disabled = true; $('#progress').hidden = false; $('#runInfo').textContent = '';
  try {
    const job = await api('/api/run', { method: 'POST', body: JSON.stringify({ video_id: S.video.id, events: S.events, params }) });
    const t0 = Date.now();
    for (;;) {
      await new Promise((r) => setTimeout(r, 1000));
      const j = await api('/api/job/' + job.id);
      $('#progress div').style.width = (j.progress * 100) + '%';
      $('#progress span').textContent = `${Math.round(j.progress * 100)}% · ${j.msg || j.state} · ${Math.round((Date.now() - t0) / 1000)} s`;
      if (j.state === 'error') throw new Error(j.error);
      if (j.state === 'done') { await refreshRuns(); await loadResult(job.id); $('#results').scrollIntoView(); break; }
    }
  } catch (err) { $('#runInfo').textContent = 'Run failed: ' + err.message; }
  $('#runBtn').disabled = false; $('#progress').hidden = true;
};

// ---------------------------------------------------------------- neural views
function relT() { return S.result ? video.currentTime - S.result.params.t_start : 0; }
function drawNeural() { if (!S.result) return; updateBrain(); drawRates(); drawRaster(); }

function updateBrain() {
  const m = S.maps[S.view]; if (!m || !S.result) return;
  const t = relT(), bin = Math.floor(t / S.result.brain_map.bin_s);
  const key = S.view + bin; if (key === S.lastBin) return; S.lastBin = key;
  if (bin < 0 || bin >= m.nb) {
    $('#brainCount').textContent = '—'; $('#brainSub').textContent = 'playhead is outside the simulated part';
    if (S.brain) S.brain.setActive([], []); return;
  }
  const idx = [], cnt = [];
  for (let a = 0; a < m.idx.length; a++) { const c = m.counts[a * m.nb + bin]; if (c) { idx.push(m.idx[a]); cnt.push(c); } }
  $('#brainCount').textContent = idx.length.toLocaleString();
  $('#brainSub').textContent = `neurons spiking now · ${COND[S.view].name.toLowerCase()}`;
  if (S.brain) S.brain.setActive(idx, cnt);
}

function drawRates() {
  const cv = $('#rates'); const { ctx, w, h } = setup(cv); const r = S.result, g = S.group;
  const conds = CONDS.filter((c) => r.rates_50ms[c]); const series = conds.map((c) => r.rates_50ms[c][g]);
  const n = series[0].length, ymax = niceMax(Math.max(...series.flat()));
  const x0 = 40, x1 = w - 8, y0 = 16, y1 = h - 22, X = (i) => x0 + i / (n - 1) * (x1 - x0), Y = (v) => y1 - v / ymax * (y1 - y0);
  axes(ctx, x0, y0, x1, y1, ymax, 'Hz', 0, r.duration);
  // draw the viewed condition last so it sits on top
  [...conds.filter((c) => c !== S.view), S.view].forEach((c) => { const k = conds.indexOf(c); if (k >= 0) line(ctx, series[k].map((_, i) => X(i)), series[k].map(Y), CS[c]); });
  const t = relT(); if (t >= 0 && t <= r.duration) { ctx.fillStyle = css('--ink-2'); ctx.fillRect(x0 + t / r.duration * (x1 - x0) - 0.5, y0, 1, y1 - y0); }
  legend($('#ratesLegend'), conds);
  cv._map = { x0, x1, n, conds, series };
}
hover($('#rates'), (x) => {
  const m = $('#rates')._map; if (!m || x < m.x0 || x > m.x1) return null;
  const i = Math.round((x - m.x0) / (m.x1 - m.x0) * (m.n - 1));
  return `<b>${(S.result.params.t_start + i * 0.05).toFixed(2)} s</b><br>` + m.conds.map((c, k) => `${swatch(c)} ${COND[c].name}: ${fmt(m.series[k][i], 1)} Hz`).join('<br>');
});
$('#rates').addEventListener('click', (e) => { const m = $('#rates')._map; if (!m) return; const r = e.target.getBoundingClientRect(); const f = (e.clientX - r.left - m.x0) / (m.x1 - m.x0); video.currentTime = S.result.params.t_start + Math.max(0, Math.min(1, f)) * S.result.duration; });

function drawRaster() {
  const cv = $('#raster'); if (!cv.offsetParent) return;
  const { ctx, w, h } = setup(cv); const r = S.result;
  const neurons = r.raster.neurons, sp = r.raster.spikes[S.view]; if (!sp) return;
  const x0 = 170, x1 = w - 8, y0 = 4, y1 = h - 20, rowH = (y1 - y0) / neurons.length, T = r.duration * 1000;
  let prev = null; ctx.textAlign = 'right'; ctx.font = '11px Inter, sans-serif';
  neurons.forEach((nn, i) => {
    const y = y0 + i * rowH;
    if (nn.group !== prev) {
      const rows = neurons.filter((m) => m.group === nn.group).length;
      ctx.fillStyle = css('--line'); ctx.fillRect(x0, y, x1 - x0, 1); ctx.fillStyle = css('--ink-2');
      if (rows * rowH >= 10) ctx.fillText(gname(nn.group).slice(0, 28), x0 - 8, y + 10);
      prev = nn.group;
    }
  });
  ctx.fillStyle = css('--spike');
  sp.forEach((times, i) => { const y = y0 + i * rowH; for (const t of times) ctx.fillRect(x0 + t / T * (x1 - x0), y, 1, Math.max(1, rowH - 0.3)); });
  ctx.font = '11px "JetBrains Mono", monospace';
  axes(ctx, x0, y1, x1, y1, 0, '', 0, r.duration);
  const t = relT(); if (t >= 0 && t <= r.duration) { ctx.fillStyle = css('--muted'); ctx.fillRect(x0 + t / r.duration * (x1 - x0) - 0.5, y0, 1, y1 - y0); }
  cv._map = { x0, y0, rowH, neurons, sp, T };
}
document.querySelector('#raster').closest('details').addEventListener('toggle', () => drawRaster());
hover($('#raster'), (x, y) => {
  const m = $('#raster')._map; if (!m || x < m.x0) return null; const i = Math.floor((y - m.y0) / m.rowH); const nn = m.neurons[i]; if (!nn) return null;
  return `${gname(nn.group)}<br>neuron #${nn.idx} · ${m.sp[i].length} spikes (${fmt(m.sp[i].length / (m.T / 1000), 1)} Hz)`;
});

// ---------------------------------------------------------------- findings in plain language
const BAR_GROUPS = ['2nd:touch', '2nd:thermo', '2nd:auditory', 'integrators', 'class:central', 'class:descending', 'class:motor'];
function drawCompare() { drawFindings(); drawBars(); drawEla(); drawTable(); explainAll(); }

function drawFindings() {
  const r = S.result, M = r.metrics, cards = [];
  const card = (k, v, d, how) => cards.push(`<div class="finding"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div>
    <details><summary>How this is measured</summary>${how}</details></div>`);
  const sgn = (x, d = 1) => (x > 0 ? '+' : x < 0 ? '−' : '') + fmt(Math.abs(x), d);

  const se = r.sync_effect_at_movie_events?.integrators;
  if (se !== undefined && se !== null) card('Does timing matter?', `${sgn(se)} Hz`,
    se > 0.2 ? 'Yes. At story moments, neurons that combine movie and band input fired more when the band was in sync than when the identical signal came at the wrong time.'
      : se < -0.2 ? 'The out-of-sync band produced the stronger response at story moments.'
        : 'Barely. In sync and out of sync gave about the same response at story moments.',
    'Band in sync minus band out of sync (B − C), response at the annotated movie events, in integrator neurons. Both get exactly the same total stimulation.');

  const ii = r.integration?.integrators;
  if (ii) card(`${words().thing[0].toUpperCase() + words().thing.slice(1)} + band together`, `${sgn(ii.mean * 100, 0)}%`,
    ii.mean > 0.05 ? `More than the ${words().thing} and the band separately added up: the circuits amplify the combination.`
      : ii.mean < -0.05 ? `A little less than the ${words().thing} and the band separately added up: they partly share the same neurons.`
        : 'About the same as the movie and the band added up.',
    `(B − (A + S)) / (A + S) at movie events, integrator neurons. ${fmt(ii.mean, 2)} ± ${fmt(ii.sd, 2)} across repeats.`);

  const g = r.gain_per_1000_input_spikes;
  if (g) {
    const gB = g.B['2nd:touch'], gD = g.D['2nd:touch'], q = gD / gB;
    if (isFinite(q)) card('Is more band better?', `${fmt(q * 100, 0)}%`,
      q < 0.8 ? `No. Turned up ${r.params.excess_gain}×, each extra unit of band signal reached touch neurons at only ${fmt(q * 100, 0)}% of the normal efficiency. The circuit saturates.`
        : 'Stronger band signal passed through about as efficiently as normal.',
      `Output gain of 2nd-order touch neurons per 1000 band input spikes: too strong ${fmt(gD, 3)} vs in sync ${fmt(gB, 3)} Hz.`);
  }

  const a = r.adaptation_touch2;
  if (a && a.length > 1 && a[0] > 0) { const q = a[a.length - 1] / a[0];
    card('Do repeated buzzes fade?', `${fmt(q, 2)}×`,
      q < 0.8 ? 'Yes. Later buzzes drove touch neurons less than the first one.' : 'Hardly. The last buzz drove touch neurons about as strongly as the first.',
      `Response of 2nd-order touch neurons to each vibration cue in turn (Hz): ${a.map((x) => fmt(x, 1)).join(', ')}.`); }

  const L = r.latency_ms?.integrators;
  if (r.latency_ms) card('How fast does the band act?', L === null || L === undefined ? 'n/a' : `${L === 0 ? '≤10' : L} ms`,
    L === null || L === undefined ? 'No clear onset could be detected in integrator neurons.' : 'Time from a band cue until integrator neurons first changed compared with no band.',
    'First 10 ms bin where in sync differs from no band by more than 3 SD of baseline, averaged over cues.');

  if (M.A && M.B) { const d = (M.B.total_spikes.mean / M.A.total_spikes.mean - 1) * 100;
    card('Overall brain activity', `${sgn(d)}%`, `Whole-brain spikes with the band in sync compared with no band, over ${r.duration.toFixed(0)} s.`,
      CONDS.filter((c) => M[c]).map((c) => `${COND[c].name}: ${(M[c].total_spikes.mean / 1e6).toFixed(2)}M spikes`).join(' · ')); }
  $('#findings').innerHTML = cards.join('');
}

function drawBars() {
  const cv = $('#bars'); const { ctx, w, h } = setup(cv); const r = S.result, M = r.metrics, conds = CONDS.filter((c) => M[c]);
  const cols = w < 520 ? 4 : BAR_GROUPS.length, rows = Math.ceil(BAR_GROUPS.length / cols), ph = h / rows;
  const gw = w / cols, bw = Math.max(4, Math.min(16, (gw - 18) / conds.length - 3));
  const hits = [];
  BAR_GROUPS.forEach((g, gi) => {
    const px = (gi % cols) * gw, py = Math.floor(gi / cols) * ph, y0 = py + 22, y1 = py + ph - 34;
    const vals = conds.map((c) => M[c].group_rate[g]);
    const ymax = niceMax(Math.max(...vals.map((v) => v.mean + v.sd))); const Y = (v) => y1 - v / ymax * (y1 - y0);
    ctx.strokeStyle = css('--line'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(px + 6, y1 + 0.5); ctx.lineTo(px + gw - 6, y1 + 0.5); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.textAlign = 'left'; ctx.font = '10px "JetBrains Mono", monospace'; ctx.fillText(`${fmt(ymax, ymax >= 10 ? 0 : 1)} Hz`, px + 6, y0 - 8);
    const bx0 = px + (gw - conds.length * (bw + 3)) / 2;
    vals.forEach((v, ci) => {
      const x = bx0 + ci * (bw + 3), c = conds[ci];
      ctx.fillStyle = BARFILL[c]; ctx.beginPath(); ctx.roundRect(x, Y(v.mean), bw, Math.max(0, y1 - Y(v.mean)), [Math.min(3, bw / 2), Math.min(3, bw / 2), 0, 0]); ctx.fill();
      if (v.sd > 0) { ctx.strokeStyle = css('--ink-2'); ctx.beginPath(); ctx.moveTo(x + bw / 2, Y(Math.max(0, v.mean - v.sd))); ctx.lineTo(x + bw / 2, Y(v.mean + v.sd)); ctx.stroke(); }
      ctx.fillStyle = css('--muted'); ctx.textAlign = 'center'; ctx.fillText(c, x + bw / 2, y1 + 12);
      hits.push({ x, x2: x + bw + 3, y: py, y2: py + ph, g, c, v });
    });
    ctx.fillStyle = css('--ink-2'); ctx.textAlign = 'center'; ctx.font = '11px Inter, sans-serif';
    ctx.fillText(gname(g).replace(', next step', '').replace(' (brain → body)', '').replace('Scene + band ', '').slice(0, 16), px + gw / 2, y1 + 27);
  });
  cv._hits = hits;
}
hover($('#bars'), (x, y) => { const b = ($('#bars')._hits || []).find((b) => x >= b.x && x < b.x2 && y >= b.y && y < b.y2); return b && `<b>${gname(b.g)}</b><br>${COND[b.c].name}: ${fmt(b.v.mean)} ± ${fmt(b.v.sd)} Hz`; });

function drawEla() {
  if (!S.result) return;
  const cv = $('#ela'); const { ctx, w, h } = setup(cv); const r = S.result;
  const g = r.event_locked.B && r.event_locked.B[S.group] ? S.group : 'integrators';
  $('#elaName').textContent = `${gname(g)}, averaged around every story cue (0 s = cue starts).` + (g !== S.group ? ' The area chosen above is not tracked here.' : '');
  const conds = CONDS.filter((c) => r.event_locked[c] && r.event_locked[c][g] && r.event_locked[c][g].length);
  if (!conds.length) { ctx.fillStyle = css('--muted'); ctx.fillText('No story cues far enough from the window edges.', 10, 20); return; }
  const series = conds.map((c) => r.event_locked[c][g]); const n = series[0].length;
  const ymax = niceMax(Math.max(...series.flat())); const x0 = 40, x1 = w - 8, y0 = 16, y1 = h - 22;
  const X = (i) => x0 + i / (n - 1) * (x1 - x0), Y = (v) => y1 - v / ymax * (y1 - y0);
  axes(ctx, x0, y0, x1, y1, ymax, 'Hz', -0.5, 1.5);
  ctx.fillStyle = css('--line-2'); ctx.fillRect(X(10), y0, 1, y1 - y0);
  [...conds.filter((c) => c !== 'B'), 'B'].forEach((c) => { const k = conds.indexOf(c); if (k >= 0) line(ctx, series[k].map((_, i) => X(i)), series[k].map(Y), CS[c]); });
  legend($('#elaLegend'), conds);
  cv._map = { x0, x1, n, conds, series };
}
hover($('#ela'), (x) => {
  const m = $('#ela')._map; if (!m || x < m.x0 || x > m.x1) return null; const i = Math.round((x - m.x0) / (m.x1 - m.x0) * (m.n - 1));
  return `<b>${(-0.5 + i * 0.05).toFixed(2)} s</b> from cue<br>` + m.conds.map((c, k) => `${swatch(c)} ${COND[c].name}: ${fmt(m.series[k][i], 1)} Hz`).join('<br>');
});

function drawTable() {
  const r = S.result, M = r.metrics, conds = CONDS.filter((c) => M[c]);
  const head = `<tr><th>Area (neurons)</th>${conds.map((c) => `<th>${c} rate</th><th>${c} at cues</th>`).join('')}${r.latency_ms ? '<th>Latency ms</th>' : ''}${r.integration ? '<th>Integration</th>' : ''}</tr>`;
  const rows = Object.keys(r.group_sizes).map((g) => `<tr><td>${gname(g)} (${r.group_sizes[g]})</td>${conds.map((c) => {
    const a = M[c].group_rate[g], b = M[c].evoked_at_movie_events[g];
    return `<td>${fmt(a.mean)} ± ${fmt(a.sd)}</td><td>${fmt(b && b.mean)}</td>`;
  }).join('')}${r.latency_ms ? `<td>${r.latency_ms[g] ?? '—'}</td>` : ''}${r.integration ? `<td>${r.integration[g] ? fmt(r.integration[g].mean) : '—'}</td>` : ''}</tr>`).join('');
  const glob = ['total_spikes', 'active_neurons', 'mean_rate', 'synq_drive', 'movie_drive'].map((k) => `<tr><td><b>${k.replace('_', ' ')}</b></td>${conds.map((c) => `<td colspan="2">${fmt(M[c][k].mean, k === 'mean_rate' ? 3 : 0)} ± ${fmt(M[c][k].sd, k === 'mean_rate' ? 3 : 0)}</td>`).join('')}</tr>`).join('');
  $('#metricTable').innerHTML = head + glob + rows;
}

// ---------------------------------------------------------------- plain-language reading under each chart
// Every number is computed from the loaded result; the wording only picks between pre-written readings.
const avg = (a) => a.reduce((s, x) => s + x, 0) / (a.length || 1);
const pct = (b, a) => (a > 0 ? (b / a - 1) * 100 : null);
const sgnp = (x) => (x === null || !isFinite(x) ? '—' : `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(Math.abs(x) < 10 ? 1 : 0)}%`);
const hz = (x) => (x === null || x === undefined || !isFinite(x) ? '—' : fmt(Math.abs(x) < 0.005 ? 0 : x, Math.abs(x) < 1 ? 2 : 1)); // no '-0.0', 2 decimals below 1 Hz
const argmax = (a) => a.reduce((k, x, i) => (x > a[k] ? i : k), 0);
const music = () => S.result.events.some((e) => e.type === 'beat');
const words = () => (music() ? { thing: 'song', moments: 'drum hits and bar starts', what: 'music' } : { thing: 'movie', moments: 'story moments', what: 'movie' });
function box(el, result, meaning) { el.innerHTML = `<p><span class="tag">Result</span>${result}</p><p><span class="tag">What it means</span>${meaning}</p>`; }
function cueTimes(r) { // mirrors experiment.cue_times: every cue start, plus every bar of a music beat
  const t = new Set();
  r.events.forEach((e) => { t.add(+e.start.toFixed(3)); if (e.type === 'beat' && e.bpm) for (let x = e.start + 240 / e.bpm; x < e.end - 1e-6; x += 240 / e.bpm) t.add(+x.toFixed(3)); });
  return [...t];
}
function tapBins(r, cmds) { // 50 ms bins that hold a band tap on the beat
  const bins = new Set();
  cmds.filter((c) => c.pattern === 'beat').forEach((c) => { for (let x = c.t; x < c.t + c.duration; x += 60 / c.bpm) bins.add(Math.floor(x / 0.05)); });
  return bins;
}
function explainAll() { explainRates(); explainEla(); explainBars(); explainRaster(); }

function explainRates() {
  const r = S.result, g = S.group in r.group_sizes ? S.group : 'integrators', R = r.rates_50ms, w = words();
  const m = (c) => (R[c] ? avg(R[c][g]) : null), [A, B, C, D] = ['A', 'B', 'C', 'D'].map(m);
  const i = argmax(R.B[g]), tp = i * 0.05;
  const cue = r.events.filter((e) => e.start <= tp && tp <= e.end).map((e) => S.meta.event_types[e.type].label.toLowerCase())[0];
  let res = `<b>${gname(g)}</b> averaged <b>${hz(B)} Hz</b> with the band in sync and ${hz(A)} Hz with no band (${sgnp(pct(B, A))}). Out of sync: ${hz(C)} Hz. Too strong: ${hz(D)} Hz. Highest point in sync: ${hz(R.B[g][i])} Hz at ${(r.params.t_start + tp).toFixed(2)} s${cue ? `, during ${/^[aeiou]/.test(cue) ? 'an' : 'a'} ${cue}` : ''}.`;
  let mean;
  if (g.startsWith('in:')) {
    mean = ['in:touch', 'in:warm', 'in:cold'].includes(g)
      ? 'This is the band’s own signal entering the brain, not the brain’s reaction. It is zero with no band, and higher with the band too strong by design.'
      : `This is raw input from the ${w.thing}. It is identical in every setting by design (same random draws), so it shows what the brain is fed, not an effect of the band.`;
  } else {
    const d = pct(B, A);
    mean = Math.abs(d) < 3 ? `The band hardly changes this area overall. It mostly follows the ${w.thing}.`
      : d > 0 ? `The band adds about ${sgnp(d)} activity here on top of the ${w.thing}.` : `The band lowers activity here (${sgnp(d)}), so the extra touch input partly inhibits this area.`;
    if (C !== null && Math.abs(pct(B, C)) < 3) mean += ` In sync and out of sync average out the same, as they should: both deliver exactly the same buzz. Timing only shows at the ${w.moments} (next chart).`;
  }
  if (music() && !g.startsWith('in:') && R.C) {
    const bins = tapBins(r, r.commands), lock = (s) => { const on = [], off = []; s.forEach((v, k) => (bins.has(k) ? on : off).push(v)); return avg(on) / (avg(off) || 1e-9); };
    const lB = lock(R.B[g]), lC = lock(R.C[g]);
    res += ` Beat lock: in the 50 ms right after each drum beat this area fired <b>${fmt(lB, 2)}×</b> its in-between rate with the band in sync, ${fmt(lC, 2)}× out of sync.`;
    mean += lB > 1.1 && lB > lC + 0.05 ? ' With the band in sync this area pulses with the drums: what the fly hears and what it feels arrive together.'
      : ' This area does not pulse noticeably more with the drums when the band is in sync.';
  }
  box($('#ratesExplain'), res, mean);
}

function explainEla() {
  const r = S.result, w = words(), g = r.event_locked.B && r.event_locked.B[S.group] ? S.group : 'integrators';
  const jump = (c) => { const s = r.event_locked[c] && r.event_locked[c][g]; if (!s || !s.length) return null; const post = s.slice(10, 21), k = argmax(post); return { d: post[k] - avg(s.slice(0, 10)), ms: k * 50 }; };
  const [A, B, C] = ['A', 'B', 'C'].map(jump);
  if (!B) { $('#elaExplain').innerHTML = ''; return; }
  const n = cueTimes(r).filter((t) => t >= 0.5 && t + 1.5 <= r.duration).length;
  const res = `Averaged over ${n} ${w.moments}, <b>${gname(g)}</b> rose by <b>${hz(B.d)} Hz</b> within half a second with the band in sync (peak ${B.ms} ms after the cue), ${A ? hz(A.d) : '—'} Hz with no band and ${C ? hz(C.d) : '—'} Hz out of sync.`;
  let mean = A && B.d > A.d * 1.1 + 0.2 ? `The band makes these moments land harder in the brain than the ${w.thing} alone.` : `At these moments the band adds little beyond the ${w.thing} itself.`;
  if (C) mean += B.d > C.d + 0.2 ? ' Timing matters: exactly the same buzz at the wrong time (out of sync) gives a smaller jump.'
    : C.d > B.d + 0.2 ? ' The out-of-sync band gave the bigger jump here, so in this area timing did not help.' : ' In sync and out of sync jump about the same here.';
  box($('#elaExplain'), res, mean);
}

function explainBars() {
  const r = S.result, M = r.metrics, w = words(); if (!M.A || !M.B) return;
  const d = BAR_GROUPS.map((g) => ({ g, a: M.A.group_rate[g].mean, b: M.B.group_rate[g].mean, d: pct(M.B.group_rate[g].mean, M.A.group_rate[g].mean) })).filter((x) => x.d !== null);
  const chg = (x) => (x.a < 0.2 ? `${hz(x.a)} → ${hz(x.b)} Hz` : sgnp(x.d)); // ponytail: % from a near-silent baseline reads as +5000%, show Hz instead
  const up = d.filter((x) => x.d > 3).sort((a, b) => b.d - a.d), flat = d.filter((x) => Math.abs(x.d) <= 3);
  const short = (g) => gname(g).replace(', next step', ' (2nd step)').replace(' (brain → body)', '');
  let res = up.length ? `With the band in sync, the biggest increases are ${up.slice(0, 3).map((x) => `<b>${short(x.g)} ${chg(x)}</b>`).join(', ')}.` : 'With the band in sync, no area changes by more than 3%.';
  if (flat.length) res += ` ${flat.map((x) => short(x.g)).join(', ')} stay within 3%.`;
  let mean = `The band’s signal enters through touch neurons and spreads from there${flat.length ? `; areas that stay flat are driven by the ${w.thing} alone` : ''}.`;
  if (M.D) {
    const t = '2nd:touch', dB = M.B.group_rate[t].mean - M.A.group_rate[t].mean, dD = M.D.group_rate[t].mean - M.A.group_rate[t].mean;
    const drive = M.D.synq_drive.mean / M.B.synq_drive.mean;
    if (dB > 0 && isFinite(drive)) {
      const sat = dD / dB < 0.8 * drive;
      res += ` Too strong pushes ${hz(drive)}× more buzz in, ${sat ? 'but raises touch neurons only' : 'and raises touch neurons'} ${hz(dD / dB)}× as much.`;
      mean += sat ? ' More is not better: the extra buzz is partly absorbed (the circuit saturates), and the constant background buzz adds activity even when nothing happens.'
        : ' Turning the band up passes through about in proportion here.';
    }
  }
  box($('#barsExplain'), res, mean);
}

function explainRaster() {
  const r = S.result, c = S.view, w = words(), sp = r.raster.spikes[c], spA = r.raster.spikes.A; if (!sp || !spA) return;
  const per = {}; r.raster.neurons.forEach((nn, i) => { per[nn.group] ??= [0, 0]; per[nn.group][0] += sp[i].length; per[nn.group][1] += spA[i].length; });
  const tot = Object.values(per).reduce((s, x) => s + x[0], 0), totA = Object.values(per).reduce((s, x) => s + x[1], 0);
  const best = Object.entries(per).filter(([g]) => !g.startsWith('in:')).sort((a, b) => Math.abs(b[1][0] - b[1][1]) - Math.abs(a[1][0] - a[1][1]))[0];
  const res = c === 'A' ? `This is the baseline: ${tot.toLocaleString()} spikes in this ${r.raster.neurons.length}-neuron sample from the ${w.thing} alone.`
    : `In this ${r.raster.neurons.length}-neuron sample, <b>${COND[c].name.toLowerCase()}</b> gave ${tot.toLocaleString()} spikes against ${totA.toLocaleString()} with no band (${sgnp(pct(tot, totA))}).${best ? ` Biggest difference outside the inputs: ${gname(best[0])}, ${best[1][0]} vs ${best[1][1]} spikes.` : ''}`;
  const mean = `Each tick is one simulated spike of a real FlyWire neuron. Vertical stripes are many neurons firing together, which line up with ${music() ? 'the drum hits of the song' : 'sudden changes in the movie'}. Switch the setting at the top to compare.`;
  box($('#rasterExplain'), res, mean);
}

// ---------------------------------------------------------------- loop
let lastT = -1;
function loop() {
  const t = video.currentTime;
  drawBand(t); // every frame: the 3D band animates continuously
  if (t !== lastT) { lastT = t; drawTimeline(); if (S.result) { updateBrain(); drawRates(); drawRaster(); } }
  requestAnimationFrame(loop);
}
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { drawTimeline(); drawNeural(); if (S.result) drawCompare(); }, 150); });
init().catch((e) => status('Could not reach the lab server: ' + e.message));
