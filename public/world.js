// Replay of the block-world survival games (closedloop.py -> world.json): chase camera behind the fly, mobs, lava,
// hearts, what the eyes received and the whole brain lit by the simulated spikes. Every number comes from the saved run.
import * as THREE from 'three';
import { buildFly, createBrain } from './stage.js';

const $ = (s) => document.querySelector(s);
const BAND = { A: 'Band off', B: 'Band on' };
const EXPLAIN = {
  A: 'The band is off: the brain only sees the game.',
  B: 'The band is on: it buzzes when a mob hits and warms up as the fly nears lava.',
};
const BLOCK = { 2: 0x8a8a8a, 3: 0x6b4f35, 4: 0x2f5a2c }; // stone, wood, leaves
const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;

async function init() {
  let W;
  try { W = await (await fetch('world.json')).json(); } catch { $('#world').hidden = true; return; }
  const runs = W.runs, keys = Object.keys(runs).sort((a, b) => a.slice(1) - b.slice(1) || a.localeCompare(b));
  const canvas = $('#world3d');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0a0a); scene.fog = new THREE.Fog(0x0a0a0a, 12, 34);
  const camera = new THREE.PerspectiveCamera(55, 16 / 9, 0.05, 120);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x202020, 0.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.3); sun.position.set(-10, 30, -6); scene.add(sun);

  // world
  const n = W.size, box = new THREE.BoxGeometry(1, 1, 1), m4 = new THREE.Matrix4(), col = new THREE.Color();
  const lava = new Set(W.lava.map(([x, z]) => x * n + z));
  const floor = new THREE.InstancedMesh(box, new THREE.MeshStandardMaterial({ roughness: 0.9 }), n * n);
  for (let x = 0, k = 0; x < n; x++) for (let z = 0; z < n; z++, k++) {
    m4.makeScale(1, 0.2, 1).setPosition(x + 0.5, -0.1, z + 0.5); floor.setMatrixAt(k, m4);
    const s = W.shade[x][z];
    floor.setColorAt(k, lava.has(x * n + z) ? col.setRGB(1.6, 0.55, 0.1) : col.setRGB(0.16 * s, 0.24 * s, 0.14 * s));
  }
  scene.add(floor);
  for (const [x, z] of W.lava.filter((_, i) => i % 4 === 0)) {
    const l = new THREE.PointLight(0xff6a1a, 6, 4); l.position.set(x + 0.5, 0.8, z + 0.5); scene.add(l);
  }
  for (const [t, c] of Object.entries(BLOCK)) {
    const bl = W.blocks.filter((b) => b[3] === +t);
    const im = new THREE.InstancedMesh(box, new THREE.MeshStandardMaterial({ color: c, roughness: 0.85 }), bl.length);
    bl.forEach(([x, y, z], i) => { m4.makeTranslation(x + 0.5, y + 0.5, z + 0.5); im.setMatrixAt(i, m4); });
    scene.add(im);
  }

  // fly and mobs (dark cubes with glowing eyes, our own design)
  const { fly, wings } = buildFly(); fly.scale.setScalar(0.55); scene.add(fly);
  const mobMat = new THREE.MeshStandardMaterial({ color: 0x15151b, roughness: 0.7 });
  const eyeMat = new THREE.MeshBasicMaterial({ color: 0xff3b30 });
  const mobs = Array.from({ length: 6 }, () => {
    const g = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.7, 0.7), mobMat); body.position.y = 0.35; g.add(body);
    for (const s of [-1, 1]) { const e = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.08, 0.02), eyeMat); e.position.set(s * 0.15, 0.48, 0.36); g.add(e); }
    g.visible = false; scene.add(g); return g;
  });
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.6, 0.04, 8, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0 }));
  ring.rotation.x = Math.PI / 2; scene.add(ring);

  // brain
  let brain = null;
  const maps = {};
  try {
    const bp = await (await fetch('/api/brain_points')).json();
    brain = createBrain($('#wBrain'), bp.points, bp.extent);
    for (const k of keys) {
      const bm = runs[k].brain_map;
      if (bm) maps[k] = { idx: new Uint32Array(b64(bm.idx)), counts: new Uint16Array(b64(bm.counts)), nb: bm.n_bins, bin: bm.bin_s };
    }
  } catch (e) { console.error(e); }

  // controls
  const st = { k: keys.find((k) => k[0] === 'B') || keys[0], i: 0, play: false, t0: 0, lastBin: '' };
  const slider = $('#wTime'), eye = $('#wEye').getContext('2d'), img = eye.createImageData(16, 9);
  $('#wSeg').innerHTML = keys.map((k) => `<button role="tab" data-k="${k}">Game ${k.slice(1)} · ${BAND[k[0]]}</button>`).join('');
  $('#wSeg').onclick = (e) => { const b = e.target.closest('button'); if (b) { st.k = b.dataset.k; st.i = 0; st.play = false; show(true); } };
  $('#wPlay').onclick = () => {
    const nF = runs[st.k].frames.length;
    st.play = !st.play; if (st.i >= nF - 1) st.i = 0; st.t0 = performance.now() - st.i * 1000 / W.fps; show();
  };
  slider.oninput = () => { st.i = +slider.value; st.t0 = performance.now() - st.i * 1000 / W.fps; show(true); };
  const T = W.training;
  $('#wParams').textContent = `Decoder: ${T.features.toLocaleString()} most variable of ${T.readout_pool.toLocaleString()} downstream neurons, trained on ${T.games} games (${T.frames.toLocaleString()} moments of 50 ms), turn prediction r = ${T.turn_fit_r}. Run ${W.created}.`;

  // score cards: band off vs on, averaged over games
  const agg = (c) => {
    const g = keys.filter((k) => k[0] === c).map((k) => runs[k]);
    const avg = (f) => g.reduce((a, r) => a + f(r), 0) / g.length;
    return { n: g.length, hits: avg((r) => r.frames.filter((f) => f.hit).length),
      burns: avg((r) => r.frames.filter((f) => f.burn).length), hearts: avg((r) => r.hearts) };
  };
  const A = agg('A'), B = agg('B'), f1 = (x) => (Math.round(x * 10) / 10).toString();
  const card = (k, a, b, d) => `<div class="finding"><div class="k">${k}</div><div class="v">${a} <span class="muted">→</span> ${b}</div><div class="d">${d}</div></div>`;
  $('#wScore').innerHTML = card(`Hearts left (of ${W.hearts})`, f1(A.hearts), f1(B.hearts), `Band off → band on, average of ${A.n} games each.`)
    + card('Mob hits', f1(A.hits), f1(B.hits), 'Times a mob caught the fly.')
    + card('Lava burns', f1(A.burns), f1(B.burns), 'Half-seconds spent standing in lava.');

  let evUntil = 0, snapCam = true;
  function show(snap) {
    const r = runs[st.k], F = r.frames, f = F[Math.min(st.i, F.length - 1)];
    slider.max = F.length - 1; slider.value = st.i;
    for (const b of $('#wSeg').children) b.setAttribute('aria-selected', b.dataset.k === st.k);
    $('#wCond').textContent = `Game ${st.k.slice(1)} · ${BAND[st.k[0]]}`; $('#wExplain').textContent = EXPLAIN[st.k[0]];
    $('#wPlay').textContent = st.play ? '❚❚' : '▶';
    $('#wClock').textContent = `${(st.i / W.fps).toFixed(1)} s`;
    $('#wHearts').innerHTML = Array.from({ length: W.hearts }, (_, k) => `<span class="${k < f.hearts ? '' : 'off'}">♥</span>`).join('');
    fly.position.set(f.x, 0, f.z); fly.rotation.y = Math.PI / 2 - f.h;
    mobs.forEach((g, k) => {
      const p = f.mobs[k]; g.visible = !!p; if (!p) return;
      g.position.set(p[0], 0, p[1]); g.rotation.y = Math.atan2(f.x - p[0], f.z - p[1]);
    });
    ring.position.set(f.x, 0.05, f.z); ring.material.opacity = f.vib ? 0.9 : 0;
    const u8 = new Uint8Array(b64(f.eye));
    u8.forEach((v, k) => img.data.set([v, v, v, 255], 4 * k)); eye.putImageData(img, 0, 0);
    $('#wSpk').textContent = f.spikes.toLocaleString();
    $('#wTurn').textContent = `${f.jump ? 'jump · ' : ''}${Math.abs(f.turn) < 5 ? 'straight' : (f.turn > 0 ? '↰ ' : '↱ ') + Math.abs(f.turn).toFixed(0) + '°/s'}`;
    $('#wBand').textContent = st.k[0] === 'A' ? 'off' : `${f.vib ? 'buzz · ' : ''}${f.temp >= 0.05 ? '+' + f.temp.toFixed(1) + ' °C' : 'idle'}`;
    const ev = f.hit ? 'HIT  −1 ♥' : f.burn ? 'BURN  −1 ♥' : f.jump ? 'JUMP' : '';
    if (ev) { $('#wEvent').textContent = ev; $('#wEvent').style.color = f.hit || f.burn ? '#ff5a4f' : '#fff'; evUntil = performance.now() + 600; }
    const over = st.i >= F.length - 1;
    $('#wOver').hidden = !over;
    $('#wOver').textContent = r.hearts <= 0 ? `Out of hearts after ${r.survived.toFixed(1)} s` : `Survived ${W.seconds} s with ${r.hearts} ♥ left`;
    const mp = maps[st.k];
    if (brain && mp) {
      const bin = Math.min(mp.nb - 1, Math.floor(st.i / W.fps / mp.bin)), key = st.k + bin;
      if (key !== st.lastBin) {
        st.lastBin = key;
        const idx = [], cnt = [];
        for (let a = 0; a < mp.idx.length; a++) { const c = mp.counts[a * mp.nb + bin]; if (c) { idx.push(mp.idx[a]); cnt.push(c); } }
        brain.setActive(idx, cnt);
      }
    }
    if (snap) snapCam = true;
  }

  const vis = { v: true };
  new IntersectionObserver(([e]) => { vis.v = e.isIntersecting; }).observe(canvas);
  const fwd = new THREE.Vector3(), want = new THREE.Vector3(), look = new THREE.Vector3(), lookAt = new THREE.Vector3();
  function frame() {
    if (vis.v) {
      const F = runs[st.k].frames;
      if (st.play) {
        st.i = Math.min(F.length - 1, Math.floor((performance.now() - st.t0) / 1000 * W.fps));
        if (st.i >= F.length - 1) st.play = false;
        show();
      }
      $('#wEvent').classList.toggle('on', performance.now() < evUntil);
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (w && h) { renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
      const f = F[Math.min(st.i, F.length - 1)];
      fwd.set(Math.cos(f.h), 0, Math.sin(f.h));
      want.set(f.x, 2.3, f.z).addScaledVector(fwd, -3.4);
      look.set(f.x, 0.4, f.z).addScaledVector(fwd, 2.5);
      if (snapCam) { camera.position.copy(want); lookAt.copy(look); snapCam = false; }
      camera.position.lerp(want, 0.08); lookAt.lerp(look, 0.12); camera.lookAt(lookAt);
      const tt = performance.now() / 1000;
      wings.forEach((g, k) => { g.rotation.z = (k ? -1 : 1) * (0.03 + 0.02 * Math.sin(tt * 9)); });
      mobs.forEach((g) => { g.children[0].position.y = 0.35 + 0.04 * Math.abs(Math.sin(tt * 6 + g.position.x)); });
      renderer.render(scene, camera);
    }
    requestAnimationFrame(frame);
  }
  show(true); requestAnimationFrame(frame);
}

init().catch((e) => { console.error(e); const m = $('#worldMsg'); m.hidden = false; m.textContent = 'The 3D view could not load. Check your connection and reload.'; });
