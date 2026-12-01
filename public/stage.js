// 3D stage: a procedural fruit fly wearing the SYNQ band, watching the movie on a screen; plus a 3D point cloud of the
// whole FlyWire brain lit by simulated spikes. Visual only: every number it shows is passed in from app.js.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);

// skip GPU work while a 3D view is scrolled out of sight
function onScreen(canvas) {
  const st = { v: true };
  new IntersectionObserver(([e]) => { st.v = e.isIntersecting; }).observe(canvas);
  return st;
}

function fit(renderer, camera, canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}

function glowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.35, 'rgba(255,255,255,.35)'); r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function stripeTexture() {
  const c = document.createElement('canvas'); c.width = 4; c.height = 256;
  const g = c.getContext('2d'); g.fillStyle = '#cfcfcf'; g.fillRect(0, 0, 4, 256);
  g.fillStyle = '#8a8a8a';
  for (const [a, b] of [[150, 160], [176, 188], [204, 218], [232, 256]]) g.fillRect(0, a, 4, b - a);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

export function buildFly() {
  const fly = new THREE.Group();
  const body = new THREE.MeshPhysicalMaterial({ color: 0xd6d6d6, roughness: 0.6, sheen: 1, sheenRoughness: 0.5, sheenColor: 0xffffff });
  const eye = new THREE.MeshPhysicalMaterial({ color: 0x141414, roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.2, flatShading: true });
  const leg = new THREE.MeshStandardMaterial({ color: 0x7d7d7d, roughness: 0.55 });
  const add = (geo, mat, pos, scale, rot) => {
    const m = new THREE.Mesh(geo, mat); m.position.set(...pos);
    if (scale) m.scale.set(...scale); if (rot) m.rotation.set(...rot);
    m.castShadow = true; fly.add(m); return m;
  };
  add(new THREE.SphereGeometry(0.3, 48, 32), body, [0, 0.62, 0.05], [1, 0.92, 1.15]);                       // thorax
  const abd = new THREE.SphereGeometry(0.3, 48, 32); abd.rotateX(Math.PI / 2);
  add(abd, new THREE.MeshPhysicalMaterial({ map: stripeTexture(), roughness: 0.6, sheen: 0.6, sheenColor: 0xffffff }),
    [0, 0.56, -0.4], [0.82, 0.76, 1.12], [-0.12, 0, 0]);                                                     // abdomen
  add(new THREE.SphereGeometry(0.2, 40, 28), body, [0, 0.7, 0.43], [1.3, 1.05, 0.8]);                       // head
  for (const s of [-1, 1]) add(new THREE.IcosahedronGeometry(0.15, 3), eye, [s * 0.19, 0.72, 0.47], [0.75, 1, 0.9]); // compound eyes

  // antennae
  for (const s of [-1, 1]) {
    const c = new THREE.CatmullRomCurve3([V(s * 0.04, 0.77, 0.6), V(s * 0.08, 0.84, 0.66), V(s * 0.11, 0.78, 0.72)]);
    add(new THREE.TubeGeometry(c, 12, 0.014, 6), leg, [0, 0, 0]);
  }

  // wings: translucent membranes with an outline and a few veins
  const ws = new THREE.Shape(); ws.absellipse(0, 0.62, 0.17, 0.62, 0, Math.PI * 2);
  const wingMat = new THREE.MeshPhysicalMaterial({ color: 0xffffff, transparent: true, opacity: 0.3, roughness: 0.15, side: THREE.DoubleSide, depthWrite: false });
  const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55 });
  const wings = [];
  for (const s of [-1, 1]) {
    const g = new THREE.Group(); g.position.set(s * 0.07, 0.86, 0.12); g.rotation.y = -s * 0.2;
    const inner = new THREE.Group(); inner.rotation.x = -Math.PI / 2 + 0.16; g.add(inner);
    inner.add(new THREE.Mesh(new THREE.ShapeGeometry(ws, 48), wingMat));
    inner.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ws.getPoints(64)), lineMat));
    for (const dx of [-0.1, 0, 0.09]) inner.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([V(0, 0.03, 0), V(dx, 1.0, 0)]), lineMat));
    fly.add(g); wings.push(g);
  }

  // legs: [hip z, knee dz, foot dz] for front, middle, hind pairs
  const curves = {};
  [[0.2, 0.3, 0.42], [0.03, 0.02, 0.05], [-0.12, -0.25, -0.4]].forEach(([hz, kz, fz], k) => {
    for (const s of [-1, 1]) {
      const c = new THREE.CatmullRomCurve3([V(s * 0.15, 0.45, hz), V(s * 0.42, 0.6, hz + kz), V(s * 0.62, 0.1, hz + fz), V(s * 0.7, 0.0, hz + fz * 1.12)],
        false, 'catmullrom', 0.2);
      add(new THREE.TubeGeometry(c, 48, 0.015, 8), leg, [0, 0, 0]);
      curves[`${k}${s}`] = c;
    }
  });
  return { fly, wings, frontLeftLeg: curves['0-1'] };
}

function buildBand(curve) {
  const g = new THREE.Group();
  const p = curve.getPointAt(0.6), tan = curve.getTangentAt(0.6);
  g.position.copy(p); g.quaternion.setFromUnitVectors(V(0, 0, 1), tan);
  const band = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.026, 16, 48),
    new THREE.MeshPhysicalMaterial({ color: 0x1c1c1c, roughness: 0.3, metalness: 0.4, clearcoat: 1 }));
  band.castShadow = true; g.add(band);
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.016, 12, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  led.position.set(0.086, 0, 0); g.add(led);
  const glow = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.04, 12, 48),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  g.add(glow);
  const ripples = [0, 1, 2].map(() => {
    const m = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.004, 8, 64),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    g.add(m); return m;
  });
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  halo.scale.setScalar(0.55); g.add(halo);
  return { g, base: p.clone(), led, glow, ripples, halo };
}

export function createStage(canvas, video, label) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0a0a); scene.fog = new THREE.Fog(0x0a0a0a, 8, 18);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 60);
  camera.position.set(-2.5, 1.75, -2.6);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0.4, 0.85, 1.6); controls.enableDamping = true; controls.enablePan = false; controls.enableZoom = false; // wheel scrolls the page
  controls.minDistance = 1.2; controls.maxDistance = 9; controls.maxPolarAngle = Math.PI * 0.49;

  scene.add(new THREE.HemisphereLight(0xffffff, 0x0a0a0a, 0.45));
  const key = new THREE.DirectionalLight(0xffffff, 1.3); key.position.set(-3, 5, -2.5); key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2 });
  scene.add(key);
  const screenLight = new THREE.PointLight(0xffffff, 2, 7, 1.4); screenLight.position.set(0, 1.6, 3.4); scene.add(screenLight);

  const floor = new THREE.Mesh(new THREE.CircleGeometry(14, 64), new THREE.MeshStandardMaterial({ color: 0x101010, roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
  const grid = new THREE.GridHelper(28, 56, 0x232323, 0x171717); grid.position.y = 0.002; scene.add(grid);

  // the movie screen, facing the fly
  const tex = new THREE.VideoTexture(video); tex.colorSpace = THREE.SRGBColorSpace;
  const SW = 4.6, SH = 2.59;
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(SW, SH), new THREE.MeshBasicMaterial({ map: tex, toneMapped: false }));
  screen.position.set(0, 1.75, 4.2); screen.rotation.y = Math.PI; scene.add(screen);
  const frame = new THREE.Mesh(new THREE.BoxGeometry(SW + 0.1, SH + 0.1, 0.05), new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.6 }));
  frame.position.set(0, 1.75, 4.23); scene.add(frame);
  const stand = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.45, 12), frame.material);
  stand.position.set(0, 0.23, 4.25); scene.add(stand);

  const { fly, wings, frontLeftLeg } = buildFly();
  scene.add(fly);
  const band = buildBand(frontLeftLeg); fly.add(band.g);

  const st = { vib: 0, temp: 0, lum: 0.3, on: true }, vis = onScreen(canvas);
  let phase = 0, last = performance.now();
  function frame_() {
    if (!vis.v) { last = performance.now(); requestAnimationFrame(frame_); return; }
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now;
    fit(renderer, camera, canvas);
    const vib = st.on ? st.vib : 0, temp = st.on ? st.temp : 0;
    screenLight.intensity = 0.8 + 4 * st.lum;
    band.led.material.color.setScalar(st.on ? 0.4 + 0.6 * Math.min(1, vib * 2) : 0.08);
    band.glow.material.opacity = st.on ? 0.12 + 0.8 * Math.min(1, vib) : 0;
    phase = (phase + dt * (0.8 + 2.5 * vib)) % 1;
    band.ripples.forEach((m, i) => {
      const p = (phase + i / 3) % 1; m.scale.setScalar(1 + p * 3.5); m.material.opacity = (1 - p) * Math.min(1, vib) * 0.8;
    });
    band.halo.material.opacity = Math.min(1, Math.abs(temp) / 2.5) * 0.55;
    const j = 0.006 * Math.min(1.5, vib);
    band.g.position.set(band.base.x + (Math.random() - 0.5) * j, band.base.y + (Math.random() - 0.5) * j, band.base.z + (Math.random() - 0.5) * j);
    const t = now / 1000;
    fly.position.y = Math.sin(t * 1.3) * 0.004;
    wings.forEach((w, k) => { w.rotation.z = (k ? -1 : 1) * (0.02 + 0.015 * Math.sin(t * 0.9)); });
    controls.update();
    renderer.render(scene, camera);
    if (label) { // pin the HTML label to the band
      const v = band.g.getWorldPosition(new THREE.Vector3()).project(camera);
      label.style.transform = `translate(${(v.x + 1) / 2 * canvas.clientWidth}px, ${(1 - v.y) / 2 * canvas.clientHeight}px)`;
      label.hidden = v.z > 1;
    }
    requestAnimationFrame(frame_);
  }
  requestAnimationFrame(frame_);
  return { update(s) { Object.assign(st, s); } };
}

export function createBrain(canvas, b64, extent) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0a0a0a);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 20); camera.position.set(0, 0.05, 2.3);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.enablePan = false; controls.enableZoom = false; // wheel scrolls the page controls.autoRotate = true; controls.autoRotateSpeed = 0.6;
  controls.minDistance = 0.8; controls.maxDistance = 5;

  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const q = new Uint16Array(u8.buffer), n = q.length / 3;
  const pos = new Float32Array(n * 3).fill(1e4); // unknown positions stay far off-screen
  const [ex, ey, ez] = extent;
  for (let i = 0; i < n; i++) {
    if (q[3 * i] === 65535) continue;
    pos[3 * i] = -(q[3 * i] / 65534 - ex / 2);       // flip x: viewer sees the brain from the front
    pos[3 * i + 1] = -(q[3 * i + 1] / 65534 - ey / 2); // image y runs downwards
    pos[3 * i + 2] = -(q[3 * i + 2] / 65534 - ez / 2);
  }
  // base cloud: every neuron, dim grey; active cloud: only the spiking ones, bright, drawn on top
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: 1.2, sizeAttenuation: false, color: 0x3a3a3a, transparent: true, opacity: 0.55, depthWrite: false })));
  const apos = new Float32Array(n * 3), acol = new Float32Array(n * 3);
  const ageo = new THREE.BufferGeometry();
  const aposAttr = new THREE.BufferAttribute(apos, 3), acolAttr = new THREE.BufferAttribute(acol, 3);
  ageo.setAttribute('position', aposAttr); ageo.setAttribute('color', acolAttr); ageo.setDrawRange(0, 0);
  const active = new THREE.Points(ageo, new THREE.PointsMaterial({ size: 2.4, sizeAttenuation: false, vertexColors: true, transparent: true, depthWrite: false, depthTest: false })); // transparent so renderOrder puts it after the base cloud
  active.frustumCulled = false; active.renderOrder = 1; scene.add(active);

  const vis = onScreen(canvas);
  function frame_() { if (vis.v) { fit(renderer, camera, canvas); controls.update(); renderer.render(scene, camera); } requestAnimationFrame(frame_); }
  requestAnimationFrame(frame_);
  return {
    // idx: neuron indices that spiked in this bin, counts: spikes per neuron
    setActive(idx, counts) {
      idx.forEach((i, k) => {
        apos[3 * k] = pos[3 * i]; apos[3 * k + 1] = pos[3 * i + 1]; apos[3 * k + 2] = pos[3 * i + 2];
        const v = Math.min(1, 0.55 + counts[k] / 8); acol[3 * k] = acol[3 * k + 1] = acol[3 * k + 2] = v;
      });
      ageo.setDrawRange(0, idx.length); aposAttr.needsUpdate = true; acolAttr.needsUpdate = true;
    },
  };
}
