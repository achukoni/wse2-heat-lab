import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { WSE2, planeNormal, orientationFromNormal, labTensor, tiltDeg, dSpacing, atomsInBox, findBonds, cifText, latticeVectors } from './crystal.js';
import { HeatSolver, kLimits, kOfT } from './heat.js';
import { BRIDGE_TEMPLATE, strainedLattice, descriptors, env as bridgeEnv, ratStr, discriminant, predictedBad } from './bridge.js';
import { PhononMC } from './phonon.js';
import { PhononFullMC, modeTable, kappaCrystal, mfpSpectrum } from './phonon_full.js';
import { isosurface, cellsToNodes, sampleCells } from './iso.js';
import { cmap, heatmap, lineChart, fmt, fitCanvas } from './plot.js';
import { parsePoly, polyInfo, polyToString, countPoints, frobeniusTrace, primesUpTo, buildGraph, laplacian, spectralGap, BadPrime } from './ff.js';

const $ = id => document.getElementById(id);
const showErr = m => { const e = $('err'); e.textContent = m; e.hidden = false; clearTimeout(showErr.t); showErr.t = setTimeout(() => (e.hidden = true), 6000); };
window.addEventListener('error', e => showErr('Error: ' + e.message));

// ---------------- tabs ----------------
let activeTab = 'crystal';
document.querySelectorAll('nav button').forEach(b => b.addEventListener('click', () => {
  activeTab = b.dataset.tab;
  document.querySelectorAll('nav button').forEach(x => x.setAttribute('aria-selected', x === b));
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + activeTab));
  if (activeTab === 'ff' && !FF.ready) ffRebuild();
  requestAnimationFrame(() => { V.resize(); FV.resize(); });
}));

// ---------------- generic 3D viewer ----------------
function viewer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0e0f11);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 5000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x303038, 1.4));
  const dl = new THREE.DirectionalLight(0xffffff, 1.6);
  dl.position.set(1, 2, 1.5);
  camera.add(dl); scene.add(camera);
  const resize = () => {
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  const ro = new ResizeObserver(resize); ro.observe(el);
  return { renderer, scene, camera, controls, resize, render: () => { controls.update(); renderer.render(scene, camera); } };
}

// ============================================================
// Crystal & heat
// ============================================================
const V = viewer($('view3d'));
V.camera.position.set(52, 34, 58);
const root = new THREE.Group();
root.rotation.x = -Math.PI / 2; // lab z (transport axis) points up on screen
V.scene.add(root);

const S = { model: 'fourier', running: true, frame: 0 };
let atoms = null, solver = null, mc = null, R = null, nrm = null, K = null;
let atomMesh = null, bondLines = null, boxLines = null, hotPlate = null, coldPlate = null, cArrow = null, sliceMesh = null, ptsObj = null;
const isoGroup = new THREE.Group(); root.add(isoGroup);
const sliceCanvas = document.createElement('canvas');
const sliceTex = new THREE.CanvasTexture(sliceCanvas);
sliceTex.colorSpace = THREE.SRGBColorSpace;

const num = id => parseFloat($(id).value);
const clampT = T => Math.min(1000, Math.max(100, isFinite(T) ? T : 300));
function params() {
  const sel = $('plane').value;
  const hkl = sel === 'custom' ? [num('h'), num('k'), num('l')].map(v => Math.round(v) || 0) : sel.split(',').map(Number);
  const mcMode = S.model === 'mc';
  const Lnm = 10 ** num('size');
  return {
    hkl, Lnm, mcMode,
    bc: mcMode ? 'slab' : $('bc').value,
    lateral: $('lateral').value,
    kr: Math.max(0.01, num('kr')), kz: Math.max(0.01, num('kz')),
    C: Math.max(0.01, num('Cv')) * 1e6,
    Th: clampT(num('Th')), Tc: clampT(num('Tc')),
    va: Math.max(0.1, num('va')),
    g: +$('grid').value,
    win: Lnm <= 6 ? Lnm * 10 : +$('win').value,
    full: mcMode && $('phData').value === 'full' && !!PH.data,
    trueScale: Lnm <= 6,
    kconst: $('kmodel').value === 'const',
    nr: $('kmodel').value === 'const' ? 0 : Math.max(0, num('nr') || 0),
    nz: $('kmodel').value === 'const' ? 0 : Math.max(0, num('nz') || 0),
    eps: num('eps') / 100,
    spec: num('spec'),
  };
}

// gray-model parameters shared by both models: τ from k∥ and v∥, v⊥ from k⊥
// (evaluated at the mean temperature when k depends on T)
function grayParams(p) {
  const Tm = 0.5 * (p.Th + p.Tc), kr = kOfT(p.kr, p.nr, Tm), kz = kOfT(p.kz, p.nz, Tm);
  const tauS = 3 * kr / (p.C * (p.va * 1e3) ** 2);
  const vc = Math.sqrt(3 * kz / (p.C * tauS)) / 1e3;
  return { tau: tauS * 1e12, vc };
}

const fmtL = nm => nm >= 1000 ? (nm / 1000).toPrecision(3) + ' µm' : nm.toPrecision(3) + ' nm';
const fmtT = ps => ps >= 1e6 ? (ps / 1e6).toPrecision(3) + ' µs' : ps >= 1e3 ? (ps / 1e3).toPrecision(3) + ' ns' : ps.toPrecision(3) + ' ps';

function rebuild() {
  const p = params();
  document.body.classList.toggle('mc', p.mcMode);
  document.body.classList.toggle('full', !!p.full);
  $('size').max = p.mcMode ? 2.6 : 4;
  if (p.mcMode && num('size') > 2.6) $('size').value = 2.6;
  const Lnm = 10 ** num('size');
  $('sizeOut').textContent = fmtL(Lnm);
  $('bc').disabled = p.mcMode;
  document.body.classList.toggle('kconst', p.kconst);
  $('Th').value = p.Th; $('Tc').value = p.Tc;
  S.lat = strainedLattice(p.eps);
  S.A = latticeVectors(S.lat.a, S.lat.c);
  nrm = planeNormal(...p.hkl, S.A);
  if (!nrm) { showErr('(0 0 0) is not a plane'); return; }
  R = orientationFromNormal(nrm);
  const Tm = 0.5 * (p.Th + p.Tc);
  K = labTensor(R, kOfT(p.kr, p.nr, Tm), kOfT(p.kz, p.nz, Tm));
  const th = tiltDeg(nrm);
  const lim = kLimits(T => kOfT(p.kr, p.nr, T), T => kOfT(p.kz, p.nz, T), th * Math.PI / 180, p.Th, p.Tc);
  const mb = p.hkl.length === 3 ? `(${p.hkl[0]} ${p.hkl[1]} ${-(p.hkl[0] + p.hkl[1])} ${p.hkl[2]})` : '';
  $('planeInfo').textContent = `Miller–Bravais ${mb}. Heat flows at θ = ${th.toFixed(1)}° from the c-axis; d = ${dSpacing(...p.hkl, S.A).toFixed(3)} Å. Film limit k = ${fmt(lim.film)} W/(m·K)${p.kconst ? '' : ' averaged over ' + Math.min(p.Tc, p.Th) + '–' + Math.max(p.Tc, p.Th) + ' K'}.`;
  const gp = grayParams(p);
  const m = [0, 1, 2].map(j => R[2][j] * (j < 2 ? p.va : gp.vc));
  const mfp = gp.tau * Math.hypot(...m) / Math.sqrt(3);
  const Kn = mfp / Lnm;
  $('knInfo').innerHTML = `Gray mean free path along the heat flow Λ ≈ ${mfp.toFixed(1)} nm, Knudsen number Kn = Λ/L = ${Kn.toPrecision(2)}.` +
    (!p.mcMode && Kn > 0.1 ? ' <b style="color:var(--accent)">Fourier’s law is unreliable here; try Phonon Monte Carlo.</b>' : '');
  S.kn = Kn; S.lim = lim; S.p = p; S.gp = gp;
  if (p.mcMode) {
    solver = null;
    if (p.full) {
      mc = new PhononFullMC({ L: [Lnm, Lnm, Lnm], R, data: PH.data, spec: p.spec, lateral: p.lateral, Th: p.Th, Tc: p.Tc, maxParticles: 30000, bins: [p.g / 2, p.g / 2, p.g] });
      S.kn = mc.mfpZ() / Lnm;
      $('knInfo').innerHTML = `Heat-weighted phonon mean free path along the heat flow Λ ≈ ${mc.mfpZ().toFixed(1)} nm (from the computed lifetimes), Kn = ${S.kn.toPrecision(2)}.`;
    } else mc = new PhononMC({ L: [Lnm, Lnm, Lnm], R, va: p.va, vc: gp.vc, tau: gp.tau, spec: p.spec, lateral: p.lateral, Th: p.Th, Tc: p.Tc, maxParticles: 30000, bins: [p.g / 2, p.g / 2, p.g] });
    drawPhononPanels();
  } else {
    mc = null;
    const L = Lnm * 1e-9;
    solver = new HeatSolver({ n: [p.g, p.g, p.g], L: [L, L, L], kr: p.kr, kz: p.kz, nr: p.nr, nz: p.nz, c: [R[0][2], R[1][2], R[2][2]], C: p.C, Th: p.Th, Tc: p.Tc, mode: p.bc, lateral: p.lateral, spotR: 0.22 });
  }
  S.hist = []; S.frame = 0;
  if (typeof FF !== 'undefined') FF.ready = false;
  buildScene(p);
  refreshVisuals(true);
}

function buildScene(p) {
  const s = p.win;
  $('winOut').textContent = (s / 10).toFixed(1) + ' nm' + (p.trueScale ? ' (true scale)' : ' (field rescaled)');
  $('win').disabled = p.trueScale;
  if (S.camWin !== s) { // keep the sample filling the view when its size changes
    const d = V.camera.position.clone().sub(V.controls.target).normalize();
    V.camera.position.copy(V.controls.target).addScaledVector(d, 2.75 * s);
    S.camWin = s;
  }
  for (const o of [atomMesh, bondLines, boxLines, hotPlate, coldPlate, cArrow, sliceMesh, ptsObj]) if (o) { root.remove(o); o.geometry?.dispose?.(); }
  atoms = atomsInBox(R, [s, s, s], { a: S.lat.a, c: S.lat.c });
  const sph = new THREE.SphereGeometry(1, 18, 12);
  atomMesh = new THREE.InstancedMesh(sph, new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.15 }), atoms.count);
  const M = new THREE.Matrix4(), q = new THREE.Quaternion();
  for (let i = 0; i < atoms.count; i++) {
    const r = atoms.el[i] === 0 ? 0.78 : 0.6;
    M.compose(new THREE.Vector3(atoms.pos[3 * i], atoms.pos[3 * i + 1], atoms.pos[3 * i + 2]), q, new THREE.Vector3(r, r, r));
    atomMesh.setMatrixAt(i, M);
    atomMesh.setColorAt(i, new THREE.Color(1, 1, 1));
  }
  root.add(atomMesh);
  const b = findBonds(atoms), bp = new Float32Array(b.length * 3);
  b.forEach((a, i) => bp.set(atoms.pos.subarray(3 * a, 3 * a + 3), 3 * i));
  const bg = new THREE.BufferGeometry(); bg.setAttribute('position', new THREE.BufferAttribute(bp, 3));
  bondLines = new THREE.LineSegments(bg, new THREE.LineBasicMaterial({ color: 0x9aa0a8, transparent: true, opacity: 0.55 }));
  root.add(bondLines);
  boxLines = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(s, s, s)), new THREE.LineBasicMaterial({ color: 0x777b82 }));
  root.add(boxLines);
  const hotMat = new THREE.MeshBasicMaterial({ color: 0xe8552f, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false });
  const coldMat = new THREE.MeshBasicMaterial({ color: 0x3d8bfd, transparent: true, opacity: 0.3, side: THREE.DoubleSide, depthWrite: false });
  if (p.bc === 'spot') {
    hotPlate = new THREE.Mesh(new THREE.CircleGeometry(0.22 * s, 48), hotMat.clone()); hotPlate.position.z = s / 2 + 0.05; hotPlate.material.opacity = 0.6;
    coldPlate = new THREE.Mesh(new THREE.PlaneGeometry(s, s), coldMat); coldPlate.position.z = -s / 2 - 0.05;
  } else {
    hotPlate = new THREE.Mesh(new THREE.PlaneGeometry(s, s), hotMat); hotPlate.position.z = -s / 2 - 0.05;
    coldPlate = new THREE.Mesh(new THREE.PlaneGeometry(s, s), coldMat); coldPlate.position.z = s / 2 + 0.05;
  }
  root.add(hotPlate, coldPlate);
  const cl = new THREE.Vector3(R[0][2], R[1][2], R[2][2]).normalize();
  cArrow = new THREE.ArrowHelper(cl, cl.clone().multiplyScalar(-0.75 * s), 1.5 * s, 0xe8e3d6, 2.4, 1.2);
  root.add(cArrow);
  sliceMesh = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ map: sliceTex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 }));
  root.add(sliceMesh);
  const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
  ptsObj = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xfff1c9, size: 0.45, transparent: true, opacity: 0.85, depthWrite: false }));
  root.add(ptsObj);
  sliceGeom();
  applyVisibility();
}

function sliceGeom() {
  const s = S.p.win, a = +$('sliceAxis').value, t = (num('slicePos') - 0.5) * s, h = s / 2;
  // corners in order (u0,v0) (u1,v0) (u1,v1) (u0,v1)
  const C = { 0: [[t, -h, -h], [t, h, -h], [t, h, h], [t, -h, h]], 1: [[-h, t, -h], [h, t, -h], [h, t, h], [-h, t, h]], 2: [[-h, -h, t], [h, -h, t], [h, h, t], [-h, h, t]] }[a];
  const g = sliceMesh.geometry;
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(C.flat()), 3));
  g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.attributes.position.needsUpdate = true;
  g.computeBoundingSphere();
}

function applyVisibility() {
  if (!atomMesh) return;
  atomMesh.visible = $('showAtoms').checked;
  bondLines.visible = $('showBonds').checked;
  sliceMesh.visible = $('showSlice').checked;
  isoGroup.visible = $('showIso').checked;
  ptsObj.visible = S.model === 'mc' && $('showPh').checked;
}

function field() {
  if (solver) return { T: solver.T, n: solver.n };
  return { T: mc.field(true), n: mc.bins };
}

function sliceData(F) {
  const { T, n } = F, a = +$('sliceAxis').value, s = num('slicePos');
  const [nx, ny, nz] = n;
  const pick = d => Math.min(n[d] - 1, Math.floor(s * n[d]));
  if (a === 2) { const k = pick(2), out = new Float64Array(nx * ny); for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) out[i + nx * j] = T[i + nx * (j + ny * k)]; return { a: out, w: nx, h: ny, xl: 'x', yl: 'y' }; }
  if (a === 1) { const j = pick(1), out = new Float64Array(nx * nz); for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) out[i + nx * k] = T[i + nx * (j + ny * k)]; return { a: out, w: nx, h: nz, xl: 'x', yl: 'z (heat flow)' }; }
  const i = pick(0), out = new Float64Array(ny * nz); for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) out[j + ny * k] = T[i + nx * (j + ny * k)]; return { a: out, w: ny, h: nz, xl: 'y', yl: 'z (heat flow)' };
}

function drawSliceTexture(sd, lo, hi) {
  sliceCanvas.width = sd.w; sliceCanvas.height = sd.h;
  const g = sliceCanvas.getContext('2d'), img = g.createImageData(sd.w, sd.h);
  for (let j = 0; j < sd.h; j++) for (let i = 0; i < sd.w; i++) {
    const c = cmap((sd.a[i + sd.w * j] - lo) / (hi - lo)), o = 4 * (i + sd.w * (sd.h - 1 - j));
    img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  sliceTex.magFilter = THREE.LinearFilter;
  sliceTex.needsUpdate = true;
}

const isoMats = [0.25, 0.5, 0.75].map(t => { const c = cmap(t); return new THREE.MeshStandardMaterial({ color: new THREE.Color(c[0] / 255, c[1] / 255, c[2] / 255), transparent: true, opacity: 0.5, side: THREE.DoubleSide, depthWrite: false, roughness: 0.5 }); });
function updateIso(F, lo, hi) {
  for (const m of [...isoGroup.children]) { isoGroup.remove(m); m.geometry.dispose(); }
  const s = S.p.win, n = F.n, nodes = cellsToNodes(F.T, n);
  const dims = n.map(v => v + 1), sp = n.map(v => s / v);
  [0.25, 0.5, 0.75].forEach((t, i) => {
    const tri = isosurface(nodes, dims, [-s / 2, -s / 2, -s / 2], sp, lo + t * (hi - lo));
    if (!tri.length) return;
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(tri, 3)); g.computeVertexNormals();
    isoGroup.add(new THREE.Mesh(g, isoMats[i]));
  });
}

const colW = new THREE.Color(0x7f97b5), colSe = new THREE.Color(0xb7d433), tmpC = new THREE.Color();
function updateAtoms(F, lo, hi) {
  if (!atomMesh || !atomMesh.visible) return;
  const s = S.p.win, byT = $('byTemp').checked;
  for (let i = 0; i < atoms.count; i++) {
    if (byT) {
      const f = [atoms.pos[3 * i] / s + 0.5, atoms.pos[3 * i + 1] / s + 0.5, atoms.pos[3 * i + 2] / s + 0.5];
      const c = cmap(0.1 + 0.9 * (sampleCells(F.T, F.n, f) - lo) / (hi - lo));
      tmpC.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
      if (atoms.el[i] === 1) tmpC.lerp(colSe, 0.12);
      atomMesh.setColorAt(i, tmpC);
    } else atomMesh.setColorAt(i, atoms.el[i] === 0 ? colW : colSe);
  }
  atomMesh.instanceColor.needsUpdate = true;
}

function updateParticles() {
  if (!mc || !ptsObj.visible) return;
  const s = S.p.win, arr = ptsObj.geometry.attributes.position.array, n = Math.min(4000, mc.n), L = mc.L;
  for (let i = 0; i < n; i++) {
    arr[3 * i] = (mc.px[i] / L[0] - 0.5) * s; arr[3 * i + 1] = (mc.py[i] / L[1] - 0.5) * s; arr[3 * i + 2] = (mc.pz[i] / L[2] - 0.5) * s;
  }
  ptsObj.geometry.setDrawRange(0, n);
  ptsObj.geometry.attributes.position.needsUpdate = true;
}

function profile(F) {
  const [nx, ny, nz] = F.n, out = [];
  for (let k = 0; k < nz; k++) { let a = 0; for (let j = 0; j < nx * ny; j++) a += F.T[j + nx * ny * k]; out.push(a / (nx * ny)); }
  return out;
}

function refreshVisuals(all) {
  const p = S.p, lo = Math.min(p.Th, p.Tc), hi = Math.max(p.Th, p.Tc);
  const F = field();
  const sd = sliceData(F);
  const levels = [0.2, 0.4, 0.6, 0.8].map(t => lo + t * (hi - lo));
  if (all || S.frame % 2 === 0) {
    drawSliceTexture(sd, lo, hi);
    heatmap($('slice2d'), sd.a, sd.w, sd.h, lo, hi, { levels, xl: sd.xl, yl: sd.yl, title: 'Slice: temperature (K) with isotherms', aspect: sd.w / sd.h });
  }
  if (all || S.frame % 3 === 0) updateAtoms(F, lo, hi);
  if ($('showIso').checked && (all || S.frame % 12 === 0)) updateIso(F, lo, hi);
  updateParticles();
  if (all || S.frame % 6 === 0) {
    const pr = profile(mc ? { T: mc.field(false), n: mc.bins } : F);
    const z = pr.map((_, k) => (k + 0.5) / pr.length);
    const ser = [{ x: z, y: pr, color: '#e8552f', label: mc ? 'Monte Carlo (time avg)' : 'mean over x, y' }];
    if (p.bc === 'slab') ser.push({ x: S.lim.zs, y: S.lim.prof, color: '#888', dash: [4, 4], label: p.kconst ? 'Fourier 1D (linear)' : 'Fourier 1D with k(T), exact' });
    lineChart($('profile'), ser, { title: 'Temperature profile along the heat flow', xl: 'z / L', yr: [lo, hi] });
  }
  if (all || S.frame % 10 === 0) stats(F);
}

function stats(F) {
  const p = S.p, rows = [], dT = p.Th - p.Tc, Lm = 10 ** num('size') * 1e-9;
  if (solver) {
    const [a, b] = solver.range();
    const Q = solver.midplaneFlux();
    rows.push(['Model time', fmtT(solver.time * 1e12)]);
    if (p.bc === 'slab') {
      const keff = Q / (solver.L[0] * solver.L[1]) * solver.L[2] / dT;
      rows.push(['k_eff measured', fmt(keff) + ' W/(m·K)'], ['Film limit ⟨n·K·n⟩', fmt(S.lim.film)], ['Rod limit ⟨1/(K⁻¹)zz⟩', fmt(S.lim.rod)]);
      S.hist.push([solver.time, keff]);
    } else rows.push(['Heat flow down through mid-plane', fmt(Math.abs(Q)) + ' W'], ['Mean heat flux', fmt(Math.abs(Q) / (solver.L[0] * solver.L[1])) + ' W/m²']);
    const over = Math.max(a < p.Tc ? p.Tc - a : 0, b > p.Th ? b - p.Th : 0);
    rows.push(['T min / max', fmt(a) + ' / ' + fmt(b) + ' K', over > 1e-3 ? 'warn' : ''],
      ['Explicit Δt', fmtT(solver.dtExplicit * 1e12)],
      ['Diffusion time L²C/k_zz', fmtT(Lm * Lm * p.C / K[2][2] * 1e12)],
      ['k∥ / k⊥ at T hot', fmt(kOfT(p.kr, p.nr, p.Th)) + ' / ' + fmt(kOfT(p.kz, p.nz, p.Th))],
      ['k∥ / k⊥ at T cold', fmt(kOfT(p.kr, p.nr, p.Tc)) + ' / ' + fmt(kOfT(p.kz, p.nz, p.Tc))],
      ['Knudsen number', S.kn.toPrecision(2), S.kn > 0.1 ? 'warn' : '']);
  } else {
    if (p.full) {
      const Kc = mc.Kc, ref = PH.data.kappa_phono3py[String(PH.data.temps.reduce((a, b) => Math.abs(b - mc.Tref) < Math.abs(a - mc.Tref) ? b : a))];
      rows.push(['Model time', fmtT(mc.time)], ['Bundles in flight', mc.n.toLocaleString()],
        ['k_eff measured', fmt(mc.kEff()) + ' W/(m·K)'], ['Bulk K_zz (mode sum)', fmt(mc.kBulkZZ())], ['Ballistic limit', fmt(mc.kBallistic())],
        ['Knudsen number', S.kn.toPrecision(2), S.kn > 0.1 ? 'warn' : ''],
        [`κ∥ / κ⊥ mode sum at ${mc.Tref} K`, fmt(Kc[0][0]) + ' / ' + fmt(Kc[2][2])],
        ['κ∥ / κ⊥ phono3py (nearest T)', fmt(ref[0]) + ' / ' + fmt(ref[1])],
        ['κ∥ / κ⊥ measured (300 K)', '40 / 2.45'],
        ['Phonon states sampled', mc.np.toLocaleString()], ['C at T_ref', fmt(mc.Ctot / 1e6) + ' MJ/(m³K)'],
        ['Averaging window', fmtT(mc.tAcc)]);
    } else
    rows.push(['Model time', fmtT(mc.time)], ['Bundles in flight', mc.n.toLocaleString()],
      ['k_eff measured', fmt(mc.kEff(p.C)) + ' W/(m·K)'], ['Bulk Fourier K_zz', fmt(mc.kBulkZZ(p.C))], ['Ballistic limit', fmt(mc.kBallistic(p.C))],
      ['Knudsen number', S.kn.toPrecision(2)], ['k used (mean T)', fmt(kOfT(p.kr, p.nr, (p.Th + p.Tc) / 2)) + ' / ' + fmt(kOfT(p.kz, p.nz, (p.Th + p.Tc) / 2))], ['Relaxation time τ', S.gp.tau.toFixed(2) + ' ps'], ['v cross-plane (fit)', S.gp.vc.toFixed(2) + ' km/s'],
      ['Averaging window', fmtT(mc.tAcc)]);
  }
  rows.push(['Atoms in window', atoms.count.toLocaleString()]);
  $('stats').innerHTML = rows.map(r => `<dt>${r[0]}</dt><dd class="${r[2] || ''}">${r[1]}</dd>`).join('');
  $('clock').textContent = 't = ' + fmtT(solver ? solver.time * 1e12 : mc.time);
}

function simulate() {
  const sp = +$('speed').value, t0 = performance.now();
  if (solver) {
    const acc = $('accel').checked, n = acc ? sp : sp * 8;
    for (let i = 0; i < n && performance.now() - t0 < 40; i++) solver.step(acc);
  } else {
    for (let i = 0; i < sp * 5 && performance.now() - t0 < 40; i++) mc.step();
    // restart the k_eff average once the transient has had time to pass
    const tR = mc.tab ? Math.max(3 * mc.L[2] / (0.3 * mc.vmax), 0.3 * (mc.L[2] * 1e-9) ** 2 / (mc.Klab[2][2] / mc.Ctot) * 1e12)
      : Math.max(3 * mc.L[2] / mc.mzn, 0.3 * mc.L[2] ** 2 / (mc.tau * mc.mzn ** 2 / 3));
    if (!S.mcReset && mc.time > tR) { mc.resetTallies(); S.mcReset = true; }
  }
}

// ---------------- computed phonon data ----------------
const PH = { data: null };
async function loadPhonons() {
  try {
    const r = await fetch('data/wse2_phonons.json');
    if (!r.ok) throw new Error(r.status);
    PH.data = await r.json();
    PH.bands = PH.data.bands;
    if (S.model === 'mc') rebuild(); else drawPhononPanels();
  } catch (e) {
    $('phData').value = 'gray'; $('phData').disabled = true;
    $('phInfo').textContent = 'Phonon data file could not be loaded (serve the folder over http); using the gray model.';
  }
}

function drawPhononPanels() {
  if (!PH.data || S.model !== 'mc' || !S.p?.full) return;
  // dispersion
  const B = PH.bands, cv = $('dispPlot'), { g, w, h } = fitCanvas(cv);
  g.clearRect(0, 0, w, h);
  const pad = { l: 40, r: 10, t: 22, b: 22 }, x1 = B.x[B.x.length - 1], fmax = 9.6;
  const X = x => pad.l + x / x1 * (w - pad.l - pad.r), Y = f => h - pad.b - f / fmax * (h - pad.t - pad.b);
  const ink = getComputedStyle(document.body).color;
  g.font = '11px system-ui, sans-serif'; g.fillStyle = ink; g.textAlign = 'left';
  g.fillText('Phonon dispersion (MACE-OMat-0 + D3), THz', pad.l, 13);
  g.strokeStyle = 'rgba(128,128,128,.45)'; g.lineWidth = 1;
  B.ticks.forEach((t, i) => { g.beginPath(); g.moveTo(X(t), pad.t); g.lineTo(X(t), h - pad.b); g.stroke(); g.textAlign = 'center'; g.fillText(B.labels[i], X(t), h - 6); });
  g.textAlign = 'right'; [0, 3, 6, 9].forEach(f => g.fillText(f, pad.l - 4, Y(f) + 4));
  const nb = B.f[0].length;
  for (let b = 0; b < nb; b++) {
    g.strokeStyle = b < 3 ? '#e8552f' : b < 6 ? '#e8a32f' : '#7f97b5'; g.lineWidth = 1.4;
    g.beginPath();
    B.x.forEach((x, i) => { const px = X(x), py = Y(B.f[i][b]); (i === 0 || B.x[i] === B.x[i - 1]) ? g.moveTo(px, py) : g.lineTo(px, py); });
    g.stroke();
  }
  // cumulative kappa vs MFP
  const tab = modeTable(PH.data, 0.5 * (S.p.Th + S.p.Tc)), sp = mfpSpectrum(tab);
  const lx = sp.L.map(v => Math.min(4, Math.max(-1, Math.log10(Math.max(1e-3, v)))));
  const Lnm = 10 ** num('size');
  lineChart($('mfpPlot'), [
    { x: lx, y: sp.P, color: '#e8552f', label: 'κ∥ ' + fmt(sp.kp) },
    { x: lx, y: sp.Z, color: '#3d8bfd', label: 'κ⊥ ' + fmt(sp.kz) },
    { x: [Math.log10(Lnm), Math.log10(Lnm)], y: [0, 1], color: '#888', dash: [3, 3], label: 'L' },
  ], { title: 'Cumulative κ vs phonon mean free path', xl: 'Λ (nm)', yr: [0, 1], logTicksX: true, xr: [-1, 4] });
}

// ---------------- crystal controls ----------------
$('plane').addEventListener('change', () => { $('hklRow').hidden = $('plane').value !== 'custom'; rebuild(); });
['h', 'k', 'l', 'bc', 'lateral', 'kr', 'kz', 'Th', 'Tc', 'Cv', 'va', 'grid', 'kmodel', 'nr', 'nz', 'eps', 'phData'].forEach(id => $(id).addEventListener('change', () => { S.mcReset = false; rebuild(); }));
$('size').addEventListener('input', () => { $('sizeOut').textContent = fmtL(10 ** num('size')); });
$('eps').addEventListener('input', () => { $('epsOut').textContent = (+$('eps').value).toFixed(1) + '%'; });
$('size').addEventListener('change', () => { S.mcReset = false; rebuild(); });
$('spec').addEventListener('input', () => { $('specOut').textContent = num('spec').toFixed(2); if (mc) { mc.spec = num('spec'); mc.resetTallies(); } });
$('speed').addEventListener('input', () => { $('speedOut').textContent = $('speed').value; });
$('win').addEventListener('change', () => { S.p = params(); buildScene(S.p); refreshVisuals(true); });
$('win').addEventListener('input', () => { $('winOut').textContent = (num('win') / 10).toFixed(1) + ' nm'; });
['showAtoms', 'showBonds', 'showIso', 'showSlice', 'showPh', 'byTemp'].forEach(id => $(id).addEventListener('change', () => { applyVisibility(); refreshVisuals(true); }));
['sliceAxis', 'slicePos'].forEach(id => $(id).addEventListener('input', () => { sliceGeom(); refreshVisuals(true); }));
document.querySelectorAll('#model button').forEach(b => b.addEventListener('click', () => {
  S.model = b.dataset.v; S.mcReset = false;
  document.querySelectorAll('#model button').forEach(x => x.setAttribute('aria-pressed', x === b));
  
  rebuild();
}));
$('play').addEventListener('click', () => { S.running = !S.running; $('play').textContent = S.running ? 'Pause' : 'Play'; $('play').setAttribute('aria-pressed', S.running); });
$('reset').addEventListener('click', () => { S.mcReset = false; rebuild(); });

// ---------------- export ----------------
function save(name, text) {
  try { navigator.clipboard?.writeText(text).catch(() => {}); } catch (e) { /* ignore */ }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  a.download = name; document.body.appendChild(a); a.click(); a.remove();
  showErr(`Saved ${name} (also copied to the clipboard in case downloads are blocked).`);
}
$('exXYZ').addEventListener('click', () => {
  const F = field(), s = S.p.win, lines = [atoms.count, `WSe2 plane (${S.p.hkl.join(' ')}) lab frame, Angstrom; column 5 = temperature K`];
  for (let i = 0; i < atoms.count; i++) {
    const x = atoms.pos[3 * i], y = atoms.pos[3 * i + 1], z = atoms.pos[3 * i + 2];
    lines.push(`${atoms.el[i] ? 'Se' : 'W'} ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${sampleCells(F.T, F.n, [x / s + 0.5, y / s + 0.5, z / s + 0.5]).toFixed(3)}`);
  }
  save('wse2_supercell.xyz', lines.join('\n'));
});
$('exCIF').addEventListener('click', () => save('wse2_2H.cif', cifText()));
$('exVTK').addEventListener('click', () => {
  const F = field(), [nx, ny, nz] = F.n, L = 10 ** num('size'), h = [L / nx, L / ny, L / nz];
  const head = `# vtk DataFile Version 3.0\nWSe2 temperature, plane (${S.p.hkl.join(' ')}), lengths in nm\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS ${nx} ${ny} ${nz}\nORIGIN ${h[0] / 2} ${h[1] / 2} ${h[2] / 2}\nSPACING ${h.join(' ')}\nPOINT_DATA ${nx * ny * nz}\nSCALARS temperature float 1\nLOOKUP_TABLE default\n`;
  save('wse2_temperature.vtk', head + Array.from(F.T, v => v.toFixed(4)).join('\n'));
});

// ============================================================
// Surfaces over finite fields
// ============================================================
const FV = viewer($('viewFF'));
const PRIMES = primesUpTo(61).filter(q => q > 2);
$('ffP').max = PRIMES.length - 1;
const FF = { ready: false, running: true, poly: null, G: null, u: null, t: 0, hist: [] };
const ffGroup = new THREE.Group(); FV.scene.add(ffGroup);

// The bridge: physical descriptors (crystal tab + descriptor temperature) -> rational parameters r, k, s
function bridgeDesc(T, eps) {
  const p = S.p;
  return descriptors({ kr: p.kr, kz: p.kz, nr: p.nr, nz: p.nz }, T ?? +$('bT').value, eps ?? p.eps);
}
function ffEnv(desc) { return { ...bridgeEnv(desc, +$('bDig').value), t: Math.round(num('ffT')) || 0 }; }
const isBridge = () => $('ffPoly').value.replace(/\s+/g, '') === BRIDGE_TEMPLATE.replace(/\s+/g, '');
function polyMod(src, E, q) {
  try { return parsePoly(src, E, q); } catch (e) { if (e instanceof BadPrime) return null; throw e; }
}

function ffRebuild() {
  FF.ready = true;
  const src = $('ffPoly').value;
  const desc = bridgeDesc(), E = ffEnv(desc);
  let poly;
  try { poly = parsePoly(src, E); }
  catch (e) { $('ffInfo').textContent = 'Formula error: ' + e.message; return; }
  const info = polyInfo(poly);
  FF.src = src; FF.E = E; FF.desc = desc; FF.info = info;
  const kind = info.homogeneous ? (info.degree === 4 ? 'Quartic in P³: a K3 surface wherever it is smooth.' : `Homogeneous of degree ${info.degree} in P³${info.degree < 4 ? ' (not K3)' : ' (general type, not K3)'}.`) : 'Not homogeneous: counted as an affine surface in A³ (w = 1).';
  $('ffInfo').textContent = kind + ' Letters r, k, s are the bridge parameters; t is the free parameter below.';
  const maxP = Math.min(151, Math.max(5, Math.round(num('ffMax')) || 61));
  const primes = primesUpTo(maxP).filter(q => q > 2);
  FF.series = primes.map(q => {
    const pq = polyMod(src, E, q);
    if (!pq) return { p: q, den: true };
    const r = countPoints(pq, q);
    return { p: q, N: r.count, sing: r.singular, ap: r.projective ? frobeniusTrace(r.count, q) : NaN };
  });
  FF.pred = isBridge() ? predictedBad(E, primes) : null;
  bridgeBox();
  ffPrime();
  clearTimeout(FF.sweepT);
  FF.sweep = null; drawSweep();
  FF.sweepT = setTimeout(computeSweep, 60);
}

function bridgeBox() {
  const d = FF.desc, E = FF.E, rows = [
    ['Stacking ratio r = c/a', d.r.toFixed(4), ratStr(E.r)],
    [`Anisotropy k = k∥/k⊥ at ${d.T} K`, d.k.toFixed(3), ratStr(E.k)],
    [`Strain s = 1 + ε (ε = ${(d.eps * 100).toFixed(1)}%)`, d.s.toFixed(3), ratStr(E.s)],
  ];
  let html = '<table>' + rows.map(r => `<tr><td>${r[0]}</td><td>${r[1]}<br><span class="hint">${r[2]}</span></td></tr>`).join('') + '</table>';
  if (isBridge()) {
    const D = discriminant(E), Dv = Number(D.num) / Number(D.den);
    const pred = [...FF.pred.entries()].filter(([q, why]) => !why.startsWith('p divides a den')).map(([q]) => q);
    const det = FF.series.filter(x => x.sing).map(x => x.p);
    const missed = pred.filter(q => !det.includes(q));
    html += `<div class="eq">X: x⁴ + y⁴ + (${ratStr(E.r)}) z⁴ + (${ratStr(E.k)}) w⁴ − 4·(${ratStr(E.s)})·xyzw = 0</div>` +
      `<table><tr><td>Δ = s⁴ − r·k</td><td>${Dv.toPrecision(5)}</td></tr>` +
      `<tr><td>Over ℂ</td><td>${D.num === 0n ? '<b style="color:var(--accent)">singular (s⁴ = rk)</b>' : 'smooth K3'}</td></tr>` +
      `<tr><td>Bad primes predicted by Δ</td><td>${pred.join(', ') || 'none'}</td></tr>` +
      `<tr><td>Singular Fₚ-points found at</td><td>${det.join(', ') || 'none'}</td></tr>` +
      `<tr><td>Lost to denominators</td><td>2, 5</td></tr></table>` +
      (missed.length ? `<p class="hint">At p = ${missed.join(', ')} the singular points are not defined over Fₚ itself (they need 4th roots), so the point search cannot see them; Δ still flags them.</p>` : '');
  }
  $('bridgeBox').innerHTML = html;
}

// Fingerprint matrix: rows = members of the family along the sweep, columns = primes, cell = a_p/p
function computeSweep() {
  const kind = $('sweep').value, maxP = +$('sweepP').value;
  const primes = primesUpTo(maxP).filter(q => q > 2);
  const vals = kind === 'eps' ? Array.from({ length: 11 }, (_, i) => (i - 5) / 100) : Array.from({ length: 10 }, (_, i) => 100 + 100 * i);
  const rows = vals.map(v => {
    const desc = kind === 'eps' ? bridgeDesc(undefined, v) : bridgeDesc(v);
    const E = ffEnv(desc);
    const cells = primes.map(q => {
      const pq = polyMod(FF.src, E, q);
      if (!pq) return { den: true };
      const r = countPoints(pq, q);
      return { v: frobeniusTrace(r.count, q) / q, sing: r.singular > 0 };
    });
    return { v, desc, cells, obs: kind === 'eps' ? desc.r : desc.k };
  });
  FF.sweep = { kind, primes, rows };
  drawSweep();
}

function drawSweep() {
  const cv = $('fpPlot'), { g, w, h } = fitCanvas(cv);
  g.clearRect(0, 0, w, h);
  const ink = getComputedStyle(document.body).color;
  g.font = '11px system-ui, sans-serif'; g.fillStyle = ink;
  g.fillText('Fingerprint aₚ/p: family members (rows) × primes', 8, 13);
  const SW = FF.sweep;
  if (!SW) { g.fillText('Computing…', 8, 34); return; }
  const pad = { l: 46, r: 58, t: 30, b: 22 };
  const nr = SW.rows.length, nc = SW.primes.length;
  const cw = (w - pad.l - pad.r) / nc, ch = (h - pad.t - pad.b) / nr;
  let m = 1; for (const r of SW.rows) for (const c of r.cells) if (!c.den && isFinite(c.v)) m = Math.max(m, Math.abs(c.v));
  const div = t => { // diverging: blue - near-white - orange
    const a = Math.max(-1, Math.min(1, t));
    const lo = [61, 139, 253], mid = [236, 234, 230], hi = [232, 85, 47], e = a < 0 ? lo : hi, f = Math.abs(a);
    return `rgb(${mid.map((v, i) => Math.round(v + f * (e[i] - v))).join(',')})`;
  };
  SW.rows.forEach((r, i) => {
    const y = pad.t + i * ch;
    r.cells.forEach((c, j) => {
      const x = pad.l + j * cw;
      if (c.den) { g.fillStyle = 'rgba(128,128,128,.35)'; g.fillRect(x, y, cw - 1, ch - 1); return; }
      g.fillStyle = div(c.v / m); g.fillRect(x, y, cw - 1, ch - 1);
      if (c.sing) { g.fillStyle = '#111'; g.beginPath(); g.arc(x + cw / 2, y + ch / 2, Math.min(cw, ch) / 5, 0, 7); g.fill(); }
    });
    g.fillStyle = ink; g.textAlign = 'right';
    g.fillText(SW.kind === 'eps' ? (r.v * 100).toFixed(0) + '%' : r.v + ' K', pad.l - 4, y + ch / 2 + 4);
    g.textAlign = 'left';
    g.fillText((SW.kind === 'eps' ? '' : '') + r.obs.toFixed(SW.kind === 'eps' ? 3 : 2), w - pad.r + 4, y + ch / 2 + 4);
  });
  g.textAlign = 'center';
  SW.primes.forEach((q, j) => g.fillText(q, pad.l + (j + 0.5) * cw, h - pad.b + 13));
  g.fillText(SW.kind === 'eps' ? 'c/a' : 'k∥/k⊥', w - pad.r / 2, h - pad.b + 13);
  g.textAlign = 'left';
  g.fillText(`scale ±${m.toFixed(1)}  ● singular mod p  grey: p | denominator`, 8, 25);
}

function ffPrime() {
  const p = PRIMES[+$('ffP').value];
  $('pOut').textContent = p;
  FF.p = p;
  const pq = polyMod(FF.src, FF.E, p);
  const r = pq ? countPoints(pq, p, { collect: true }) : { count: NaN, affine: 0, atInf: 0, singular: 0, pts: [], projective: true, den: true };
  FF.r = r;
  FF.G = buildGraph(r.pts);
  FF.lam2 = null;
  setTimeout(() => { FF.lam2 = spectralGap(FF.G, 1200); ffStats(); }, 30);
  // scene
  for (const o of [...ffGroup.children]) { ffGroup.remove(o); o.geometry?.dispose(); }
  const n = FF.G.n, c = (p - 1) / 2;
  const pts = r.pts;
  FF.mesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshStandardMaterial({ roughness: 0.5 }), Math.max(1, n));
  const M = new THREE.Matrix4(), rad = Math.max(0.16, 0.35 - p / 400);
  for (let v = 0; v < n; v++) {
    M.makeScale(rad, rad, rad).setPosition(pts[3 * v] - c, pts[3 * v + 2] - c, pts[3 * v + 1] - c);
    FF.mesh.setMatrixAt(v, M); FF.mesh.setColorAt(v, new THREE.Color(0.5, 0.5, 0.5));
  }
  FF.mesh.count = n;
  ffGroup.add(FF.mesh);
  const ep = [];
  for (let v = 0; v < n; v++) for (let e = FF.G.off[v]; e < FF.G.off[v + 1]; e++) {
    const u = FF.G.nbr[e]; if (u < v) continue;
    ep.push(pts[3 * v] - c, pts[3 * v + 2] - c, pts[3 * v + 1] - c, pts[3 * u] - c, pts[3 * u + 2] - c, pts[3 * u + 1] - c);
  }
  const eg = new THREE.BufferGeometry(); eg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ep), 3));
  ffGroup.add(new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x6b7078, transparent: true, opacity: 0.35 })));
  ffGroup.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(p - 1, p - 1, p - 1)), new THREE.LineBasicMaterial({ color: 0x55585e })));
  FV.camera.position.set(1.5 * p, 1.1 * p, 1.7 * p); FV.controls.target.set(0, 0, 0);
  ffSeed();
  ffPlots();
}

function ffSeed() {
  const G = FF.G, n = G.n, mode = $('ffSeed').value;
  FF.u = new Float64Array(n); FF.t = 0; FF.hist = [];
  FF.fixed = null;
  if (!n) return;
  if (mode === 'one') {
    // seed a vertex of the largest connected component
    const sz = new Map(); for (const c of G.comp) sz.set(c, (sz.get(c) || 0) + 1);
    const big = [...sz.entries()].sort((a, b) => b[1] - a[1])[0][0];
    FF.u[G.comp.indexOf(big)] = sz.get(big);
  }
  else if (mode === 'random') for (let v = 0; v < n; v++) FF.u[v] = Math.random();
  else { FF.fixed = new Uint8Array(n); for (let v = 0; v < n; v++) if (FF.r.pts[3 * v] === 0) { FF.fixed[v] = 1; FF.u[v] = 1; } }
  FF.y = new Float64Array(n);
  ffColor();
}

function ffDist() {
  // L2 distance to the equilibrium (component means; for held-hot seeds, to the current state's change rate)
  const G = FF.G, u = FF.u, n = G.n, sums = new Float64Array(G.ncomp), cnt = new Float64Array(G.ncomp);
  for (let v = 0; v < n; v++) { sums[G.comp[v]] += u[v]; cnt[G.comp[v]]++; }
  let d = 0; for (let v = 0; v < n; v++) { const m = sums[G.comp[v]] / cnt[G.comp[v]]; d += (u[v] - m) ** 2; }
  return Math.sqrt(d);
}

function ffStep() {
  const G = FF.G; if (!G || !G.n || !G.maxDeg) return;
  const dt = 0.5 / G.maxDeg, sp = +$('ffSpeed').value;
  for (let s = 0; s < sp; s++) {
    laplacian(G, FF.u, FF.y);
    for (let v = 0; v < G.n; v++) if (!FF.fixed || !FF.fixed[v]) FF.u[v] -= dt * FF.y[v];
    FF.t += dt;
  }
  if (!FF.fixed) { const d = ffDist(); if (!FF.hist.length || d > 1e-7 * FF.hist[0][1]) FF.hist.push([FF.t, d]); }
}

function ffColor() {
  if (!FF.mesh || !FF.G.n) return;
  let hi = 0; for (const v of FF.u) hi = Math.max(hi, v);
  const col = new THREE.Color();
  for (let v = 0; v < FF.G.n; v++) { const c = cmap(0.08 + 0.92 * FF.u[v] / (hi || 1)); col.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace); FF.mesh.setColorAt(v, col); }
  FF.mesh.instanceColor.needsUpdate = true;
}

function ffPlots() {
  const s = (FF.series || []).filter(d => !d.den);
  const good = s.filter(d => !d.sing), bad = s.filter(d => d.sing);
  const quartic = FF.info?.homogeneous && FF.info.degree === 4;
  const P = s.map(d => d.p), pmax = Math.max(5, ...P);
  const ser = [
    { x: good.map(d => d.p), y: good.map(d => d.ap), color: '#e8552f', dots: true, label: 'aₚ' },
    { x: bad.map(d => d.p), y: bad.map(d => d.ap), color: '#3d8bfd', dots: true, label: bad.length ? 'singular mod p' : '' },
  ];
  if (quartic) ser.push({ x: [0, pmax], y: [0, 22 * pmax], color: 'rgba(150,150,150,.8)', dash: [4, 4], label: '±22p' }, { x: [0, pmax], y: [0, -22 * pmax], color: 'rgba(150,150,150,.8)', dash: [4, 4] });
  const amax = Math.max(1, ...s.map(d => Math.abs(d.ap)).filter(isFinite));
  lineChart($('apPlot'), ser, { title: 'Frobenius trace aₚ = #X(Fₚ) − (p² + 1)', xl: 'p', xr: [0, pmax], yr: quartic ? [-Math.min(22 * pmax, 1.25 * amax + 22), Math.min(22 * pmax, 1.25 * amax + 22)] : undefined });
  const h = FF.hist;
  if (FF.fixed) lineChart($('mixPlot'), [{ x: [0, 1], y: [NaN, NaN], color: '#888' }], { title: 'Held-hot plane: no decay curve (the steady state is not uniform)' });
  else {
    const ser = [{ x: h.map(d => d[0]), y: h.map(d => d[1]), color: '#e8552f', label: '‖u − ū‖' }];
    if (FF.lam2 && h.length) ser.push({ x: h.map(d => d[0]), y: h.map(d => h[0][1] * Math.exp(-FF.lam2 * d[0])), color: '#888', dash: [4, 4], label: 'e^(−λ₂t)' });
    const ys = h.map(d => d[1]).filter(v => v > 0);
    lineChart($('mixPlot'), ser, { title: 'Distance to equilibrium (log scale)', xl: 'time', logy: true, yr: ys.length ? [Math.max(1e-6, Math.min(...ys)), Math.max(...ys)] : [1e-3, 1] });
  }
  // top view: hottest point on each vertical line
  const p = FF.p, a = new Float64Array(p * p).fill(NaN), pts = FF.r.pts || [];
  for (let v = 0; v < FF.G.n; v++) { const k = pts[3 * v] + p * pts[3 * v + 1]; a[k] = isNaN(a[k]) ? FF.u[v] : Math.max(a[k], FF.u[v]); }
  let hi = 0; for (const v of a) if (v > hi) hi = v;
  heatmap($('ffSlice'), a, p, p, 0, hi || 1, { pixelated: true, xl: 'x ∈ Fₚ', yl: 'y ∈ Fₚ', title: 'Top view: hottest point above each (x, y)' });
}

function ffStats() {
  const r = FF.r, G = FF.G, p = FF.p;
  if (r.den) {
    $('ffStats').innerHTML = `<dt>p = ${p}</dt><dd class="warn">p divides a denominator of r, k or s, so X is not defined over Fₚ</dd>`;
    $('ffClock').textContent = `p = ${p}`;
    return;
  }
  const rows = [
    [r.projective ? 'Nₚ = #X(Fₚ)' : '#X(Fₚ) affine', r.count.toLocaleString()],
    ...(r.projective ? [['affine (w = 1) / at infinity', r.affine + ' / ' + r.atInf], ['aₚ = Nₚ − (p² + 1)', frobeniusTrace(r.count, p).toLocaleString()], ['Weil bound 22p', (22 * p).toLocaleString()], ['aₚ / p', fmt(frobeniusTrace(r.count, p) / p)]] : []),
    ['Singular Fₚ-points', r.singular, r.singular ? 'warn' : ''],
    ['Graph vertices / edges', G.n + ' / ' + G.edges], ['Connected components', G.ncomp], ['Max degree', G.maxDeg],
    ['Spectral gap λ₂ (largest comp.)', FF.lam2 == null ? '…' : fmt(FF.lam2)],
    ['Heat time', fmt(FF.t)],
  ];
  $('ffStats').innerHTML = rows.map(x => `<dt>${x[0]}</dt><dd class="${x[2] || ''}">${x[1]}</dd>`).join('');
  $('ffClock').textContent = `p = ${p}, t = ${fmt(FF.t)}`;
}

$('ffFam').addEventListener('change', () => { const v = $('ffFam').value; if (v !== 'custom') $('ffPoly').value = v === 'bridge' ? BRIDGE_TEMPLATE : v; ffRebuild(); });
['ffPoly', 'ffT', 'ffMax', 'bT', 'bDig'].forEach(id => $(id).addEventListener('change', ffRebuild));
$('bT').addEventListener('input', () => { $('bTOut').textContent = $('bT').value + ' K'; });
['sweep', 'sweepP'].forEach(id => $(id).addEventListener('change', () => { FF.sweep = null; drawSweep(); setTimeout(computeSweep, 30); }));
$('ffP').addEventListener('input', () => { $('pOut').textContent = PRIMES[+$('ffP').value]; });
$('ffP').addEventListener('change', ffPrime);
$('ffSeed').addEventListener('change', ffSeed);
$('ffReset').addEventListener('click', ffSeed);
$('ffSpeed').addEventListener('input', () => { $('ffSpeedOut').textContent = $('ffSpeed').value; });
$('ffPlay').addEventListener('click', () => { FF.running = !FF.running; $('ffPlay').textContent = FF.running ? 'Pause' : 'Play'; });
$('ffCSV').addEventListener('click', () => save('point_counts.csv', 'p,count,t_p_over_p,singular_points\n' + (FF.series || []).map(d => `${d.p},${d.N},${d.tp},${d.sing}`).join('\n')));

// ============================================================
// main loop
// ============================================================
function loop() {
  requestAnimationFrame(loop);
  if (activeTab === 'crystal' && (solver || mc)) {
    if (S.running) { simulate(); S.frame++; refreshVisuals(false); }
    V.render();
  } else if (activeTab === 'ff' && FF.G) {
    if (FF.running) { ffStep(); FF.frame = (FF.frame || 0) + 1; ffColor(); if (FF.frame % 8 === 0) { ffPlots(); ffStats(); } }
    FV.render();
  }
}

rebuild();
V.resize();
loop();
loadPhonons();
