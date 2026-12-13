// Mode-resolved (non-gray) deviational Monte Carlo driven by a computed phonon dataset.
// Data (data/wse2_phonons.json): irreducible q-points of a Γ-centred mesh, for each mode its
// frequency ν (THz), group velocity v (km/s = nm/ps, crystal Cartesian frame), anharmonic +
// isotope linewidths Γ(T) from phono3py (τ = 1 / (4πΓ)), and the Cartesian point-group operations.
// Each (mode, operation) pair is one phonon state of the star of q.
//
// Linearised deviational energy-bundle scheme (Péraud & Hadjiconstantinou 2011) about T_ref:
//  * the hot wall emits states with probability ∝ C_λ (v_λ·n)⁺; both walls absorb;
//  * each state relaxes with probability 1 − exp(−dt/τ_λ) per step and is redrawn ∝ C_λ/τ_λ
//    (relaxation-time approximation; this conserves energy);
//  * side walls: diffuse re-emission ∝ C_λ (v_λ·n)⁺, or specular with probability p, mapped onto
//    the symmetry-equivalent state whose velocity is the mirror image;
//  * ΔT in a bin = (deviational energy density) / C, and κ_eff = q L / ΔT.

const HK = 47.99243; // h/k_B in K/THz
const KB = 1.380649e-23;

export function modeHeatCapacity(nu, T) { // J/K per mode
  const x = HK * nu / T;
  if (x > 60) return 0;
  const e = Math.exp(x);
  return KB * x * x * e / ((e - 1) * (e - 1));
}

function interpT(temps, arr, T) {
  if (T <= temps[0]) return arr[0];
  for (let i = 1; i < temps.length; i++) if (T <= temps[i]) {
    const f = (T - temps[i - 1]) / (temps[i] - temps[i - 1]);
    return arr[i - 1] + f * (arr[i] - arr[i - 1]);
  }
  return arr[arr.length - 1];
}

// Mode table at temperature T in the crystal frame (no orientation yet).
export function modeTable(D, T) {
  const ti = D.temps;
  const nq = D.freq_THz.length, nb = D.freq_THz[0].length;
  const Nq = D.weights.reduce((a, b) => a + b, 0);
  const a = D.cell_A;
  const Vcell = Math.abs(a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) * 1e-30;
  const VN = Vcell * Nq; // m³
  const modes = [];
  let Ctot = 0;
  for (let q = 0; q < nq; q++) for (let b = 0; b < nb; b++) {
    const nu = D.freq_THz[q][b];
    if (nu < 0.05) continue; // acoustic modes at Γ carry no heat
    const g = interpT(ti, ti.map((_, k) => D.gamma_THz[k][q][b]), T) + (D.gamma_iso_THz.length ? D.gamma_iso_THz[q][b] : 0);
    if (!(g > 0)) continue;
    const tau = 1 / (4 * Math.PI * g); // ps
    const C = modeHeatCapacity(nu, T) * D.weights[q] / VN; // J/(m³K) contributed by the star
    const v = D.v_kms[q][b];
    modes.push({ nu, tau, C, v, q, b, vmag: Math.hypot(v[0], v[1], v[2]) });
    Ctot += C;
  }
  return { modes, Ctot, VN, ops: D.rot_cart };
}

// κ tensor (W/mK) in the crystal frame from the mode sum, star-averaged with the point group.
export function kappaCrystal(tab) {
  const K = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], no = tab.ops.length;
  for (const m of tab.modes) for (const R of tab.ops) {
    const v = [0, 1, 2].map(i => R[i][0] * m.v[0] + R[i][1] * m.v[1] + R[i][2] * m.v[2]);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) K[i][j] += m.C * v[i] * v[j] * 1e6 * m.tau * 1e-12 / no;
  }
  return K;
}

// Cumulative κ∥, κ⊥ versus mean free path Λ = |v| τ (nm).
export function mfpSpectrum(tab) {
  const rows = tab.modes.map(m => {
    const par = 0.5 * (m.v[0] ** 2 + m.v[1] ** 2), perp = m.v[2] ** 2; // star average of uniaxial components
    return { L: m.vmag * m.tau, kp: m.C * par * 1e6 * m.tau * 1e-12, kz: m.C * perp * 1e6 * m.tau * 1e-12 };
  }).filter(r => r.L > 0).sort((a, b) => a.L - b.L);
  let sp = 0, sz = 0;
  const L = [], P = [], Z = [];
  for (const r of rows) { sp += r.kp; sz += r.kz; L.push(r.L); P.push(sp); Z.push(sz); }
  return { L, P: P.map(v => v / (sp || 1)), Z: Z.map(v => v / (sz || 1)), kp: sp, kz: sz };
}

function cumTable(w) {
  const c = new Float64Array(w.length);
  let s = 0;
  for (let i = 0; i < w.length; i++) { s += w[i]; c[i] = s; }
  return { c, s };
}
function draw(t) {
  const r = Math.random() * t.s, c = t.c;
  let lo = 0, hi = c.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (c[m] < r) lo = m + 1; else hi = m; }
  return lo;
}

export class PhononFullMC {
  constructor(o) {
    this.L = o.L; this.Th = o.Th; this.Tc = o.Tc;
    this.Tref = 0.5 * (o.Th + o.Tc);
    this.spec = o.spec ?? 0; this.lateral = o.lateral || 'adiabatic';
    this.cap = o.maxParticles || 30000;
    this.bins = o.bins || [12, 12, 24];
    const tab = modeTable(o.data, this.Tref);
    this.tab = tab;
    const R = o.R, ops = tab.ops, no = ops.length, nm = tab.modes.length, np = nm * no;
    this.np = np;
    this.vx = new Float32Array(np); this.vy = new Float32Array(np); this.vz = new Float32Array(np);
    this.pS = new Float32Array(np);
    const Cw = new Float64Array(np), tauA = new Float64Array(np);
    let vmax = 0;
    for (let m = 0; m < nm; m++) {
      const md = tab.modes[m];
      for (let k = 0; k < no; k++) {
        const Rk = ops[k], i = m * no + k;
        const vc = [0, 1, 2].map(d => Rk[d][0] * md.v[0] + Rk[d][1] * md.v[1] + Rk[d][2] * md.v[2]);
        const vl = [0, 1, 2].map(d => R[d][0] * vc[0] + R[d][1] * vc[1] + R[d][2] * vc[2]);
        this.vx[i] = vl[0]; this.vy[i] = vl[1]; this.vz[i] = vl[2];
        Cw[i] = md.C / no; tauA[i] = md.tau;
        vmax = Math.max(vmax, md.vmag);
      }
    }
    this.vmax = vmax;
    const hmin = Math.min(...this.L.map((l, i) => l / this.bins[i]));
    this.dt = 0.5 * hmin / vmax;
    for (let i = 0; i < np; i++) this.pS[i] = 1 - Math.exp(-this.dt / tauA[i]);
    // sampling tables
    const wz = new Float64Array(np), wsc = new Float64Array(np);
    const wall = [new Float64Array(np), new Float64Array(np), new Float64Array(np), new Float64Array(np)];
    for (let i = 0; i < np; i++) {
      wz[i] = Cw[i] * Math.max(0, this.vz[i]);
      wsc[i] = Cw[i] / tauA[i];
      wall[0][i] = Cw[i] * Math.max(0, this.vx[i]); wall[1][i] = Cw[i] * Math.max(0, -this.vx[i]);
      wall[2][i] = Cw[i] * Math.max(0, this.vy[i]); wall[3][i] = Cw[i] * Math.max(0, -this.vy[i]);
    }
    this.tEmit = cumTable(wz); this.tScat = cumTable(wsc); this.tWall = wall.map(cumTable);
    // mirror maps for specular side walls (same mode, mirrored velocity); -1 if no such state
    const mirror = (flipX) => {
      const out = new Int32Array(np).fill(-1);
      for (let m = 0; m < nm; m++) for (let k = 0; k < no; k++) {
        const i = m * no + k, tx = flipX ? -this.vx[i] : this.vx[i], ty = flipX ? this.vy[i] : -this.vy[i], tz = this.vz[i];
        let best = -1, bd = 1e9;
        for (let k2 = 0; k2 < no; k2++) {
          const j = m * no + k2, d = (this.vx[j] - tx) ** 2 + (this.vy[j] - ty) ** 2 + (this.vz[j] - tz) ** 2;
          if (d < bd) { bd = d; best = j; }
        }
        if (bd < 1e-6 * (tab.modes[m].vmag ** 2 + 1e-9)) out[i] = best;
      }
      return out;
    };
    this.mirX = mirror(true); this.mirY = mirror(false);
    // bundle energy and emission rate
    const dT = this.Th - this.Tc;
    const Vdom = this.L[0] * this.L[1] * this.L[2] * 1e-27; // m³
    this.Ctot = tab.Ctot;
    this.eps = tab.Ctot * Math.abs(dT) * Vdom / (0.5 * this.cap); // J per bundle (sign carried by dT)
    this.sign = Math.sign(dT) || 1;
    this.flux = Math.abs(dT) * this.tEmit.s * 1e3; // W/m² (v in km/s -> m/s)
    this.Kc = kappaCrystal(tab);
    this.Klab = [0, 1, 2].map(i => [0, 1, 2].map(j => {
      let s = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += R[i][a] * this.Kc[a][b] * R[j][b];
      return s;
    }));
    // state
    this.px = new Float32Array(this.cap); this.py = new Float32Array(this.cap); this.pz = new Float32Array(this.cap);
    this.st = new Int32Array(this.cap);
    this.n = 0; this.carry = 0;
    this.nb = this.bins[0] * this.bins[1] * this.bins[2];
    this.acc = new Float64Array(this.nb); this.ema = new Float64Array(this.nb);
    this.samples = 0; this.crossNet = 0; this.time = 0; this.tAcc = 0;
    this.scatCount = 0;
  }

  step() {
    const { L, dt } = this;
    const A = L[0] * L[1] * 1e-18, dts = dt * 1e-12;
    const want = this.flux * A * dts / this.eps + this.carry;
    const k = Math.floor(want); this.carry = want - k;
    for (let c = 0; c < k && this.n < this.cap; c++) {
      const i = this.n++, s = draw(this.tEmit);
      this.st[i] = s;
      this.px[i] = Math.random() * L[0]; this.py[i] = Math.random() * L[1];
      this.pz[i] = Math.max(1e-6, this.vz[s] * Math.random() * dt);
    }
    const zMid = L[2] / 2, per = this.lateral === 'periodic';
    for (let i = 0; i < this.n; i++) {
      let s = this.st[i];
      let x = this.px[i] + this.vx[s] * dt, y = this.py[i] + this.vy[s] * dt;
      const z0 = this.pz[i], z = z0 + this.vz[s] * dt;
      if ((z0 < zMid) !== (z < zMid)) this.crossNet += z > z0 ? 1 : -1;
      if (z <= 0 || z >= L[2]) {
        const j = --this.n;
        this.px[i] = this.px[j]; this.py[i] = this.py[j]; this.pz[i] = this.pz[j]; this.st[i] = this.st[j];
        i--; continue;
      }
      if (x < 0 || x > L[0]) {
        if (per) x = ((x % L[0]) + L[0]) % L[0];
        else {
          const lo = x < 0; x = lo ? -x : 2 * L[0] - x;
          const m = this.mirX[s];
          s = (m >= 0 && Math.random() < this.spec) ? m : draw(this.tWall[lo ? 0 : 1]);
        }
      }
      if (y < 0 || y > L[1]) {
        if (per) y = ((y % L[1]) + L[1]) % L[1];
        else {
          const lo = y < 0; y = lo ? -y : 2 * L[1] - y;
          const m = this.mirY[s];
          s = (m >= 0 && Math.random() < this.spec) ? m : draw(this.tWall[lo ? 2 : 3]);
        }
      }
      if (Math.random() < this.pS[s]) { s = draw(this.tScat); this.scatCount++; }
      this.px[i] = x; this.py[i] = y; this.pz[i] = z; this.st[i] = s;
    }
    this.time += dt; this.tAcc += dt;
    this.tally();
  }

  tally() {
    const [bx, by, bz] = this.bins, L = this.L, cur = new Float64Array(this.nb);
    for (let i = 0; i < this.n; i++) {
      const a = Math.min(bx - 1, (this.px[i] / L[0] * bx) | 0);
      const b = Math.min(by - 1, (this.py[i] / L[1] * by) | 0);
      const c = Math.min(bz - 1, (this.pz[i] / L[2] * bz) | 0);
      cur[a + bx * (b + by * c)]++;
    }
    for (let i = 0; i < this.nb; i++) { this.acc[i] += cur[i]; this.ema[i] = this.samples ? this.ema[i] * 0.95 + cur[i] * 0.05 : cur[i]; }
    this.samples++;
  }
  resetTallies() { this.acc.fill(0); this.samples = 0; this.crossNet = 0; this.tAcc = 0; }

  field(useEma) {
    const Vb = this.L[0] * this.L[1] * this.L[2] * 1e-27 / this.nb, out = new Float64Array(this.nb);
    const src = useEma ? this.ema : this.acc, norm = useEma ? 1 : Math.max(1, this.samples);
    for (let i = 0; i < this.nb; i++) out[i] = this.Tc + this.sign * (src[i] / norm) * this.eps / (Vb * this.Ctot);
    return out;
  }
  kEff() {
    if (this.tAcc <= 0) return NaN;
    const q = this.crossNet * this.eps / (this.L[0] * this.L[1] * 1e-18 * this.tAcc * 1e-12);
    return q * this.L[2] * 1e-9 / Math.abs(this.Th - this.Tc);
  }
  kBallistic() { return this.flux / Math.abs(this.Th - this.Tc) * this.L[2] * 1e-9; }
  kBulkZZ() { return this.Klab[2][2]; }
  // energy-weighted mean free path along z, for a Knudsen number
  mfpZ() {
    let s = 0, w = 0;
    for (let i = 0; i < this.np; i++) { const m = this.tab.modes[(i / this.tab.ops.length) | 0]; const c = m.C * this.vz[i] * this.vz[i]; s += c * Math.abs(this.vz[i]) * m.tau; w += c; }
    return s / (w || 1);
  }
}
