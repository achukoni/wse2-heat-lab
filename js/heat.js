// Continuum 3D heat conduction with a full, temperature-dependent conductivity tensor.
//   C dT/dt = div( K(T) grad T ),   K(T) = k∥(T) I + (k⊥(T) − k∥(T)) ĉ ĉᵀ   (uniaxial, lab frame)
//   k∥(T) = k∥0 (T0/T)^n∥,  k⊥(T) = k⊥0 (T0/T)^n⊥   (n = 0 gives the constant-k baseline)
// Cell-centred finite volumes on a uniform grid. K is evaluated on each face from the mean of
// the two cell conductivities, so the scheme stays conservative with K inside the divergence.
// Face fluxes: two-point normal difference plus averaged cell-centre tangential gradients for the
// off-diagonal (tilt) terms. Time stepping: forward Euler, or RKL1 super-time-stepping
// (Meyer, Balsara & Aslam 2012): stable for far larger steps, first-order in time.

export function kOfT(k0, n, T, T0 = 300) { return n ? k0 * Math.pow(T0 / T, n) : k0; }

export class HeatSolver {
  constructor(o) {
    this.n = o.n; // [nx,ny,nz]
    this.L = o.L; // [Lx,Ly,Lz] metres
    this.kr0 = o.kr; this.kz0 = o.kz; // W/(m K) at T0
    this.nr = o.nr || 0; this.nzx = o.nz || 0; this.T0 = o.T0 || 300;
    const c = o.c; // unit c-axis in lab frame
    this.cc = [c[0] * c[0], c[1] * c[1], c[2] * c[2], c[0] * c[1], c[0] * c[2], c[1] * c[2]];
    this.C = o.C; // volumetric heat capacity, J/(m^3 K)
    this.Th = o.Th;
    this.Tc = o.Tc;
    this.mode = o.mode || 'slab'; // 'slab' | 'spot'
    this.lateral = o.lateral || 'adiabatic'; // 'adiabatic' | 'periodic'
    this.spotR = o.spotR ?? 0.2; // heater radius as a fraction of min(Lx,Ly)
    const [nx, ny, nz] = this.n;
    this.N = nx * ny * nz;
    this.h = [this.L[0] / nx, this.L[1] / ny, this.L[2] / nz];
    this.T = new Float64Array(this.N).fill(this.Tc);
    for (const k of ['gx', 'gy', 'gz', 'r', 'Y1', 'Y2', 'Y3', 'kp', 'kc']) this[k] = new Float64Array(this.N);
    this.time = 0;
    this.mask = new Uint8Array(nx * ny);
    const R = this.spotR * Math.min(this.L[0], this.L[1]);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x = (i + 0.5) * this.h[0] - this.L[0] / 2, y = (j + 0.5) * this.h[1] - this.L[1] / 2;
      this.mask[i + nx * j] = x * x + y * y <= R * R ? 1 : 0;
    }
    // Explicit stability limit, using the largest conductivities over the temperature range.
    const Ts = [this.Th, this.Tc];
    const kp = Math.max(...Ts.map(T => this.kpar(T))), kc = Math.max(...Ts.map(T => this.kperp(T)));
    const K = this.tensor(kp, kc), h = this.h;
    const diag = K[0] / h[0] ** 2 + K[1] / h[1] ** 2 + K[2] / h[2] ** 2;
    const off = Math.abs(K[3]) / (h[0] * h[1]) + Math.abs(K[4]) / (h[0] * h[2]) + Math.abs(K[5]) / (h[1] * h[2]);
    this.dtExplicit = (0.4 * this.C) / (diag + 2 * off);
    this.stages = 24;
    // lookup tables for k(T) (avoids Math.pow in the inner loop)
    const lo = 0.8 * Math.min(this.Th, this.Tc), hi = 1.2 * Math.max(this.Th, this.Tc), M = 4096;
    this.tLo = lo; this.tInv = (M - 1) / (hi - lo); this.tM = M;
    this.tabP = new Float64Array(M); this.tabC = new Float64Array(M);
    for (let i = 0; i < M; i++) { const T = lo + i / this.tInv; this.tabP[i] = this.kpar(T); this.tabC[i] = this.kperp(T); }
  }

  kpar(T) { return kOfT(this.kr0, this.nr, T, this.T0); }
  kperp(T) { return kOfT(this.kz0, this.nzx, T, this.T0); }
  // [Kxx,Kyy,Kzz,Kxy,Kxz,Kyz]
  tensor(kp, kc) {
    const d = kc - kp, c = this.cc;
    return [kp + d * c[0], kp + d * c[1], kp + d * c[2], d * c[3], d * c[4], d * c[5]];
  }
  K3(T) { const t = this.tensor(this.kpar(T), this.kperp(T)); return [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]]; }

  idx(i, j, k) { return i + this.n[0] * (j + this.n[1] * k); }

  // dT/dt for field T -> out
  rhs(T, out) {
    const [nx, ny, nz] = this.n, [hx, hy, hz] = this.h;
    const per = this.lateral === 'periodic';
    const { gx, gy, gz, kp, kc } = this;
    const sx = nx, sxy = nx * ny;
    const spot = this.mode === 'spot';
    const varK = this.nr !== 0 || this.nzx !== 0;
    const cc = this.cc;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const id = i + sx * j + sxy * k;
      const c = T[id];
      let im = i - 1, ip = i + 1, jm = j - 1, jp = j + 1;
      if (per) { im = (im + nx) % nx; ip = ip % nx; jm = (jm + ny) % ny; jp = jp % ny; }
      const xm = im < 0 ? c : T[id - i + im];
      const xp = ip >= nx ? c : T[id - i + ip];
      const ym = jm < 0 ? c : T[id + sx * (jm - j)];
      const yp = jp >= ny ? c : T[id + sx * (jp - j)];
      const zm = k > 0 ? T[id - sxy] : 2 * (spot ? this.Tc : this.Th) - c;
      const zp = k < nz - 1 ? T[id + sxy] : spot ? (this.mask[i + nx * j] ? 2 * this.Th - c : c) : 2 * this.Tc - c;
      gx[id] = (xp - xm) / (2 * hx);
      gy[id] = (yp - ym) / (2 * hy);
      gz[id] = (zp - zm) / (2 * hz);
      if (varK) {
        let u = (c - this.tLo) * this.tInv; if (u < 0) u = 0; else if (u > this.tM - 1.001) u = this.tM - 1.001;
        const i0 = u | 0, f = u - i0;
        kp[id] = this.tabP[i0] + f * (this.tabP[i0 + 1] - this.tabP[i0]);
        kc[id] = this.tabC[i0] + f * (this.tabC[i0 + 1] - this.tabC[i0]);
      }
    }
    out.fill(0);
    const ax = 1 / (hx * this.C), ay = 1 / (hy * this.C), az = 1 / (hz * this.C);
    let Kxx, Kyy, Kzz, Kxy, Kxz, Kyz;
    const [c0, c1, c2, c3, c4, c5] = cc;
    if (!varK) { const t = this.tensor(this.kr0, this.kz0); [Kxx, Kyy, Kzz, Kxy, Kxz, Kyz] = t; }
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const id = i + sx * j + sxy * k;
      let i2 = i + 1;
      if (i2 < nx || per) {
        if (i2 >= nx) i2 = 0;
        const n2 = id - i + i2;
        if (varK) { const pp = 0.5 * (kp[id] + kp[n2]), dd = 0.5 * (kc[id] + kc[n2]) - pp; Kxx = pp + dd * c0; Kyy = pp + dd * c1; Kzz = pp + dd * c2; Kxy = dd * c3; Kxz = dd * c4; Kyz = dd * c5; }
        const q = -(Kxx * (T[n2] - T[id]) / hx + Kxy * 0.5 * (gy[id] + gy[n2]) + Kxz * 0.5 * (gz[id] + gz[n2]));
        out[id] -= q * ax; out[n2] += q * ax;
      }
      let j2 = j + 1;
      if (j2 < ny || per) {
        if (j2 >= ny) j2 = 0;
        const n2 = id + sx * (j2 - j);
        if (varK) { const pp = 0.5 * (kp[id] + kp[n2]), dd = 0.5 * (kc[id] + kc[n2]) - pp; Kxx = pp + dd * c0; Kyy = pp + dd * c1; Kzz = pp + dd * c2; Kxy = dd * c3; Kxz = dd * c4; Kyz = dd * c5; }
        const q = -(Kyy * (T[n2] - T[id]) / hy + Kxy * 0.5 * (gx[id] + gx[n2]) + Kyz * 0.5 * (gz[id] + gz[n2]));
        out[id] -= q * ay; out[n2] += q * ay;
      }
      if (k < nz - 1) {
        const n2 = id + sxy;
        if (varK) { const pp = 0.5 * (kp[id] + kp[n2]), dd = 0.5 * (kc[id] + kc[n2]) - pp; Kxx = pp + dd * c0; Kyy = pp + dd * c1; Kzz = pp + dd * c2; Kxy = dd * c3; Kxz = dd * c4; Kyz = dd * c5; }
        const q = -(Kzz * (T[n2] - T[id]) / hz + Kxz * 0.5 * (gx[id] + gx[n2]) + Kyz * 0.5 * (gy[id] + gy[n2]));
        out[id] -= q * az; out[n2] += q * az;
      }
    }
    // Dirichlet / adiabatic faces in z (tangential gradient on an isothermal face is zero).
    const kzzAt = T => { const p = this.kpar(T); return p + (this.kperp(T) - p) * cc[2]; };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const b = i + sx * j, t = b + sxy * (nz - 1);
      const Tb = spot ? this.Tc : this.Th;
      out[b] += (kzzAt(0.5 * (Tb + T[b])) * (Tb - T[b]) / (hz / 2)) * az;
      if (!spot || this.mask[i + nx * j]) {
        const Tt = spot ? this.Th : this.Tc;
        out[t] += (kzzAt(0.5 * (Tt + T[t])) * (Tt - T[t]) / (hz / 2)) * az;
      }
    }
    return out;
  }

  step(accelerate) {
    if (!accelerate) {
      const dt = this.dtExplicit;
      this.rhs(this.T, this.r);
      for (let i = 0; i < this.N; i++) this.T[i] += dt * this.r[i];
      this.time += dt;
      return dt;
    }
    const s = this.stages, w1 = 2 / (s * s + s);
    const tau = 0.9 * this.dtExplicit * (s * s + s) / 2;
    const Y0 = this.T;
    let Ym2 = this.Y1, Ym1 = this.Y2, Yj = this.Y3;
    this.rhs(Y0, this.r);
    for (let i = 0; i < this.N; i++) { Ym2[i] = Y0[i]; Ym1[i] = Y0[i] + w1 * tau * this.r[i]; }
    for (let j = 2; j <= s; j++) {
      const mu = (2 * j - 1) / j, nu = (1 - j) / j, mt = mu * w1;
      this.rhs(Ym1, this.r);
      for (let i = 0; i < this.N; i++) Yj[i] = mu * Ym1[i] + nu * Ym2[i] + mt * tau * this.r[i];
      const t = Ym2; Ym2 = Ym1; Ym1 = Yj; Yj = t;
    }
    this.T.set(Ym1);
    this.time += tau;
    return tau;
  }

  // Heat flow (W, +z) across the z mid-plane, using the solver's own discrete flux.
  midplaneFlux() {
    const [nx, ny, nz] = this.n, [hx, hy, hz] = this.h, T = this.T;
    this.rhs(T, this.r);
    const k = Math.floor(nz / 2) - 1;
    let Q = 0;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const id = this.idx(i, j, k), n2 = id + nx * ny;
      const Tf = 0.5 * (T[id] + T[n2]);
      const K = this.tensor(this.kpar(Tf), this.kperp(Tf));
      const q = -(K[2] * (T[n2] - T[id]) / hz + K[4] * 0.5 * (this.gx[id] + this.gx[n2]) + K[5] * 0.5 * (this.gy[id] + this.gy[n2]));
      Q += q * hx * hy;
    }
    return Q;
  }

  range() {
    let lo = Infinity, hi = -Infinity;
    for (const v of this.T) { if (v < lo) lo = v; if (v > hi) hi = v; }
    return [lo, hi];
  }
}

// Effective conductivity of a slab along lab z for a tilted uniaxial tensor, with k(T):
//  film (periodic sides):   k = (1/ΔT) ∫ n·K(T)·n dT          (Kirchhoff transform, exact in 1D)
//  rod (insulated, long):   k = (1/ΔT) ∫ 1/(K(T)^-1)_zz dT
// Also returns the exact 1D film profile T(z/L) by inverting the Kirchhoff potential.
export function kLimits(kp, kc, tiltRad, Th, Tc) {
  const s2 = Math.sin(tiltRad) ** 2, c2 = Math.cos(tiltRad) ** 2;
  const film = T => kp(T) * s2 + kc(T) * c2, rod = T => 1 / (s2 / kp(T) + c2 / kc(T));
  const M = 200, Ts = [], Phi = [0];
  for (let i = 0; i <= M; i++) Ts.push(Th + (Tc - Th) * i / M);
  for (let i = 1; i <= M; i++) Phi.push(Phi[i - 1] + 0.5 * (film(Ts[i - 1]) + film(Ts[i])) * (Ts[i - 1] - Ts[i]));
  let rodI = 0;
  for (let i = 1; i <= M; i++) rodI += 0.5 * (rod(Ts[i - 1]) + rod(Ts[i])) * (Ts[i - 1] - Ts[i]);
  const dT = Th - Tc || 1e-12, tot = Phi[M];
  // Φ(z) = z·tot (hot at z = 0)
  const zs = [], prof = [];
  for (let q = 0; q <= 40; q++) {
    const target = tot * q / 40;
    let i = 1; while (i < M && Phi[i] < target) i++;
    const f = (target - Phi[i - 1]) / ((Phi[i] - Phi[i - 1]) || 1);
    zs.push(q / 40); prof.push(Ts[i - 1] + f * (Ts[i] - Ts[i - 1]));
  }
  return { film: tot / dT, rod: rodI / dT, zs, prof };
}
