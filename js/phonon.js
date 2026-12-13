// Gray, linearised, deviational Monte Carlo phonon transport in an anisotropic medium.
// Units inside: nm, ps (velocities nm/ps = km/s).
//
// Model: phonon direction u is uniform on the unit sphere in the crystal frame; group velocity
// v = M u with M = R diag(v_a, v_a, v_c) (ellipsoidal gray dispersion). A single relaxation time τ
// gives the bulk Fourier tensor  K = C τ <v v^T> = (C τ / 3) R diag(v_a², v_a², v_c²) R^T.
// The hot wall (z = 0) emits deviational energy bundles (reference = cold-wall temperature),
// both walls absorb. Lateral walls: specular with probability p (specular in the space where the
// medium is isotropic, which keeps the uniform distribution invariant), otherwise diffuse; or periodic.

export function velocityMatrix(R, va, vc) {
  return R.map(r => [r[0] * va, r[1] * va, r[2] * vc]);
}

export class PhononMC {
  constructor(o) {
    this.L = o.L; // [Lx,Ly,Lz] nm
    this.M = velocityMatrix(o.R, o.va, o.vc);
    this.tau = o.tau; // ps
    this.spec = o.spec ?? 0.0;
    this.lateral = o.lateral || 'adiabatic';
    this.Th = o.Th; this.Tc = o.Tc;
    this.cap = o.maxParticles || 40000;
    this.bins = o.bins || [12, 12, 24];
    const M = this.M;
    // m = M^T z : v_z = u · m
    this.mz = [M[2][0], M[2][1], M[2][2]];
    this.mzn = Math.hypot(...this.mz);
    const vmax = Math.max(...[0, 1, 2].map(i => Math.hypot(...M[i])));
    const hmin = Math.min(...this.L.map((l, i) => l / this.bins[i]));
    this.dt = Math.min(0.5 * hmin / vmax, 0.2 * this.tau);
    // Emission rate per area chosen so that the equilibrium deviational density n_eq gives ~cap/2 particles.
    const V = this.L[0] * this.L[1] * this.L[2];
    this.neq = this.cap / (1.0 * V);
    this.rate = this.neq * this.mzn / 4; // emitted per nm² per ps   (<(u·m)+> = |m|/4)
    this.px = new Float32Array(this.cap); this.py = new Float32Array(this.cap); this.pz = new Float32Array(this.cap);
    this.ux = new Float32Array(this.cap); this.uy = new Float32Array(this.cap); this.uz = new Float32Array(this.cap);
    this.n = 0;
    this.nb = this.bins[0] * this.bins[1] * this.bins[2];
    this.acc = new Float64Array(this.nb);
    this.ema = new Float64Array(this.nb);
    this.samples = 0;
    this.crossNet = 0;
    this.time = 0;
    this.tAcc = 0;
    this.carry = 0;
    // wall normals in the isotropic (u) space: n' ∝ M^T n
    this.wn = [[1, 0, 0], [0, 1, 0]].map(n => {
      const w = [0, 1, 2].map(j => M[0][j] * n[0] + M[1][j] * n[1] + M[2][j] * n[2]);
      const s = Math.hypot(...w);
      return w.map(v => v / s);
    });
  }

  randDir() {
    const z = 2 * Math.random() - 1, ph = 2 * Math.PI * Math.random(), r = Math.sqrt(1 - z * z);
    return [r * Math.cos(ph), r * Math.sin(ph), z];
  }

  // direction with flux weight max(u·w,0) (w unit vector in u-space): cosine law about w
  fluxDir(w) {
    const r = Math.sqrt(Math.random()), ph = 2 * Math.PI * Math.random();
    const a = r * Math.cos(ph), b = r * Math.sin(ph), c = Math.sqrt(1 - r * r);
    // orthonormal frame around w
    const t = Math.abs(w[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    let e1 = [w[1] * t[2] - w[2] * t[1], w[2] * t[0] - w[0] * t[2], w[0] * t[1] - w[1] * t[0]];
    const s = Math.hypot(...e1); e1 = e1.map(v => v / s);
    const e2 = [w[1] * e1[2] - w[2] * e1[1], w[2] * e1[0] - w[0] * e1[2], w[0] * e1[1] - w[1] * e1[0]];
    return [0, 1, 2].map(i => a * e1[i] + b * e2[i] + c * w[i]);
  }

  emit(count) {
    const w = this.mz.map(v => v / this.mzn);
    for (let c = 0; c < count && this.n < this.cap; c++) {
      const u = this.fluxDir(w);
      const i = this.n++;
      this.px[i] = Math.random() * this.L[0]; this.py[i] = Math.random() * this.L[1];
      this.ux[i] = u[0]; this.uy[i] = u[1]; this.uz[i] = u[2];
      // random fraction of a step to avoid emission layering
      const M = this.M, f = Math.random() * this.dt;
      this.pz[i] = Math.max(1e-6, (M[2][0] * u[0] + M[2][1] * u[1] + M[2][2] * u[2]) * f);
    }
  }

  step() {
    const { M, L, dt } = this;
    const want = this.rate * L[0] * L[1] * dt + this.carry;
    const k = Math.floor(want); this.carry = want - k;
    this.emit(k);
    const pScat = 1 - Math.exp(-dt / this.tau);
    const zMid = L[2] / 2;
    const per = this.lateral === 'periodic';
    for (let i = 0; i < this.n; i++) {
      let ux = this.ux[i], uy = this.uy[i], uz = this.uz[i];
      const vx = M[0][0] * ux + M[0][1] * uy + M[0][2] * uz;
      const vy = M[1][0] * ux + M[1][1] * uy + M[1][2] * uz;
      const vz = M[2][0] * ux + M[2][1] * uy + M[2][2] * uz;
      let x = this.px[i] + vx * dt, y = this.py[i] + vy * dt;
      const z0 = this.pz[i], z = z0 + vz * dt;
      if ((z0 < zMid) !== (z < zMid)) this.crossNet += z > z0 ? 1 : -1;
      if (z <= 0 || z >= L[2]) { // absorbed by a thermalising wall
        const j = --this.n;
        this.px[i] = this.px[j]; this.py[i] = this.py[j]; this.pz[i] = this.pz[j];
        this.ux[i] = this.ux[j]; this.uy[i] = this.uy[j]; this.uz[i] = this.uz[j];
        i--; continue;
      }
      // lateral walls
      for (let d = 0; d < 2; d++) {
        let q = d === 0 ? x : y; const Ld = L[d];
        if (q < 0 || q > Ld) {
          if (per) q = ((q % Ld) + Ld) % Ld;
          else {
            q = q < 0 ? -q : 2 * Ld - q;
            const inward = q > Ld / 2 ? -1 : 1; // after mirroring, which wall we hit
            const w = this.wn[d].map(v => v * inward);
            if (Math.random() < this.spec) {
              const un = ux * w[0] + uy * w[1] + uz * w[2];
              if (un < 0) { ux -= 2 * un * w[0]; uy -= 2 * un * w[1]; uz -= 2 * un * w[2]; }
            } else {
              [ux, uy, uz] = this.fluxDir(w);
            }
          }
          if (d === 0) x = q; else y = q;
        }
      }
      if (Math.random() < pScat) [ux, uy, uz] = this.randDir();
      this.px[i] = x; this.py[i] = y; this.pz[i] = z;
      this.ux[i] = ux; this.uy[i] = uy; this.uz[i] = uz;
    }
    this.time += dt;
    this.tAcc += dt;
    this.tally();
  }

  tally() {
    const [bx, by, bz] = this.bins, L = this.L;
    const cur = new Float64Array(this.nb);
    for (let i = 0; i < this.n; i++) {
      const a = Math.min(bx - 1, (this.px[i] / L[0] * bx) | 0);
      const b = Math.min(by - 1, (this.py[i] / L[1] * by) | 0);
      const c = Math.min(bz - 1, (this.pz[i] / L[2] * bz) | 0);
      cur[a + bx * (b + by * c)]++;
    }
    const a = 0.05;
    for (let i = 0; i < this.nb; i++) { this.acc[i] += cur[i]; this.ema[i] = this.samples ? this.ema[i] * (1 - a) + cur[i] * a : cur[i]; }
    this.samples++;
  }

  resetTallies() { this.acc.fill(0); this.samples = 0; this.crossNet = 0; this.tAcc = 0; }

  // Temperature field from densities: T = Tc + ΔT · n / n_eq
  field(useEma) {
    const Vb = this.L[0] * this.L[1] * this.L[2] / this.nb;
    const out = new Float64Array(this.nb), dT = this.Th - this.Tc;
    const src = useEma ? this.ema : this.acc, norm = useEma ? 1 : Math.max(1, this.samples);
    for (let i = 0; i < this.nb; i++) out[i] = this.Tc + dT * (src[i] / norm / Vb) / this.neq;
    return out;
  }

  // κ_eff = C L_z J / n_eq  (J: net bundles per nm² per ps through the mid-plane)
  kEff(C) {
    if (this.tAcc <= 0) return NaN;
    const J = this.crossNet / (this.L[0] * this.L[1] * this.tAcc);
    return C * (this.L[2] * 1e-9) * (J / this.neq) * 1e3;
  }
  kBallistic(C) { return C * this.L[2] * 1e-9 * (this.mzn / 4) * 1e3; }
  kBulkZZ(C) { const m = this.mz; return C * this.tau * 1e-12 * (m[0] ** 2 + m[1] ** 2 + m[2] ** 2) / 3 * 1e6; }
  mfpZ() { return this.tau * this.mzn / Math.sqrt(3); }
}
