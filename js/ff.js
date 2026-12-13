// Surfaces over finite fields F_p: polynomial parsing, point counting, singular-point checks,
// and heat flow (graph Laplacian) on the set of F_p-points.

// ---------- polynomials in x,y,z,w ----------
// A polynomial is a Map "ex,ey,ez,ew" -> coefficient. With a prime p the coefficients live in F_p;
// without one they are ordinary numbers (used only for structure: degree, homogeneity).
// Named parameters (single letters other than x,y,z,w) come from env, either as numbers or as
// exact rationals {n, d}; over F_p a rational n/d becomes n·d⁻¹, and p | d raises BadPrime.
const VARS = { x: 0, y: 1, z: 2, w: 3 };
const pk = e => e.join(',');
export class BadPrime extends Error {}

export function modInv(a, p) {
  let [r0, r1, s0, s1] = [((a % p) + p) % p, p, 1, 0];
  while (r1) { const q = Math.floor(r0 / r1); [r0, r1] = [r1, r0 - q * r1]; [s0, s1] = [s1, s0 - q * s1]; }
  if (r0 !== 1) throw new BadPrime('not invertible');
  return ((s0 % p) + p) % p;
}
const bigMod = (n, p) => Number(((BigInt(n) % BigInt(p)) + BigInt(p)) % BigInt(p));

function ring(p) {
  const red = p ? v => ((v % p) + p) % p : v => v;
  const R = {
    const(c) { const m = new Map(); c = red(c); if (c) m.set('0,0,0,0', c); return m; },
    var(i) { const e = [0, 0, 0, 0]; e[i] = 1; return new Map([[pk(e), 1]]); },
    add(a, b, s = 1) {
      const m = new Map(a);
      for (const [k, v] of b) { const r = red((m.get(k) || 0) + s * v); if (r) m.set(k, r); else m.delete(k); }
      return m;
    },
    mul(a, b) {
      const m = new Map();
      for (const [ka, va] of a) for (const [kb, vb] of b) {
        const ea = ka.split(',').map(Number), eb = kb.split(',').map(Number);
        const k = pk(ea.map((v, i) => v + eb[i]));
        const r = red((m.get(k) || 0) + red(va * vb));
        if (r) m.set(k, r); else m.delete(k);
      }
      return m;
    },
    pow(a, n) { let r = R.const(1); for (let i = 0; i < n; i++) r = R.mul(r, a); return r; },
    param(v) {
      if (typeof v === 'number') {
        if (!p) return R.const(v);
        if (!Number.isInteger(v)) throw new Error('Non-integer parameter needs an exact rational');
        return R.const(v);
      }
      if (!p) return R.const(Number(v.n) / Number(v.d));
      const d = bigMod(v.d, p);
      if (!d) throw new BadPrime('p divides a denominator');
      return R.const(bigMod(v.n, p) * modInv(d, p) % p);
    },
  };
  return R;
}

export function parsePoly(src, env = {}, p = 0) {
  if (typeof env === 'number') env = { t: env };
  const P = ring(p);
  const toks = [];
  const re = /(\d+|[a-zA-Z]|[-+*^()])/y;
  src = src.replace(/\s+/g, '').replace(/λ|ψ/g, 't');
  let pos = 0;
  while (pos < src.length) {
    re.lastIndex = pos;
    const m = re.exec(src);
    if (!m) throw new Error('Unexpected "' + src[pos] + '" at position ' + (pos + 1));
    toks.push(m[1]); pos = re.lastIndex;
  }
  const T = [];
  for (let i = 0; i < toks.length; i++) {
    const a = toks[i - 1], b = toks[i];
    if (a && /^(\d+|[a-zA-Z]|\))$/.test(a) && /^(\d+|[a-zA-Z]|\()$/.test(b)) T.push('*');
    T.push(b);
  }
  let i = 0;
  const peek = () => T[i], eat = s => { if (T[i] !== s) throw new Error('Expected "' + s + '"'); i++; };
  function expr() {
    let r = term();
    while (peek() === '+' || peek() === '-') { const op = T[i++]; r = P.add(r, term(), op === '+' ? 1 : -1); }
    return r;
  }
  function term() {
    let r = unary();
    while (peek() === '*') { i++; r = P.mul(r, unary()); }
    return r;
  }
  function unary() {
    if (peek() === '-') { i++; return P.add(P.const(0), unary(), -1); }
    if (peek() === '+') { i++; return unary(); }
    return power();
  }
  function power() {
    const b = atom();
    if (peek() === '^') {
      i++;
      const e = T[i++];
      if (!/^\d+$/.test(e) || +e > 12) throw new Error('Exponent must be a whole number ≤ 12');
      return P.pow(b, +e);
    }
    return b;
  }
  function atom() {
    const s = T[i++];
    if (s === undefined) throw new Error('Unexpected end of formula');
    if (/^\d+$/.test(s)) return P.const(+s);
    if (s in VARS) return P.var(VARS[s]);
    if (s in env) return P.param(env[s]);
    if (s === '(') { const r = expr(); eat(')'); return r; }
    throw new Error(/^[a-zA-Z]$/.test(s) ? 'Unknown parameter "' + s + '"' : 'Unexpected "' + s + '"');
  }
  const r = expr();
  if (i < T.length) throw new Error('Unexpected "' + T[i] + '"');
  return r;
}

export function polyInfo(poly) {
  const degs = [...poly.keys()].map(k => k.split(',').map(Number).reduce((a, b) => a + b, 0));
  const homog = degs.length > 0 && degs.every(d => d === degs[0]);
  return { homogeneous: homog, degree: degs.length ? Math.max(...degs) : 0, terms: poly.size };
}

export function polyToString(poly) {
  const names = ['x', 'y', 'z', 'w'];
  const parts = [...poly.entries()].map(([k, c]) => {
    const e = k.split(',').map(Number);
    const mon = e.map((v, i) => (v === 0 ? '' : v === 1 ? names[i] : names[i] + '^' + v)).join('');
    const a = Math.abs(c);
    return { s: c < 0 ? '-' : '+', t: (a === 1 && mon ? '' : a) + mon };
  });
  return parts.map((p, i) => (i === 0 ? (p.s === '-' ? '-' : '') : ' ' + p.s + ' ') + p.t).join('') || '0';
}

function derivative(poly, v) {
  const m = new Map();
  for (const [k, c] of poly) {
    const e = k.split(',').map(Number);
    if (!e[v]) continue;
    const cc = c * e[v]; e[v]--;
    m.set(pk(e), (m.get(pk(e)) || 0) + cc);
  }
  return m;
}

// Compile for a prime p: terms with reduced coefficients and power tables.
function compile(poly, p) {
  const terms = [];
  let maxE = 0;
  for (const [k, c] of poly) {
    const cc = ((c % p) + p) % p;
    if (!cc) continue;
    const e = k.split(',').map(Number);
    maxE = Math.max(maxE, ...e);
    terms.push([cc, ...e]);
  }
  const pw = [];
  for (let e = 0; e <= maxE; e++) {
    const row = new Int32Array(p);
    for (let v = 0; v < p; v++) { let r = 1; for (let q = 0; q < e; q++) r = (r * v) % p; row[v] = r; }
    pw.push(row);
  }
  return (x, y, z, w) => {
    let s = 0;
    for (const t of terms) s = (s + t[0] * ((((pw[t[1]][x] * pw[t[2]][y]) % p) * ((pw[t[3]][z] * pw[t[4]][w]) % p)) % p)) % p;
    return s;
  };
}

export const isPrime = n => { if (n < 2) return false; for (let d = 2; d * d <= n; d++) if (n % d === 0) return false; return true; };
export const primesUpTo = n => { const r = []; for (let q = 2; q <= n; q++) if (isPrime(q)) r.push(q); return r; };

// Count points. Homogeneous -> projective points of V(f) ⊂ P^3(F_p); otherwise affine points of f(x,y,z)=0 in A^3.
export function countPoints(poly, p, opts = {}) {
  const info = polyInfo(poly);
  const f = compile(poly, p);
  const grads = [0, 1, 2, 3].map(v => compile(derivative(poly, v), p));
  const keep = opts.collect;
  const pts = keep ? [] : null; // affine-chart points (w = 1)
  let count = 0, atInf = 0, singular = 0;
  const check = (x, y, z, w) => {
    if (f(x, y, z, w) !== 0) return false;
    if (grads.every(g => g(x, y, z, w) === 0)) singular++;
    return true;
  };
  if (!info.homogeneous) {
    for (let x = 0; x < p; x++) for (let y = 0; y < p; y++) for (let z = 0; z < p; z++)
      if (check(x, y, z, 1)) { count++; if (keep) pts.push(x, y, z); }
    // affine: the gradient test uses only x,y,z partials
    return { count, atInf: 0, singular, pts, projective: false, info };
  }
  for (let x = 0; x < p; x++) for (let y = 0; y < p; y++) for (let z = 0; z < p; z++)
    if (check(x, y, z, 1)) { count++; if (keep) pts.push(x, y, z); }
  for (let x = 0; x < p; x++) for (let y = 0; y < p; y++) if (check(x, y, 1, 0)) atInf++;
  for (let x = 0; x < p; x++) if (check(x, 1, 0, 0)) atInf++;
  if (check(1, 0, 0, 0)) atInf++;
  return { count: count + atInf, affine: count, atInf, singular, pts, projective: true, info };
}

// For a smooth quartic K3: #X(F_p) = 1 + p² + a_p with a_p = Tr(Frob | H²), |a_p| ≤ 22p (b₂ = 22).
export const frobeniusTrace = (N, p) => N - (p * p + 1);

// ---------- graph on F_p points and heat flow ----------
// Vertices: affine F_p-points (x,y,z). Edges: two points that share a coordinate line
// (agree in two of the three coordinates) — the "rook graph" of the point set.
export function buildGraph(pts) {
  const n = pts.length / 3;
  const lines = new Map();
  const add = (key, v) => { if (!lines.has(key)) lines.set(key, []); lines.get(key).push(v); };
  for (let v = 0; v < n; v++) {
    const x = pts[3 * v], y = pts[3 * v + 1], z = pts[3 * v + 2];
    add('a' + y + ',' + z, v); add('b' + x + ',' + z, v); add('c' + x + ',' + y, v);
  }
  const adj = Array.from({ length: n }, () => []);
  for (const L of lines.values()) for (const a of L) for (const b of L) if (a !== b) adj[a].push(b);
  const off = new Int32Array(n + 1);
  for (let v = 0; v < n; v++) off[v + 1] = off[v] + adj[v].length;
  const nbr = new Int32Array(off[n]);
  adj.forEach((l, v) => nbr.set(l, off[v]));
  const deg = new Int32Array(n).map((_, v) => off[v + 1] - off[v]);
  const maxDeg = Math.max(0, ...deg);
  // connected components
  const comp = new Int32Array(n).fill(-1);
  let nc = 0;
  for (let s = 0; s < n; s++) {
    if (comp[s] >= 0) continue;
    const st = [s]; comp[s] = nc;
    while (st.length) { const v = st.pop(); for (let e = off[v]; e < off[v + 1]; e++) { const u = nbr[e]; if (comp[u] < 0) { comp[u] = nc; st.push(u); } } }
    nc++;
  }
  return { n, off, nbr, deg, maxDeg, comp, ncomp: nc, edges: off[n] / 2 };
}

// Laplacian action y = L u  with L = D - A
export function laplacian(G, u, y) {
  for (let v = 0; v < G.n; v++) {
    let s = G.deg[v] * u[v];
    for (let e = G.off[v]; e < G.off[v + 1]; e++) s -= u[G.nbr[e]];
    y[v] = s;
  }
  return y;
}

// Estimate λ2 of the largest component by power iteration on (c I - L), deflating constants.
export function spectralGap(G, iters = 1500) {
  const n = G.n;
  if (n < 2) return 0;
  const sizes = new Map();
  for (const c of G.comp) sizes.set(c, (sizes.get(c) || 0) + 1);
  const big = [...sizes.entries()].sort((a, b) => b[1] - a[1])[0][0];
  const mask = Array.from(G.comp, c => c === big);
  const m = sizes.get(big);
  if (m < 2) return 0;
  const c = 2 * G.maxDeg + 1;
  let u = new Float64Array(n), y = new Float64Array(n);
  for (let v = 0; v < n; v++) u[v] = mask[v] ? Math.random() - 0.5 : 0;
  let lam = 0;
  for (let it = 0; it < iters; it++) {
    let mean = 0; for (let v = 0; v < n; v++) if (mask[v]) mean += u[v]; mean /= m;
    let nr = 0; for (let v = 0; v < n; v++) { if (mask[v]) u[v] -= mean; else u[v] = 0; nr += u[v] * u[v]; }
    nr = Math.sqrt(nr); for (let v = 0; v < n; v++) u[v] /= nr;
    laplacian(G, u, y);
    let ray = 0; for (let v = 0; v < n; v++) { ray += u[v] * y[v]; y[v] = c * u[v] - y[v]; }
    lam = ray;
    [u, y] = [y, u];
  }
  return lam;
}
