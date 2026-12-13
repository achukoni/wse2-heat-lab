// Isosurface extraction by marching tetrahedra (each grid cube split into 6 tetrahedra
// sharing the main diagonal). Unambiguous, watertight, no lookup table needed.
// Field values live at grid nodes (i,j,k), node position = origin + (i,j,k)*spacing.

const CUBE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
const TETS = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]];

export function isosurface(F, n, origin, spacing, level) {
  const [nx, ny, nz] = n;
  const out = [];
  const P = new Array(8), V = new Array(8);
  const at = (i, j, k) => F[i + nx * (j + ny * k)];
  const lerp = (a, b, va, vb) => {
    const t = (level - va) / (vb - va);
    return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
  };
  for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    let below = 0;
    for (let c = 0; c < 8; c++) {
      const o = CUBE[c];
      V[c] = at(i + o[0], j + o[1], k + o[2]);
      P[c] = [origin[0] + (i + o[0]) * spacing[0], origin[1] + (j + o[1]) * spacing[1], origin[2] + (k + o[2]) * spacing[2]];
      if (V[c] < level) below++;
    }
    if (below === 0 || below === 8) continue;
    for (const t of TETS) {
      const ins = [], outs = [];
      for (const v of t) (V[v] < level ? ins : outs).push(v);
      if (ins.length === 0 || ins.length === 4) continue;
      if (ins.length === 1 || ins.length === 3) {
        const [a, rest] = ins.length === 1 ? [ins[0], outs] : [outs[0], ins];
        const tri = rest.map(b => lerp(P[a], P[b], V[a], V[b]));
        if (ins.length === 3) tri.reverse();
        out.push(...tri[0], ...tri[1], ...tri[2]);
      } else {
        const [a, b] = ins, [c, d] = outs;
        const p1 = lerp(P[a], P[c], V[a], V[c]), p2 = lerp(P[a], P[d], V[a], V[d]);
        const p3 = lerp(P[b], P[d], V[b], V[d]), p4 = lerp(P[b], P[c], V[b], V[c]);
        out.push(...p1, ...p2, ...p3, ...p1, ...p3, ...p4);
      }
    }
  }
  return new Float32Array(out);
}

// Cell-centred field (nx,ny,nz) -> node field (nx+1,ny+1,nz+1) by averaging adjacent cells.
export function cellsToNodes(T, n) {
  const [nx, ny, nz] = n, mx = nx + 1, my = ny + 1, mz = nz + 1;
  const out = new Float64Array(mx * my * mz);
  for (let k = 0; k < mz; k++) for (let j = 0; j < my; j++) for (let i = 0; i < mx; i++) {
    let s = 0, c = 0;
    for (let dk = -1; dk <= 0; dk++) for (let dj = -1; dj <= 0; dj++) for (let di = -1; di <= 0; di++) {
      const a = i + di, b = j + dj, e = k + dk;
      if (a < 0 || b < 0 || e < 0 || a >= nx || b >= ny || e >= nz) continue;
      s += T[a + nx * (b + ny * e)]; c++;
    }
    out[i + mx * (j + my * k)] = s / c;
  }
  return out;
}

// Trilinear sample of a cell-centred field at fractional box coordinates f ∈ [0,1]^3.
export function sampleCells(T, n, f) {
  const g = [0, 1, 2].map(d => Math.min(n[d] - 1, Math.max(0, f[d] * n[d] - 0.5)));
  const i0 = g.map(Math.floor), t = g.map((v, d) => v - i0[d]);
  const i1 = i0.map((v, d) => Math.min(n[d] - 1, v + 1));
  const at = (i, j, k) => T[i + n[0] * (j + n[1] * k)];
  let s = 0;
  for (let c = 0; c < 8; c++) {
    const a = c & 1, b = (c >> 1) & 1, e = (c >> 2) & 1;
    const w = (a ? t[0] : 1 - t[0]) * (b ? t[1] : 1 - t[1]) * (e ? t[2] : 1 - t[2]);
    s += w * at(a ? i1[0] : i0[0], b ? i1[1] : i0[1], e ? i1[2] : i0[2]);
  }
  return s;
}
