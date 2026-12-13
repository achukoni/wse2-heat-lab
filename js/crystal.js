// 2H-WSe2 crystal structure, crystallographic planes and orientation.
// Space group P6_3/mmc (No. 194). W on 2c, Se on 4f (MoS2 type).
// Lattice data: a = 3.282 Å, c = 12.96 Å, z(Se) ≈ 0.621 (Schutte et al., J. Solid State Chem. 70, 207 (1987)).

export const WSE2 = {
  a: 3.282,
  c: 12.96,
  zSe: 0.621,
  bondCut: 2.75, // Å; W–Se bond ≈ 2.53 Å
};

// Fractional basis of the conventional hexagonal cell (2 formula units).
export function basis(zSe = WSE2.zSe) {
  const z = zSe;
  return [
    { el: 'W', f: [1 / 3, 2 / 3, 1 / 4] },
    { el: 'W', f: [2 / 3, 1 / 3, 3 / 4] },
    { el: 'Se', f: [1 / 3, 2 / 3, z] },
    { el: 'Se', f: [2 / 3, 1 / 3, z + 0.5] },
    { el: 'Se', f: [2 / 3, 1 / 3, 1 - z] },
    { el: 'Se', f: [1 / 3, 2 / 3, 0.5 - z] },
  ].map(b => ({ el: b.el, f: b.f.map(v => ((v % 1) + 1) % 1) }));
}

// Direct lattice vectors (Cartesian, Å): a1 along x, c along z.
export function latticeVectors(a = WSE2.a, c = WSE2.c) {
  return [
    [a, 0, 0],
    [-a / 2, (a * Math.sqrt(3)) / 2, 0],
    [0, 0, c],
  ];
}

const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
const norm = u => Math.hypot(u[0], u[1], u[2]);
const scale = (u, s) => [u[0] * s, u[1] * s, u[2] * s];
const sub = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
export const vec = { dot, cross, norm, scale, sub };

// Reciprocal vectors (without 2π): b_i · a_j = δ_ij.
export function reciprocal(A) {
  const V = dot(A[0], cross(A[1], A[2]));
  return [scale(cross(A[1], A[2]), 1 / V), scale(cross(A[2], A[0]), 1 / V), scale(cross(A[0], A[1]), 1 / V)];
}

// Unit normal (Cartesian crystal frame) of plane (h k l). Miller–Bravais (h k i l) uses i = -(h+k).
export function planeNormal(h, k, l, A = latticeVectors()) {
  const B = reciprocal(A);
  const n = [0, 1, 2].map(i => h * B[0][i] + k * B[1][i] + l * B[2][i]);
  const m = norm(n);
  if (m < 1e-12) return null;
  return scale(n, 1 / m);
}

export function dSpacing(h, k, l, A = latticeVectors()) {
  const B = reciprocal(A);
  const n = [0, 1, 2].map(i => h * B[0][i] + k * B[1][i] + l * B[2][i]);
  return 1 / norm(n);
}

// Rotation R (rows e1,e2,e3) taking crystal-frame vectors to the lab frame,
// such that the plane normal n maps to lab +z (the heat-transport axis).
// e1 is chosen as the projection of the crystal c-axis onto the plane, so the tilt happens in the lab xz-plane.
export function orientationFromNormal(n) {
  const e3 = n;
  const cAxis = [0, 0, 1];
  let t = sub(cAxis, scale(e3, dot(cAxis, e3)));
  if (norm(t) < 1e-8) t = sub([1, 0, 0], scale(e3, dot([1, 0, 0], e3)));
  const e1 = scale(t, 1 / norm(t));
  const e2 = cross(e3, e1);
  return [e1, e2, e3];
}

export const matVec = (M, v) => [dot(M[0], v), dot(M[1], v), dot(M[2], v)];
export const transpose = M => [0, 1, 2].map(i => [M[0][i], M[1][i], M[2][i]]);
export function matMul(A, B) {
  const Bt = transpose(B);
  return A.map(r => Bt.map(c => dot(r, c)));
}

// Conductivity tensor in the lab frame: K_lab = R diag(kr,kr,kz) R^T.
export function labTensor(R, kr, kz) {
  const D = [[kr, 0, 0], [0, kr, 0], [0, 0, kz]];
  return matMul(matMul(R, D), transpose(R));
}

// Angle between transport axis (plane normal) and crystal c-axis, degrees.
export const tiltDeg = n => (Math.acos(Math.min(1, Math.abs(n[2]))) * 180) / Math.PI;

// Atoms of the crystal that lie inside a lab-frame box [-Lx/2,Lx/2]x[-Ly/2,Ly/2]x[-Lz/2,Lz/2] (Å).
export function atomsInBox(R, L, opts = {}) {
  const A = latticeVectors(opts.a, opts.c);
  const bas = basis(opts.zSe);
  const Rad = 0.5 * Math.hypot(L[0], L[1], L[2]) + 1;
  const na = Math.ceil(Rad / (WSE2.a * 0.86)) + 2;
  const nc = Math.ceil(Rad / WSE2.c) + 1;
  const pos = [];
  const el = [];
  const half = L.map(v => v / 2 + 1e-6);
  for (let i = -na; i <= na; i++)
    for (let j = -na; j <= na; j++)
      for (let k = -nc; k <= nc; k++)
        for (const b of bas) {
          const f = [i + b.f[0], j + b.f[1], k + b.f[2]];
          const r = [0, 1, 2].map(d => f[0] * A[0][d] + f[1] * A[1][d] + f[2] * A[2][d]);
          const p = matVec(R, r);
          if (Math.abs(p[0]) <= half[0] && Math.abs(p[1]) <= half[1] && Math.abs(p[2]) <= half[2]) {
            pos.push(p[0], p[1], p[2]);
            el.push(b.el === 'W' ? 0 : 1);
          }
        }
  return { pos: new Float32Array(pos), el: new Uint8Array(el), count: el.length };
}

// W–Se bonds via a uniform spatial hash.
export function findBonds(atoms, cut = WSE2.bondCut) {
  const { pos, el, count } = atoms;
  const cell = cut;
  const map = new Map();
  const key = (a, b, c) => a + ',' + b + ',' + c;
  for (let i = 0; i < count; i++) {
    const k = key(Math.floor(pos[3 * i] / cell), Math.floor(pos[3 * i + 1] / cell), Math.floor(pos[3 * i + 2] / cell));
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(i);
  }
  const bonds = [];
  const c2 = cut * cut;
  for (let i = 0; i < count; i++) {
    if (el[i] !== 0) continue; // start from W
    const cx = Math.floor(pos[3 * i] / cell), cy = Math.floor(pos[3 * i + 1] / cell), cz = Math.floor(pos[3 * i + 2] / cell);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
      const lst = map.get(key(cx + a, cy + b, cz + c));
      if (!lst) continue;
      for (const j of lst) {
        if (el[j] !== 1) continue;
        const dx = pos[3 * i] - pos[3 * j], dy = pos[3 * i + 1] - pos[3 * j + 1], dz = pos[3 * i + 2] - pos[3 * j + 2];
        if (dx * dx + dy * dy + dz * dz < c2) bonds.push(i, j);
      }
    }
  }
  return bonds;
}

export function cifText() {
  const b = basis();
  return `data_WSe2_2H
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a ${WSE2.a}
_cell_length_b ${WSE2.a}
_cell_length_c ${WSE2.c}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
${b.map((s, i) => `${s.el}${i + 1} ${s.el} ${s.f.map(v => v.toFixed(5)).join(' ')}`).join('\n')}
`;
}
