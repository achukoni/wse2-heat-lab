// The bridge between the physical layer (WSe2) and the geometric layer (a K3 family).
// This is an explicit, documented ENCODING chosen for study, not a physical law:
//   θ = (r, k, s) = (c/a, k∥(T)/k⊥(T), 1 + ε)  ->  X_θ : x⁴ + y⁴ + r z⁴ + k w⁴ − 4 s xyzw = 0
// x, y share a coefficient (the hexagonal layer is in-plane isotropic for 2nd-rank tensors),
// z carries the stacking ratio c/a, w the thermal anisotropy, and the Dwork term the strain.
// Rescaling z, w shows X_θ is a twist of the Dwork pencil with ψ⁴ = s⁴/(r k), so over C (and
// over F_p for odd p not dividing r k) X_θ is singular exactly when  s⁴ = r k.

import { WSE2 } from './crystal.js';
import { kOfT } from './heat.js';

export const BRIDGE_TEMPLATE = 'x^4+y^4+r z^4+k w^4-4s xyzw';
export const NU_Z = 0.25; // assumed out-of-plane response: ε_zz = −2·NU_Z·ε for biaxial in-plane strain ε

export function strainedLattice(eps) {
  return { a: WSE2.a * (1 + eps), c: WSE2.c * (1 - 2 * NU_Z * eps) };
}

// Physical descriptors at temperature T and biaxial strain eps (fraction)
export function descriptors(m, T, eps) {
  const L = strainedLattice(eps);
  const kp = kOfT(m.kr, m.nr, T), kc = kOfT(m.kz, m.nz, T);
  return { a: L.a, c: L.c, r: L.c / L.a, kp, kc, k: kp / kc, s: 1 + eps, T, eps };
}

const gcd = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
// Decimal rational with `digits` places: denominators are powers of 10, so only p = 2, 5 are
// lost to denominators, identically for every member of the family.
export function toRational(x, digits = 2) {
  const D = 10n ** BigInt(digits);
  let n = BigInt(Math.round(x * Number(D))), d = D;
  const g = gcd(n, d) || 1n;
  n /= g; d /= g;
  return { n, d };
}
export const ratStr = q => (q.d === 1n ? `${q.n}` : `${q.n}/${q.d}`);

export function env(desc, digits = 2) {
  return { r: toRational(desc.r, digits), k: toRational(desc.k, digits), s: toRational(desc.s, digits) };
}

// Exact discriminant-type invariant Δ = s⁴ − r k as a rational, and the primes of bad reduction
// it predicts (for the default template only).
export function discriminant(E) {
  const { r, k, s } = E;
  const num = s.n ** 4n * r.d * k.d - r.n * k.n * s.d ** 4n;
  const den = s.d ** 4n * r.d * k.d;
  const g = gcd(num, den) || 1n;
  return { num: num / g, den: den / g };
}

export function predictedBad(E, primes) {
  const D = discriminant(E);
  const out = new Map();
  for (const p of primes) {
    const P = BigInt(p);
    if (p === 2) out.set(p, 'characteristic 2');
    else if (E.r.d % P === 0n || E.k.d % P === 0n || E.s.d % P === 0n) out.set(p, 'p divides a denominator');
    else if (E.r.n % P === 0n || E.k.n % P === 0n) out.set(p, 'a coefficient vanishes');
    else if (D.num % P === 0n) out.set(p, 'p divides s⁴ − rk');
  }
  return out;
}
