# WSe2 heat lab

Static, offline web app: 3D crystal structure of 2H-WSe2 with continuum (Fourier) and
gray phonon Monte Carlo heat transport across a chosen crystal plane, plus point counts
and graph heat flow on quartic (K3) surfaces over finite fields F_p.

No build step and no network access needed: three.js r170 is vendored in `vendor/`.

## Run locally
ES modules do not load from `file://`, so serve the folder:

    python3 -m http.server 8000
    # open http://localhost:8000

## GitHub Pages
Push these files to a repository and enable Pages on the branch root.

## Files
- `js/crystal.js`  lattice, (hkl) planes, orientation, atoms in the supercell window, CIF
- `js/heat.js`     anisotropic finite-volume conduction with k(T), forward Euler and RKL1 super time-stepping
- `js/phonon.js`   gray, linearised, deviational phonon Monte Carlo
- `js/phonon_full.js` mode-resolved Monte Carlo driven by `data/wse2_phonons.json` (MACE-OMat-0 + D3, phono3py lifetimes); see `scripts/phonons/` to regenerate
- `js/iso.js`      marching-tetrahedra isosurfaces, trilinear sampling
- `js/ff.js`       polynomial parser (parameters as exact rationals mod p), F_p point counts, singular points, graph Laplacian heat flow
- `js/bridge.js`   WSe2 descriptors (c/a, k∥/k⊥ at T, strain) -> parameterised K3 family, discriminant, predicted bad primes
- `js/plot.js`     canvas heatmaps and line charts
- `js/main.js`     UI and three.js scenes

Exports: `.xyz` and `.cif` (VESTA), `.vtk` legacy structured points (ParaView), `.csv` point counts.
