# Reproducing data/wse2_phonons.json

Python 3.13, `pip install mace-torch torch-dftd phonopy phono3py ase` (CPU is fine; about 1 hour on 4 cores).

1. `python mtest.py medium-omat-0 d3`  relaxes 2H-WSe2 with MACE-OMat-0 + D3, runs harmonic phonons (6x6x2) and writes `relaxed_medium-omat-0_d3.vasp` and `ph_medium-omat-0_d3.yaml`.
2. `cp relaxed_medium-omat-0_d3.vasp relaxed_omat_d3.vasp`
   `python fc3b.py none run relaxed_omat_d3.vasp phono3py_relaxed.yaml`  third-order force constants (3x3x2, 1427 supercells) plus fc2 (6x6x2).
3. `python kappa2.py 18x18x6 phono3py_relaxed.yaml modes.json`  RTA lifetimes with isotopes, 100-1000 K, exported for the irreducible q-points.
4. `python bands2.py`  dispersion along Γ-M-K-Γ-A to `bands_relaxed.json`.
5. `python assemble.py modes.json bands_relaxed.json "<source note>" ../../data/wse2_phonons.json`

Results at 300 K: κ_xx = 64.8, κ_zz = 2.84 W/(m·K).
