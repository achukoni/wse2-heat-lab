import numpy as np, sys, time, warnings; warnings.filterwarnings('ignore')
from ase.io import read
from ase import Atoms
from phono3py import Phono3py
from phonopy.structure.atoms import PhonopyAtoms
from mace.calculators import mace_mp
at=read(sys.argv[3])
u=PhonopyAtoms(symbols=at.get_chemical_symbols(),cell=at.cell[:],scaled_positions=at.get_scaled_positions())
cut=None if sys.argv[1]=="none" else float(sys.argv[1])
p3=Phono3py(u,supercell_matrix=np.diag([3,3,2]),phonon_supercell_matrix=np.diag([6,6,2]))
p3.generate_displacements(distance=0.03,cutoff_pair_distance=cut)
sc3=[s for s in p3.supercells_with_displacements if s is not None]
print('fc3 disps',len(p3.supercells_with_displacements),'non-None',len(sc3),'fc2 disps',len(p3.phonon_supercells_with_displacements),flush=True)
if len(sys.argv)>2:
    calc=mace_mp(model='medium-omat-0', dispersion=True, default_dtype='float64', device='cpu')
    def forces(scs):
        out=[];t=time.time()
        for i,s in enumerate(scs):
            if s is None: out.append(np.zeros((len(scs[0]) if scs[0] is not None else 108,3))); continue
            b=Atoms(s.symbols,cell=s.cell,scaled_positions=s.scaled_positions,pbc=True); b.calc=calc
            f=b.get_forces(); out.append(f-f.mean(0))
            if i%100==0: print(i,len(scs),time.time()-t,flush=True)
        return np.array(out)
    p3.phonon_forces=forces(p3.phonon_supercells_with_displacements)
    p3.forces=forces(p3.supercells_with_displacements)
    p3.produce_fc2(symmetrize_fc2=True); p3.produce_fc3(symmetrize_fc3r=True)
    p3.save(sys.argv[4])
    print('done')
