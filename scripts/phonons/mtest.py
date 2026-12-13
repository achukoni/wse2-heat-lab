import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from mace.calculators import mace_mp
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
model=sys.argv[1]; disp=sys.argv[2]=='d3'
a,c,z=3.282,12.96,0.621
cell=[[a,0,0],[-a/2,a*np.sqrt(3)/2,0],[0,0,c]]
frac=np.mod([[1/3,2/3,1/4],[2/3,1/3,3/4],[1/3,2/3,z],[2/3,1/3,z+.5],[2/3,1/3,1-z],[1/3,2/3,.5-z]],1)
at=Atoms('W2Se4',scaled_positions=frac,cell=cell,pbc=True)
calc=mace_mp(model=model, dispersion=disp, default_dtype='float64', device='cpu')
at.calc=calc
BFGS(FrechetCellFilter(at),logfile=None).run(fmax=1e-4,steps=400)
cp=at.cell.cellpar()
u=PhonopyAtoms(symbols=at.get_chemical_symbols(),cell=at.cell[:],scaled_positions=at.get_scaled_positions())
ph=Phonopy(u,supercell_matrix=np.diag([6,6,2])); ph.generate_displacements(distance=0.01)
F=[]
for sc in ph.supercells_with_displacements:
    b=Atoms(sc.symbols,cell=sc.cell,scaled_positions=sc.scaled_positions,pbc=True); b.calc=calc; f=b.get_forces(); F.append(f-f.mean(0))
ph.forces=np.array(F); ph.produce_force_constants(); ph.symmetrize_force_constants()
out=[]
for q in ([.5,0,0],[1/3,1/3,0],[0,0,.5],[0,0,0],[.25,0,0]):
    out.append(np.round(ph.get_frequencies(q)[:6],2).tolist())
print(model,disp,'a=%.3f c=%.3f'%(cp[0],cp[2]),'M',out[0],'K',out[1],'A',out[2],'G',out[3][3:6],'Gm/2',out[4])
at.write(f'relaxed_{model}_{sys.argv[2]}.vasp',format='vasp',direct=True)
ph.save(f'ph_{model}_{sys.argv[2]}.yaml')
