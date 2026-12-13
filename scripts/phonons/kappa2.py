import numpy as np, sys, time, json, warnings; warnings.filterwarnings('ignore')
import phono3py
m=[int(x) for x in sys.argv[1].split('x')]
temps=[100,150,200,250,300,400,500,600,700,800,900,1000]
p3=phono3py.load(sys.argv[2], produce_fc=True, symmetrize_fc=True, log_level=0)
p3.mesh_numbers=m
p3.init_phph_interaction()
t=time.time()
p3.run_thermal_conductivity(temperatures=temps, is_isotope=True, write_kappa=False)
tc=p3.thermal_conductivity
k=tc.kappa  # (sigma, temps, 6)
print('mesh',m,'time',round(time.time()-t,1))
for i,T in enumerate(temps): print(T,'kxx %.2f kzz %.2f'%(k[0,i,0],k[0,i,2]))
# export ir modes
freqs=tc.frequencies          # (nir, nb) THz
gv=tc.group_velocities        # (nir, nb, 3) THz*Angstrom
gam=tc.gamma[0]               # (temps, nir, nb) THz (half linewidth)
giso=tc.gamma_isotope[0] if tc.gamma_isotope is not None else 0
w=tc.grid_weights
cell=p3.primitive.cell
rots=p3.primitive_symmetry.pointgroup_operations  # fractional rotations
A=cell.T  # columns are lattice vectors
Rc=[(A@r@np.linalg.inv(A)).round(10).tolist() for r in rots]
out={'mesh':m,'temps':temps,'weights':w.tolist(),'freq_THz':freqs.round(5).tolist(),
     'v_kms':(gv*0.1).round(5).tolist(), # THz*Å = 100 m/s = 0.1 km/s
     'gamma_THz':(np.array(gam)).round(7).tolist(),'gamma_iso_THz':np.array(giso).round(7).tolist(),
     'rot_cart':Rc,'kappa_phono3py':{str(T):[round(k[0,i,0],3),round(k[0,i,2],3)] for i,T in enumerate(temps)},
     'cell_A':cell.round(6).tolist()}
json.dump(out,open(sys.argv[3],'w'))
print('nir',len(w),'sumw',sum(w))
