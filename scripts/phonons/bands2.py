import json, numpy as np, warnings; warnings.filterwarnings('ignore')
import phonopy
from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
ph=phonopy.load('ph_medium-omat-0_d3.yaml')
path=[[[0,0,0],[.5,0,0],[1/3,1/3,0],[0,0,0],[0,0,.5]]]
qp,con=get_band_qpoints_and_path_connections(path,npoints=41)
ph.run_band_structure(qp,path_connections=con)
bs=ph.get_band_structure_dict()
d=np.concatenate(bs['distances']); f=np.concatenate(bs['frequencies'])
ticks=[bs['distances'][0][0]]+[x[-1] for x in bs['distances']]
json.dump({'x':d.round(5).tolist(),'f':f.round(4).tolist(),'ticks':np.round(ticks,5).tolist(),'labels':['Γ','M','K','Γ','A'],
  'gamma_cm1':(ph.get_frequencies([0,0,0])*33.356).round(1).tolist()},open('bands_relaxed.json','w'))
print(len(d), f.min(), f.max())
