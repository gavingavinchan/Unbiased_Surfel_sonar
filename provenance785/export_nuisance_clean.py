"""Post-gate provenance export and 779 clean-treatment identity, no new law test."""
from fit785 import *
import importlib.util
P=next(X.glob('779-*'));spec=importlib.util.spec_from_file_location('parity779',P/'scripts/parity779.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
N=next(X.glob('775-*'));out=E/'outputs/nuisance';out.mkdir(exist_ok=True);rec=[]
for d in ('dec8','nov18','nov25'):
 for h in 'AB':
  half=f'{d}_{h}'
  for w in ('twin','real'):
   z=np.load(OLD/f'outputs/frames/{w}_{half}.npz');coef=z['coef'];np.savez_compressed(out/f'{w}_{half}.npz',channel_coefficients=coef[:2],point_coefficients=coef[2:10],background_coefficients=coef[10:],background=(BG@coef[10:]).reshape(200,256))
  s=np.load(TWIN/f'outputs/synth/{half}.npz');n=np.load(N/f'outputs/noise/{half}.npz');img=s['img'].astype(np.float32);noise=n['noise_raw'].astype(np.float16).astype(np.float32);clean=ref.blur3((img-noise)/255).astype(np.float32);old=ref.load(f'twin_{half}')['A'];assert np.array_equal(clean,old)
  np.savez_compressed(out/f'clean_preview_{half}.npz',clean=clean[0],timestamp_ms=s['ms'][0])
  rec.append(dict(half=half,clean_treatment_bitwise779=True,quantization_half_ulp_grey=float(np.spacing(np.float16(s['img'].max()))/2),noisy_target_treatment='776 saved float16 positive above-row-median then blur3/255; not clean subtraction'))
dump(E/'outputs/clean_treatment_identity.json',rec)
