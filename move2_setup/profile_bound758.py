"""One-channel full-half render lower bound on any mandated final NNLS refit.
No targets, amplitudes or geometry updates. Stops once rendering alone exceeds 300s.
"""
from setup758 import *
import csv
half='B';g=dict(np.load(E/f'outputs/start_{half}.npz'));dev='cuda'
rows={int(r['timestamp_ms']):r for r in csv.DictReader(open(R/'data/real_cube_nov25_ballpose_v1/poses.csv'))}
S=np.array(json.loads((R/'data/cube_frame_three_dives_v1/frame.json').read_text())['dives']['nov25']['shared_from_dive'])
f=lambda a:torch.tensor(a,dtype=torch.float32,device=dev)
m=model(f(g['xyz']),f(g['rotation']),f(np.log(g['scale'])),f(np.log(g['opacity']/(1-g['opacity']))),f(g['weights']))
cfg=build_debug_sonar_config({'SONAR_RANGE_ORIGIN':'.0488','SONAR_RANGE_SPAN':'3','SONAR_PIXEL_CENTER_OFFSET':'.5','SONAR_POSE_MODE':'poses_are_sonar'},device=dev)
t=time.monotonic();torch.cuda.reset_peak_memory_stats();times=[];energies=[]
for j,ms in enumerate(g['timestamps_ms']):
 guard();r=rows[int(ms)];T=S@np.array([[float(r[f'T{i}{k}']) for k in range(4)] for i in range(4)])
 
 # Frozen working bearing: native column = (60 - azimuth + bearing)/120*256-.5.
 # Rotate only the sensor coordinate axes about its own up direction; origin unchanged.
 J=np.eye(4);J[:3,:3]=Rotation.from_euler('z',-1.8,degrees=True).as_matrix();T=T@J
 c=SimpleNamespace(image_height=200,image_width=256,world_view_transform=f(np.linalg.inv(T@BASIS).T))
 tt=time.monotonic()
 with torch.no_grad():F=GR.render_sonar(c,m,torch.zeros(3,device=dev),cfg,use_range_attenuation=False)['render'][0]
 torch.cuda.synchronize();times.append(time.monotonic()-tt);energies.append(float(F.square().double().sum()))
 out=dict(half=half,frames_total=len(g['timestamps_ms']),frames_complete=j+1,render_s=time.monotonic()-t,frame_seconds=times,energy=energies,peak_vram_bytes=torch.cuda.max_memory_allocated(),updates=0,channels=1,nnls=False,method='serial native frame rendering, one channel, frozen converted start',complete=(j+1==len(g['timestamps_ms'])),provision_s=300)
 dump(Path('outputs/profile_bound_B_bearing.json'),out)
 if j%10==0:print(j+1,out['render_s'],flush=True)
 if out['render_s']>300:break
print(json.dumps({k:v for k,v in out.items() if k not in ['frame_seconds','energy']}),flush=True)
