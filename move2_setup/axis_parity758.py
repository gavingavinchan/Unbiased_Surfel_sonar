"""Generic independent axis-coordinate check, all station samples/all half frames.
No reference, peaks, or scoring imports. Physical skin is a separate unpassed gate.
"""
from setup758 import *
import csv
rows={int(r['timestamp_ms']):r for r in csv.DictReader(open(R/'data/real_cube_nov25_ballpose_v1/poses.csv'))};S=np.array(json.loads((R/'data/cube_frame_three_dives_v1/frame.json').read_text())['dives']['nov25']['shared_from_dive']);out={}
for half in 'AB':
 g=dict(np.load(E/f'outputs/start_{half}.npz'));x=g['axis_samples'];X=torch.tensor(x,dtype=torch.float32);mr=ma=0.;count=0
 for ms in g['timestamps_ms']:
  guard();r=rows[int(ms)];T=S@np.array([[float(r[f'T{i}{j}']) for j in range(4)] for i in range(4)])
  q=(x-T[:3,3])@T[:3,:3];rr=np.linalg.norm(q,axis=1)-.01065-.0488;aa=np.degrees(np.arctan2(q[:,1],q[:,0]));col=(60-aa-1.8)/120*256-.5
  c=SimpleNamespace(image_height=200,image_width=256,world_view_transform=torch.tensor(np.linalg.inv(T@BASIS).T,dtype=torch.float32));p=GR.sonar_project_points(X,c,cfg)
  # Convert native physical point range to the AXIS path by subtracting radius ONCE.
  nrr=p.range_vals.detach().numpy()-.01065-.0488;ncol=p.col.detach().numpy()-1.8/120*256
  mr=max(mr,float(abs(rr-nrr).max()));ma=max(ma,float(abs(col-ncol).max())*120/256);count+=len(x)
 out[half]=dict(samples_times_frames=count,max_range_error_m=mr,max_bearing_error_deg=ma,passed=mr<=.001 and ma<=.05)
dump(Path('outputs/axis_parity.json'),out);print(json.dumps(out,indent=2))
