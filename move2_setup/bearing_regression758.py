from setup758 import *
import csv
rows={int(r['timestamp_ms']):r for r in csv.DictReader(open(R/'data/real_cube_nov25_ballpose_v1/poses.csv'))};S=np.array(json.loads((R/'data/cube_frame_three_dives_v1/frame.json').read_text())['dives']['nov25']['shared_from_dive']);g=dict(np.load(E/'outputs/start_B.npz'));X=torch.tensor(g['axis_samples'],dtype=torch.float32);mx=0.
J=np.eye(4);J[:3,:3]=Rotation.from_euler('z',-1.8,degrees=True).as_matrix()
for k in np.linspace(0,len(g['timestamps_ms'])-1,20).astype(int):
 r=rows[int(g['timestamps_ms'][k])];T=S@np.array([[float(r[f'T{i}{j}']) for j in range(4)] for i in range(4)])
 cs=[SimpleNamespace(image_height=200,image_width=256,world_view_transform=torch.tensor(np.linalg.inv(U@BASIS).T,dtype=torch.float32)) for U in [T,T@J]]
 a,b=[GR.sonar_project_points(X,c,cfg).col.detach().numpy() for c in cs]
 mx=max(mx,float(abs(a-1.8/120*256-b).max()))
out=dict(frames=20,stations=len(X),max_column_error=mx,bearing_deg=-1.8,passed=mx<.001);dump(Path('outputs/bearing_regression.json'),out);print(out)
