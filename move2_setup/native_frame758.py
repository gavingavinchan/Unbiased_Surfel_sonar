"""Bounded native throughput probe; unchanged start, no training update."""
from setup758 import *
import csv,signal
half=sys.argv[1];g=dict(np.load(E/f'outputs/start_{half}.npz'));dev='cuda'
rows={int(r['timestamp_ms']):r for r in csv.DictReader(open(R/'data/real_cube_nov25_ballpose_v1/poses.csv'))}
r=rows[int(g['timestamps_ms'][0])];T=np.array([[float(r[f'T{i}{j}']) for j in range(4)] for i in range(4)]);S=np.array(json.loads((R/'data/cube_frame_three_dives_v1/frame.json').read_text())['dives']['nov25']['shared_from_dive']);T=S@T
# Camera convention basis, native renderer operates right/down/forward.
c=SimpleNamespace(image_height=200,image_width=256,world_view_transform=torch.tensor(np.linalg.inv(T@BASIS).T,dtype=torch.float32,device=dev))
f=lambda a:torch.tensor(a,dtype=torch.float32,device=dev)
m=model(f(g['xyz']),f(g['rotation']),f(np.log(g['scale'])),f(np.log(g['opacity']/(1-g['opacity']))),f(g['weights']))
cfg=build_debug_sonar_config({'SONAR_RANGE_ORIGIN':'.0488','SONAR_RANGE_SPAN':'3','SONAR_PIXEL_CENTER_OFFSET':'.5','SONAR_POSE_MODE':'poses_are_sonar'},device=dev)
t=time.monotonic();torch.cuda.reset_peak_memory_stats();out=dict(half=half,surfels=len(g['xyz']),frame=int(g['frame_index'][0]),timestamp_ms=int(g['timestamps_ms'][0]),updates=0,started=time.time())
dump(Path('outputs')/f'native_frame_{half}.json',out|dict(status='running'))
try:
 guard()
 with torch.no_grad():F=GR.render_sonar(c,m,torch.zeros(3,device=dev),cfg,use_range_attenuation=False)['render'][0]
 torch.cuda.synchronize();out.update(status='complete',wall_s=time.monotonic()-t,energy=float(F.square().double().sum()),peak_vram_bytes=torch.cuda.max_memory_allocated());np.save(E/f'outputs/native_frame_{half}.npy',F.cpu().numpy())
except Exception as e:
 out.update(status='error',wall_s=time.monotonic()-t,error=repr(e),peak_vram_bytes=torch.cuda.max_memory_allocated());raise
finally:dump(Path('outputs')/f'native_frame_{half}.json',out);print(json.dumps(out),flush=True)
