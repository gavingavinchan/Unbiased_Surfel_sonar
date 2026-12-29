from common import *
import re
# Every external command that started a CUDA-capable process is charged from process start to exit.
gpu_names=['pilot_failed_cost.txt','pilot_cost.txt','capture_cost.txt','regression_cost.txt']
cost={}
for p in sorted((E/'logs').glob('*cost.txt')):
 if p.name=='pilot_failed_cost.txt' or p.name=='pilot_failed_raster_path_cost.txt':pass
 text=p.read_text();u=re.search(r'User time \(seconds\): ([\d.]+)',text);s=re.search(r'System time \(seconds\): ([\d.]+)',text);w=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)',text)
 if not(u and s and w):continue
 val=0
 for n in w[1].split(':'):val=val*60+float(n)
 cost[p.name]=dict(cpu_s=float(u[1])+float(s[1]),wall_s=val)
# pilot_failed_cost and pilot_failed_raster_path copies are not double-charged; only known original command logs.
keys=['geometry_cost.txt','pilot_failed_cost.txt','pilot_cost.txt','fit_benchmark_cost.txt','attachment_cost.txt','bench_all_cost.txt','capture_cost.txt','windows_cost.txt','regression_cost.txt','science_cost.txt','media_cost.txt','exports_cost.txt']
measured=sum(cost[k]['cpu_s'] for k in keys if k in cost);gpu=sum(cost[k]['wall_s'] for k in gpu_names if k in cost)
dump(E/'outputs/cost.json',dict(commands={k:cost[k] for k in keys if k in cost},measured_cpu_s=measured,prior_783_cpu_reservation_s=30,closure_and_unmetered_cpu_reservation_s=100,charged_cpu_s=measured+130,gpu_process_s=gpu,gpu_cap_s=600,cpu_cap_s=5400))
print('GPU',gpu,'CPU measured',measured,'CPU charged',measured+130)
