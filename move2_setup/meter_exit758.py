import time,os,json,subprocess,sys
from pathlib import Path
E=Path(__file__).resolve().parents[1];pid=int(sys.argv[1]) if len(sys.argv)>1 else 3311111;p=Path(f'/proc/{pid}/stat')
if p.exists():
 ticks=float(p.read_text().split()[21])/os.sysconf('SC_CLK_TCK');boot=float(next(s.split()[1] for s in Path('/proc/stat').read_text().splitlines() if s.startswith('btime ')));start=boot+ticks;samples=[]
 while p.exists():
  v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip();samples.append([time.time(),int(v)]);time.sleep(2)
 out=dict(pid=pid,start_epoch_from_proc=start,exit_observed_epoch=time.time(),cuda_process_lifetime_upper_s=time.time()-start,device_memory_samples_MiB=samples)
 (E/('outputs/profile_process_lifetime_'+str(pid)+'.json')).write_text(json.dumps(out,indent=2));print(out)
