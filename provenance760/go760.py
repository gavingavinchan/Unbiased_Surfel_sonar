"""760 GO record from the measured start profiles (same arithmetic as written inline during the run)."""
import json
p=json.load(open('outputs/startprof760.json'))['results']; S=json.load(open('configs/seal760.json'))
P={h:p[h]['pass_s']+p[h]['nnls_s'] for h in 'AB'}; N={h:p[h]['frames'] for h in 'AB'}
fc=dict(spent_startprof=40.98, check_start=2*125*0.42+20, arms=4*(300+20), heldout=3*(61+63)*0.42+2*20, check_final=4*125*0.42+20); fc['total']=sum(fc.values())
go=dict(P_final_s=P,N_k=N,forecast_gpu_s=fc,cap_gpu_s=S['gpu_cap_s'],line85=.85*S['gpu_cap_s'],go=fc['total']<=.85*S['gpu_cap_s'],
 note='frame time 0.42 s = 774 step-3 slowest post-warm-up check frame; Nov18 start-profile frame median 0.31 s; 20 s start-up per process')
json.dump(go,open('outputs/go760.json','w'),indent=1); print(go)
