from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def build():
 r=[json.loads(p.read_text()) for p in sorted((E/'outputs/half').glob('*.json'))];g=json.loads((E/'outputs/geometry.json').read_text())['halves']
 cap=json.loads((E/'outputs/capture.json').read_text());reg=json.loads((E/'outputs/regression.json').read_text())
 meta=dict(half_results=r,gpu_unquantized_maxabs=max(v['maxabs'] for v in cap['parity']),gpu_unquantized_max_rel_l2=max(v['rel_l2'] for v in cap['parity']),absent_key_checks=sum(v['absent_key_bitwise'] is True for v in cap['parity']),captured_frames=len(cap['records']),regression=reg)
 elig={term:[d for d in ('dec8','nov18','nov25') if all(any(v['tag']==f'{w}_{d}_{h}' and v['status'][term] in ('YES','NO') for v in r) for w in ('twin','real') for h in 'AB')] for term in ('LEG','AZIMUTH')}
 qualified={term:[d for d in ('dec8','nov18','nov25') if all(any(v['tag']==f'{w}_{d}_{h}' and v['status'][term]=='YES' for v in r) for w in ('twin','real') for h in 'AB')] for term in ('LEG','AZIMUTH')}
 meta.update(eligible_dives=elig,qualifying_dives=qualified,decision='UNAVAILABLE',reason='Fewer than two eligible twin-real A/B dive pairs; missing evidence is not NONE',maps_added=0,real_strict_pipes=0)
 dump(E/'outputs/decision.json',meta)
 labels=[v['tag'].replace('twin_','Twin ').replace('real_','Real ').replace('_',' ') for v in r];vals=[max(v.get('conditioning',{}).get('vif',[0])) for v in r]
 fig,ax=plt.subplots(figsize=(8,8));y=np.arange(len(r));ax.barh(y,vals,color=['#d95745' if v>4 else '#37809f' for v in vals]);ax.axvline(4,color='black',ls='--',label='Maximum allowed: 4');ax.set_yticks(y,labels,fontsize=11);ax.invert_yaxis();ax.set_xlabel('Gain / leg-ratio variance inflation after nuisance removal',fontsize=11);ax.set_title('The echoes cannot yet identify a law correction',fontsize=15,pad=18);ax.legend(loc='lower right')
 for i,v in enumerate(r):
  txt='confounded' if vals[i]>4 else ('recovery failed' if v.get('plants') else 'unavailable')
  ax.text(vals[i]+.2,i,txt,va='center',fontsize=9)
 ax.set_xlim(0,max(vals)*1.4);fig.tight_layout();fig.savefig(E/'figs/785_availability.png',dpi=150);plt.close(fig)
 # Three representative real/twin/predicted frames rendered as physical fan sectors.
 fig,axes=plt.subplots(3,3,figsize=(9,10),sharex=True,sharey=True)
 for row,d in enumerate(('dec8','nov18','nov25')):
  zt=np.load(OLD/f'outputs/frames/twin_{d}_A.npz');zr=np.load(OLD/f'outputs/frames/real_{d}_A.npz');p=np.load(E/f'outputs/contributions/{d}_A/0.npz');a=zt['coef'][:2];sur=np.clip(p['emissions'].astype(float).sum(1),0,1);sur[:,:10]=0
  from scipy.ndimage import uniform_filter
  pred=uniform_filter(np.einsum('c,chw->hw',a,sur),size=3,mode='mirror');az=zt['az'];rg=zt['rng'];A,D=np.meshgrid(az,rg);xx=-D*np.sin(A);yy=D*np.cos(A)
  ims=[zr['target'][0].astype(float),pred,zt['target'][0].astype(float)];vmax=max(np.quantile(np.concatenate([im.ravel() for im in ims]),.999),.02)
  for col,im in enumerate(ims):
   ax=axes[row,col];ax.pcolormesh(xx,yy,im,cmap='magma',vmin=0,vmax=vmax,shading='auto',rasterized=True);ax.set_aspect('equal');ax.set_xlim(-1.6,1.6);ax.set_ylim(.5,2.8);ax.set_facecolor('#080817');ax.tick_params(labelsize=9)
   if row==0:ax.set_title(['Real pool echo','Fixed pipe prediction','Simulated twin echo'][col],fontsize=12)
   if col==0:ax.set_ylabel(d+'\nForward distance (m)',fontsize=11)
   if row==2:ax.set_xlabel('Sideways distance (m)',fontsize=10)
 fig.suptitle('Fixed cube geometry: matching echo location is not matching its law',fontsize=14);fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(E/'figs/785_echo_fans.png',dpi=140);plt.close(fig)
 captions={
 '785_availability.png':'This chart tests whether echoes from the pool cube can separate overall brightness from relative leg strength. Blue bars pass the variance-inflation limit; red bars exceed the dashed limit of four, meaning those effects are confounded. A usable law decision would also need successful planted-signal recovery on two dives, in both halves. The failures shown leave the law choice unavailable.',
 '785_echo_fans.png':'These are sonar fans for three dives: real pool echoes on the left, the fixed pipe-surface prediction in the middle, and the simulated twin on the right. Bright yellow means stronger echo and purple means weaker echo; each row shares one brightness scale. A matching law would reproduce echo location, relative strength and spread. The differing patterns motivate the census, but the availability failures prevent a law nomination.'}
 dump(E/'figs/captions.json',captions)
if __name__=='__main__':build()
