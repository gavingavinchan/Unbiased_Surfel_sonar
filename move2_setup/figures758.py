import os
from pathlib import Path
E=Path(__file__).resolve().parents[1];os.environ['MPLCONFIGDIR']=str(E/'.mplconfig')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np,json,itertools
V=np.array(list(itertools.product([-.3175,.3175],repeat=3)));edges=[(a,b) for a,b in itertools.combinations(V,2) if np.sum(a!=b)==1]
captions={}
for half in 'AB':
 q=np.load(E/f'outputs/start_quads_{half}.npy');fig=plt.figure(figsize=(10,10));fig.suptitle(f'Nov25 half {half}: converted start only\nGrey: nominal pipes   Orange: unfitted patches',fontsize=20)
 for k,(name,el,az) in enumerate([('Top',90,-90),('Front',0,-90),('Side',0,0),('Corner',28,-48)]):
  ax=fig.add_subplot(2,2,k+1,projection='3d');ax.set_proj_type('ortho')
  for a,b in edges:ax.plot(*np.array([a,b]).T,color='.4',linewidth=4,alpha=.6)
  ax.add_collection3d(Poly3DCollection(q,facecolors='#e07825',edgecolors='none',alpha=.65,rasterized=True))
  for setlim in [ax.set_xlim,ax.set_ylim,ax.set_zlim]:setlim(-.7,.7)
  ax.set_box_aspect([1,1,1],zoom=1.35);ax.view_init(el,az);ax.set_title(name,fontsize=17);ax.set_axis_off()
 fig.text(.5,.045,'No fit completed. Patch rings are an initialization prior,\nnot sonar-reconstructed pipe skins.',ha='center',fontsize=16)
 fig.subplots_adjust(left=0,right=1,top=.88,bottom=.1,wspace=0,hspace=0)
 name=f'converted_start_{half}.png';fig.savefig(E/'figs'/name,dpi=130);plt.close(fig)
 captions[name]=f'Four views of the Nov25 half {half} converted start, in the shared cube frame. Grey lines mark the nominal PVC pipe axes from the photo reference; orange shows every unfitted surface patch. A correct reconstruction would surround the grey pipes and cover their full lengths. These rings only convert the sonar seed into a starting surface; no fitting or geometry gain is shown.'
# No full-profile completion implied by the partial timing curve.
p=E/'outputs/profile_bound_B_bearing.json'
if not p.exists():p=E/'outputs/profile_bound_B.json'
if p.exists():
 r=json.loads(p.read_text());fig,ax=plt.subplots(figsize=(9,6));x=np.arange(1,len(r['frame_seconds'])+1);ax.plot(x,np.cumsum(r['frame_seconds']),color='#e07825',lw=3);ax.axhline(300,color='.35',ls='--',lw=2);ax.set_xlabel('Training frames rendered (of 1,215)',fontsize=15);ax.set_ylabel('Seconds spent rendering',fontsize=15);ax.set_title('One-channel rendering exceeds the fit provision',fontsize=17);ax.text(.03,.82,f"{r['frames_complete']} / 1,215 frames in {r['render_s']:.1f} s\nNo gradients, brightness solve or point echoes included",transform=ax.transAxes,fontsize=14,va='top');ax.tick_params(labelsize=12);fig.tight_layout();fig.savefig(E/'figs/render_provision.png',dpi=130);plt.close(fig)
 captions['render_provision.png']='Timing of the native renderer on the larger Nov25 training half. Orange is cumulative time for one echo channel; the dashed grey line is the entire 300-second fit provision. Completing all 1,215 frames below the line is necessary even before solving brightness or moving patches. This run crosses the line while most frames remain, so this serial implementation cannot supply a complete matched fit.'
(E/'figs/captions.json').write_text(json.dumps(captions,indent=2))
