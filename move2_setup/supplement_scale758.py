from setup758 import *
# Supplemental legal 25-mm scale fixture: initial 5-mm native footprint has zero scale response.
P['fixture']['scale']=[.025,.025]
rr=torch.arange(200,device=DEV)[:,None];cc=torch.arange(256,device=DEV)[None,:];W=torch.sin(rr*.27)+torch.cos(cc*.19)
base=render(fixture(torch.tensor(0.,device=DEV),'scale')).detach()
def fun(t):return (render(fixture(t,'scale')).double()*W).sum()/base.double().sum()
t=torch.tensor(0.,device=DEV,requires_grad=True);v=fun(t);ad=float(torch.autograd.grad(v,t)[0]);fd=[]
for h in P['derivative']['h']:
 with torch.no_grad():fd.append(float((fun(torch.tensor(h,device=DEV))-fun(torch.tensor(-h,device=DEV)))/(2*h)))
close=lambda a,b:abs(a-b)<=max(1e-6,.05*max(abs(a),abs(b)))
out=dict(device=DEV,scale_m=[.025,.025],ad=ad,fd=fd,informative=ad!=0,settled=close(fd[-1],fd[-2]),agreement=close(ad,fd[-1]));dump(Path('outputs/scale_supplement.json'),out);print(out)
