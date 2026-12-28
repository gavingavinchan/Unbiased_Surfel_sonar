from pathlib import Path
E=Path.cwd(); old=next(E.parent.glob('777-*'))
t=(old/'scripts/arm777.py').read_text().replace("DV, half, arm = sys.argv[1], sys.argv[2], sys.argv[3]","DV, half, arm, RULE = sys.argv[1:5]")
t=t.replace('fit777_{DV}_{arm}.json','fit780_{DV}_{arm}_{RULE}.json').replace('S[\'eps\'][DV]',"S['eps'][RULE][DV]")
t=t.replace('dict(EPS, opacity=1e-15, points=1e-15)',"dict({'opacity':1e-15, 'points':1e-15}, **EPS)")
t=t.replace("outputs/{DV}","outputs/{RULE}/{DV}")
t=t.replace('out = _orig(*a, **kw)',"""before = {n:(p.detach().clone(), p.grad.detach().abs().double().clone()) for n,p in M.params() if n in ('scaling','opacity')}
    out = _orig(*a, **kw)
    extra = {}
    for n,p in M.params():
        if n not in before: continue
        prev, ag = before[n]; delta=(p.detach()-prev).abs().double().flatten(); ag=ag.flatten()
        order=torch.argsort(ag,descending=True); cum=torch.cumsum(ag[order].square(),0); mask=torch.zeros_like(ag,dtype=torch.bool)
        if float(cum[-1])>0:
            ix=int(torch.searchsorted(cum,.5*cum[-1])); mask[order[:ix+1]]=True
        quant=lambda x: torch.quantile(x,torch.tensor([0.,.1,.5,.9,.99,1.],dtype=torch.float64,device='cuda')).tolist() if x.numel() else None
        extra[n]=dict(zero_gradient_share=float((ag==0).double().mean()),step_quantiles_all=quant(delta),step_quantiles_nonzero=quant(delta[ag>0]),step_quantiles_energy=quant(delta[mask]),energy_share_coordinates=float(mask.double().mean()))""")
t=t.replace('STEP.append(row); return out',"row['groups780']=extra; STEP.append(row); return out")
# Seal is shared name for inherited post compatibility
(E/'scripts/arm780.py').write_text(t)
# New post driver invokes inherited scorer with output names scoped to rule, then enforces corrected gate separately.
t=(old/'scripts/post777.py').read_text().replace("E = Path(__file__).resolve().parents[1];", "RULE = sys.argv[1]; sys.argv = sys.argv[:1]; E = Path(__file__).resolve().parents[1];")
t=t.replace("'outputs/meshes'","f'outputs/{RULE}/meshes'").replace("f'outputs/{d}","f'outputs/{RULE}/{d}").replace("f'outputs/{r", "f'outputs/{RULE}/{r").replace("'outputs/post777.json'","f'outputs/{RULE}/post777.json'")
(E/'scripts/post780base.py').write_text(t)
