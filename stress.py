"""Fresh paired simulation. Fixed policies, transaction cost break-evens and marked drawdown."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from hedge import paths,execute,book,Band,SEEDS,PRICE,X,D,V,H,N,RISK,write

def load_nets(out,dev):
    models=[]
    for seed in SEEDS:
        f=out/f'band-{seed}.pt'
        if f.exists():
            net=Band()
            net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
            models.append(net.eval().to(dev))
    assert len(models)==(1 if json.loads((out/'run.json').read_text())['quick'] else 3)
    return models

@torch.no_grad()
def simulate(out,dev,quick):
    torch.manual_seed(612904)
    models=load_nets(out,dev)
    fixed=float(json.loads((out/'run.json').read_text())['fixed_band'])
    tab=torch.tensor(D.ravel(),dtype=torch.float32,device=dev)
    vals=torch.tensor(V.ravel(),dtype=torch.float32,device=dev)
    n=1024 if quick else 16384
    batches=8 if quick else 128
    results=[]; ci=[]; marks=[]
    for tag,sigma,jump in [('low',.07,False),('base',.10,False),('high',.15,False),('jump',.10,True)]:
        a=[]
        for _ in range(batches):
            pack=paths(n,sigma,dev,tab,jump)
            s,alive,pay,d,f=pack
            w=torch.stack([net(f) for net in models]).mean(0)
            # Value for daily marks uses the fixed pricing model even under misspecification.
            idx=((s.log()-float(X[0]))/float(X[1]-X[0])).clamp(0,len(X)-1)
            left=idx.long().clamp(max=len(X)-2); u=idx-left
            loc=left+torch.arange(N+1,device=dev)*len(X)
            mtm=((1-u)*vals[loc]+u*vals[loc+1])*1e4
            mtm[:,:-1]*=alive;mtm[:,-1]=pay;mtm[:,0]=PRICE
            group=[]
            for width in (None,fixed,w):
                h=execute(d,alive,width); zero=torch.zeros_like(h[:,:1])
                cost=torch.diff(torch.cat([zero,h,zero],1),dim=1).abs()*s
                pnl=h*torch.diff(s,dim=1)*1e4
                err=pay-PRICE-pnl.sum(1)
                equity=PRICE-mtm+torch.cat([zero,pnl.cumsum(1)],1)-cost.cumsum(1)
                equity=torch.cat((zero,equity),1)
                dd=(torch.cummax(equity,dim=1).values-equity).amax(1)
                group.append(torch.stack([(err**2).mean()/(2*RISK),cost.sum(1).mean(),dd.mean(),
                                   (equity[:,-1]+err+cost.sum(1)).abs().max()]))
            a.append(torch.stack(group))
        a=torch.stack(a).cpu().numpy().astype(float)
        assert a[:,:,3].max()<.02
        means=a.mean(0)
        rng=np.random.default_rng(713)
        ix=rng.integers(0,batches,size=(20000,batches))
        for k,name in enumerate(['delta','fixed','band']):
            marks.append(dict(scenario=tag,rule=name,n=n*batches,mean_mdd_bp=means[k,2],max_ledger_discrepancy_bp=a[:,k,3].max()))
            for fee in (0.,.25,.5,.75,1.,1.5,2.,3.):
                results.append(dict(scenario=tag,rule=name,n=n*batches,fee_bp=fee,score=means[k,0]+fee*means[k,1]))
            if k==2: continue
            diff=a[:,2,:2]-a[:,k,:2]
            boot=diff[ix].mean(1)
            bounds=np.quantile(boot.sum(1),[.05/16,1-.05/16])
            gap=diff.mean(0)
            ci.append(dict(scenario=tag,reference=name,n=n*batches,score_gap=gap.sum(),low= bounds[0],high=bounds[1],
                      error_penalty_gap=gap[0],cost_gap=gap[1],break_even=-gap[0]/gap[1] if abs(gap[1])>1e-9 else ''))
        print('STRESS',tag,n*batches,flush=True)
    write(out/'frontier.csv',results);write(out/'simultaneous.csv',ci);write(out/'drawdown.csv',marks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--device',default='cpu')
    p.add_argument('--quick',action='store_true'); a=p.parse_args()
    torch.set_num_threads(4);simulate(a.out,a.device,a.quick)
