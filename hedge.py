"""Daily up-and-out call, zero domestic and foreign rates. Synthetic paths only."""
import argparse, csv, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from grid import grid, N,H,VOL
SEEDS=(137,239,419)
FEE=1.
RISK=60.
X,V,D=grid()
PRICE=np.interp(0,X,V[0])*1e4

def write(file,rows):
    with open(file,'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)

class Band(nn.Module):
    def __init__(self):
        super().__init__()
        self.ml=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.ml[-1].weight); nn.init.constant_(self.ml[-1].bias,-1.8)
    def forward(self,f):
        z=self.ml(f)
        return .25*torch.sigmoid(z)

def inputs(s,d):
    tau=(N-torch.arange(N,device=s.device,dtype=s.dtype))/N
    return torch.stack(((s-1)*30,d,tau.expand_as(d),(H-s)/(VOL*(N/252*tau).sqrt())),dim=-1)

def paths(n,vol,dev,tab,jump=False):
    z=torch.randn(n,N,device=dev)
    step=z*(vol/np.sqrt(252))-.5*vol**2/252
    if jump:
        # 1% daily probability of a +/- 2% relative move with conditional mean one.
        u=torch.rand_like(step)
        step+=torch.where(u<.005,np.log(1.02),torch.where(u<.01,np.log(.98),0.))
    s=torch.cat([torch.ones(n,1,device=dev),step.cumsum(1).exp()],dim=1)
    alive=(s>=H).float().cumsum(1)==0
    pay=(s[:,-1]-1).relu()*alive[:,-1]*1e4
    spots=s[:,:-1]
    index=((spots.log()-float(X[0]))/float(X[1]-X[0])).clamp(0,len(X)-1)
    left=index.long().clamp(max=len(X)-2)
    w=index-left
    idx=left+torch.arange(N,device=dev)*len(X)
    d=(1-w)*tab[idx]+w*tab[idx+1]
    return s,alive[:,:-1],pay,d,inputs(spots,d)

def execute(d,alive,width):
    if width is None: return d*alive
    if isinstance(width,float):
        lo,hi=d-width,d+width
    else:
        lo,hi=d-width[:,:,0],d+width[:,:,1]
    h=torch.zeros_like(d[:,0]); held=[]
    for t in range(N):
        h=torch.maximum(lo[:,t],torch.minimum(hi[:,t],h))*alive[:,t]
        held.append(h)
    return torch.stack(held,1)

def book(data,width):
    s,alive,pay,d,f=data
    h=execute(d,alive,width)
    diff=torch.diff(torch.cat((torch.zeros_like(h[:,:1]),h,torch.zeros_like(h[:,:1])),1),dim=1)
    fees=(diff.abs()*s).sum(1)
    gain=h*torch.diff(s,dim=1)*1e4
    err=pay-PRICE-gain.sum(1)
    return err,fees

def score(err,fee):
    # Loss in bp-equivalent units, with quadratic pre-cost tracking error.
    return err**2/(2*RISK)+FEE*fee

def train(out,tab,a):
    dev=a.device; small=a.quick
    torch.manual_seed(9001)
    va=paths(4096 if small else 65536,VOL,dev,tab)
    trials=[]
    with torch.no_grad():
        for width in (0.,.005,.01,.02,.03,.04,.06,.08,.12,.18):
            e,c=book(va,width)
            trials.append(dict(width=width,objective=score(e,c).mean().item()))
    write(out/'widths.csv',trials)
    best_width=min(trials,key=lambda r:r['objective'])['width']
    logs=[]; nets=[]
    for seed in (SEEDS[:1] if small else SEEDS):
        torch.manual_seed(seed)
        model=Band().to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=.004)
        steps=12 if small else 800
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0002)
        best=float('inf')
        for step in range(1,steps+1):
            pack=paths(512 if small else 4096,VOL,dev,tab)
            e,c=book(pack,model(pack[-1]))
            loss=score(e,c).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step();sch.step()
            if step%50==0 or step==steps:
                with torch.no_grad():
                    v=score(*book(va,model(va[-1]))).mean().item()
                    logs.append(dict(seed=seed,step=step,validation=v))
                    if v<best:
                        best=v; state={k:b.detach().cpu().clone() for k,b in model.state_dict().items()}
                if step%200==0:print('STEP',seed,step,round(v,4),flush=True)
        torch.save(state,out/f'band-{seed}.pt')
        model.load_state_dict(state); nets.append(model.eval())
        print('FIT',seed,'VALID',round(best,5),flush=True)
    write(out/'learning.csv',logs)
    return nets,best_width

def action(nets,dev):
    # A grid of examples assumes no prior KO and spot observed just before the rebalance.
    spots=np.array([.97,.98,.99,1.,1.005,1.01,1.015,1.02,1.025,1.03,1.035,1.039,1.04])
    ss=torch.tensor(np.repeat(spots[:,None],N,axis=1),device=dev,dtype=torch.float32)
    dd=np.array([np.interp(np.log(spots),X,u) for u in D]).T
    f=inputs(ss,torch.tensor(dd,device=dev,dtype=torch.float32))
    w=torch.stack([net(f) for net in nets]).mean(0).cpu().numpy()
    rows=[]
    for t in range(N):
        for j,s in enumerate(spots):
            v=dd[j,t] if s<H else 0.
            lo,hi=(v-w[j,t,0],v+w[j,t,1]) if s<H else (0.,0.)
            for prior in (-.5,-.2,0.,.1,.3,.5):
                h=float(np.clip(prior,lo,hi))
                rows.append(dict(days_left=N-t,spot=s,prior=prior,delta=v,low=lo,high=hi,target=h,trade=h-prior))
    return rows

def evaluate(nets,bw,tab,a):
    dev=a.device; out=a.out; size=8192 if a.quick else 262144
    torch.manual_seed(4097)
    rows=[]; paired=[]; reps=[]; cases=[]
    with torch.no_grad():
        write(out/'actions.csv',action(nets,dev))
        for scenario,vol,jump in [('base',.10,False),('quiet',.07,False),('high',.15,False),('jumps',.1,True)]:
            bucket={}; pays=[]; near=[]; touched=[]
            for i in range(0,size,8192):
                pack=paths(8192,vol,dev,tab,jump)
                s,alive,pay,d,f=pack
                pays.append(pay.cpu().numpy())
                near.append((((s[:,:-1]>=1.03)&alive).any(1)).cpu().numpy())
                touched.append((s.max(1).values>=H).cpu().numpy())
                ww=[net(f) for net in nets]
                combined=torch.stack(ww).mean(0)
                rules={'delta':None,'fixed':bw,'band':combined}
                if scenario=='base':
                    for k,v in enumerate(ww):rules['seed'+str(SEEDS[k])]=v
                if i==0 and scenario=='base':
                    h=execute(d,alive,combined)
                    j=int(torch.where(((s[:,:-1]>1.03)&alive).any(1)&(s[:,-1]<H)&(~alive[:,-1]))[0][0].item())
                    sh=s[j].cpu().numpy(); hh=h[j].cpu().numpy(); aa=alive[j].cpu().numpy()
                    for t in range(N+1):
                        old=0. if t==0 else float(hh[t-1])
                        new=float(hh[t]) if t<N else 0.
                        cases.append(dict(step=t,spot=sh[t],active=int(aa[t]) if t<N else 0,
                            old=old,target=new,trade=new-old,fee_bp=abs(new-old)*sh[t],
                            gain_bp=old*(float(sh[t])-float(sh[t-1]))*1e4 if t else 0.))
                for name,w in rules.items():
                    v=torch.stack(book(pack,w),dim=1).cpu().numpy().astype('d')
                    bucket.setdefault(name,[]).append(v)
            pay=np.concatenate(pays); near=np.concatenate(near); touched=np.concatenate(touched)
            values={k:np.vstack(v) for k,v in bucket.items()}
            assert np.all(pay[touched]==0) and (pay>=0).all()
            for name,v in values.items():
                e,c=v.T
                for fee in (0.,1.,3.):
                    net=e+fee*c
                    tail=np.sort(net)[-int(np.ceil(.025*size)):].mean()
                    rows.append(dict(scenario=scenario,rule=name,fee_bp=fee,n=size,ko=touched.sum(),near_n=near.sum(),
                        mc_price_bp=pay.mean(),rmse_bp=np.mean(e**2)**.5,mean_cost_bp=fee*c.mean(),mean_loss_bp=net.mean(),
                        es975_bp=tail,near_rmse_bp=np.mean(e[near]**2)**.5,objective_bp=np.mean(e**2)/(2*RISK)+fee*c.mean()))
                if scenario=='base':
                    for r,(a1,b1) in enumerate(zip(np.split(e,128),np.split(c,128))):
                        reps.append(dict(rule=name,batch=r,n=len(a1),rmse=np.mean(a1**2)**.5,cost=b1.mean(),
                            es975=np.sort(a1+b1)[-int(np.ceil(.025*len(a1))):].mean(),objective=score(a1,b1).mean()))
            for other in ('fixed','delta'):
                diff=score(*values['band'].T)-score(*values[other].T)
                rng=np.random.default_rng(394)
                batch=diff.reshape(128,-1).mean(1)
                z=batch[rng.integers(128,size=(4000,128))].mean(1)
                paired.append(dict(scenario=scenario,reference=other,mean=diff.mean(),
                                   low95=np.quantile(z,.025),high95=np.quantile(z,.975)))
            print('TEST',scenario,size,int(touched.sum()),flush=True)
    for f,r in [('summary',rows),('paired',paired),('batches',reps),('path',cases)]:write(out/(f+'.csv'),r)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--device',default='cpu')
    p.add_argument('--quick',action='store_true'); a=p.parse_args()
    start=time.time();torch.set_num_threads(4)
    a.out.mkdir(parents=True,exist_ok=False)
    tab=torch.tensor(D.ravel(),dtype=torch.float32,device=a.device)
    print('GRID',round(PRICE,6),'DEVICE',a.device,flush=True)
    nets,bw=train(a.out,tab,a)
    evaluate(nets,bw,tab,a)
    info=dict(device=a.device,hardware=torch.cuda.get_device_name(0) if a.device=='cuda' else platform.machine(),
        torch=torch.__version__,numpy=np.__version__,seconds=time.time()-start,quick=a.quick,
        price_bp=PRICE,fixed_band=bw,paths_per_fit=6144 if a.quick else 800*4096,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        grid_sha256=hashlib.sha256(Path('grid.py').read_bytes()).hexdigest())
    (a.out/'run.json').write_text(json.dumps(info,indent=2));print('DONE',info)
if __name__=='__main__':main()
