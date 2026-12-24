"""Independent ledger, boundaries, finite differences, convergence and control-price checks."""
import csv,sys,json
from pathlib import Path
from grid import grid,check,H,N
from hedge import execute,PRICE
import numpy as np, torch

def audit(out):
    def read(name):return list(csv.DictReader((out/(name+'.csv')).open()))
    mc=next(csv.DictReader(open('mc.csv')))
    z=abs(PRICE-float(mc['price_bp']))/float(mc['se_bp'])
    assert z<4
    a=list(check());assert abs(a[-1][1]-a[-2][1])<.001
    assert a[-1][2]>0>a[-1][3]
    alive=torch.tensor([[True,True]+[False]*(N-2)])
    d=torch.tensor([[.12,.13]+[-.1]*(N-2)])
    assert torch.allclose(execute(d,alive,.05),torch.tensor([[.07,.08]+[0.]*(N-2)]))
    rows=read('actions')
    assert len(rows)==21*13*6
    for r in rows:
        lo,hi,old,target=map(float,[r['low'],r['high'],r['prior'],r['target']])
        assert lo<=hi and abs(target-np.clip(old,lo,hi))<1e-7
        if float(r['spot'])>=H:assert target==0
    path=read('path');assert len(path)==N+1
    dead=False; prev=0.
    for i,r in enumerate(path):
        s,old,new=map(float,[r['spot'],r['old'],r['target']])
        dead|=s>=H
        if dead or i==N:assert new==0
        assert abs(prev-old)<1e-6
        assert abs(abs(new-old)*s-float(r['fee_bp']))<1e-5
        if i: assert abs((s-float(path[i-1]['spot']))*old*1e4-float(r['gain_bp']))<.004
        prev=new
    assert dead and float(path[-1]['spot'])<H
    a=read('summary')
    for r in a:
        assert abs(float(r['objective_bp'])-float(r['rmse_bp'])**2/120-float(r['mean_cost_bp']))<1e-4
    if (out/'drawdown.csv').exists():
        assert max(float(r['max_ledger_discrepancy_bp']) for r in read('drawdown'))<.02
        assert len(read('simultaneous'))==8
    print('PASS grid / MC / signed hedge / absorbing barrier / costs / terminal ledger',len(rows),'actions',round(z,3),'SE')
if __name__=='__main__':audit(Path(sys.argv[1]))
