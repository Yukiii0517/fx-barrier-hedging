"""Daily monitoring. Integrate the killed payoff in log spot by Gaussian convolution."""
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import ndtr
N=21
H=1.04
VOL=.10

def grid(m=4096):
    # Put H on a cell boundary. The last centre is strictly below it.
    dx=.32/m
    x=np.log(H)+(np.arange(m)-m+.5)*dx
    s=np.exp(x); v=VOL/np.sqrt(252)
    k=np.arange(-int(10*v/dx),int(10*v/dx)+1)
    z=k*dx+.5*v*v
    # Exact transition probability of each cell and derivative w.r.t. log spot.
    upper=(z+.5*dx)/v; lower=(z-.5*dx)/v
    prob=ndtr(upper)-ndtr(lower)
    slope=(np.exp(-lower**2/2)-np.exp(-upper**2/2))/(np.sqrt(2*np.pi)*v)
    price=[np.maximum(s-1.,0.)]; delta=[]
    for _ in range(N):
        delta.append(fftconvolve(price[-1],slope[::-1],mode='same')/s)
        price.append(fftconvolve(price[-1],prob[::-1],mode='same'))
    return x,np.array(price[::-1]),np.array(delta[::-1])
def check():
    for m in (512,1024,2048,4096,8192):
        x,p,d=grid(m)
        assert np.min(p)>-1e-10 and np.max(p)<.04
        j=np.searchsorted(x,0.)
        fd=(p[0,j+1]-p[0,j-1])/(np.exp(x[j+1])-np.exp(x[j-1]))
        assert abs(d[0,j]-fd)<.0003
        yield (m,np.interp(0,x,p[0])*1e4,np.interp(0,x,d[0]),np.interp(np.log(1.035),x,d[0]))
if __name__=='__main__':
    print('cells,price_bp,initial_delta,delta_at_1p035')
    for row in check(): print(*row,sep=',')
