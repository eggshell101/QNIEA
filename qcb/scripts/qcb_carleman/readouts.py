"""Compares breakup-time readouts on the output of carleman_tb.py. Not used in the paper."""
import json,numpy as np,sys
from scipy.optimize import brentq
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else '../../data/qcb_carleman/carleman_tb.json'))
k=0.7
def G(t,Oh):
    a=-1.5*Oh*k*k; b=np.sqrt(2.25*Oh**2*k**4+0.5*k*k*(1-k*k)); l1,l2=a+b,a-b
    return (l1*np.exp(l2*t)-l2*np.exp(l1*t))/(l1-l2)
tb=np.array([r['tb'] for r in R]); Oh=np.array([r['Oh'] for r in R])
def cross(ts,nk,hc):
    i=np.where(nk<=hc)[0]
    if not len(i): return np.nan,np.nan
    j=i[0]; tc=ts[j-1]+(ts[j]-ts[j-1])*(nk[j-1]-hc)/(nk[j-1]-nk[j])
    rate=-(nk[j]-nk[j-1])/(ts[j]-ts[j-1])
    return tc,rate
feats={}
lin=np.array([brentq(lambda t: r['amp']*G(t,r['Oh'])-1,0,500) for r in R]); feats['lin_h0']=(lin,None)
for K in [1,2,3,4]:
    for hc in [0.7,0.6,0.5,0.45,0.4]:
        tc=[];rt=[]
        for r in R:
            a,b=cross(np.array(r['ts']),np.array(r[f'K{K}_neck']),hc); tc.append(a); rt.append(b)
        feats[f'K{K}_h{hc}']=(np.array(tc),hc/np.array(rt))
def fit(x,tau,mode,mask):
    # returns prediction for all using params fitted on mask
    if mode=='shift': D=np.mean((tb-x)[mask]); return x+D
    if mode=='rate':  # tb = x + c*tau
        c=np.sum(((tb-x)*tau)[mask])/np.sum((tau*tau)[mask]); return x+c*tau
    if mode=='rate+shift':
        Aa=np.c_[tau,np.ones_like(tau)]; p=np.linalg.lstsq(Aa[mask],(tb-x)[mask],rcond=None)[0]; return x+Aa@p
def score(x,tau,mode):
    allm=np.ones(len(R),bool); e=(fit(x,tau,mode,allm)-tb)/tb
    # leave-one-Oh-out
    eo=np.zeros(len(R))
    for o in np.unique(Oh):
        m=Oh!=o; eo[~m]=((fit(x,tau,mode,m)-tb)/tb)[~m]
    return np.sqrt(np.mean(e**2)),np.abs(e).max(),np.sqrt(np.mean(eo**2)), {o:np.sqrt(np.mean(e[Oh==o]**2)) for o in np.unique(Oh)}
print('%-10s %-10s %7s %7s %7s  by Oh'%('feature','readout','rms','max','LOO'))
best=[]
for key,(x,tau) in feats.items():
    if np.isnan(x).any(): continue
    for mode in (['shift'] if tau is None else ['shift','rate','rate+shift']):
        rm,mx,lo,bo=score(x,tau,mode); best.append((lo,key,mode))
        print('%-10s %-10s %6.2f%% %6.2f%% %6.2f%%  '%(key,mode,100*rm,100*mx,100*lo)+' '.join('%.2f'%(100*v) for v in bo.values()))
print(sorted(best)[:5])
