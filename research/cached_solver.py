"""Sparse caching of the absorbing semi-Lagrangian operator."""
import numpy as np
from itertools import product
from scipy.sparse import csr_matrix
try:
    from .operational_model import SurvivalSolution, minimum_feasible_controls, liquidity_absorbed
except ImportError:
    from operational_model import SurvivalSolution, minimum_feasible_controls, liquidity_absorbed
def solve_cached(p,shape,controls,domain,benchmark=False):
    p.validate(); steps=p.time_steps; grids=tuple(np.geomspace(*b,n) for b,n in zip(domain,shape)); w,l,d=grids
    W,L,D=[x.ravel() for x in np.meshgrid(*grids,indexing='ij')]; size=len(W); logw,logl,logd=np.log(W),np.log(L),np.log(D)
    dt=p.horizon_years/steps; sq=np.sqrt(dt); rho=p.liquidity_credit_correlation
    am=np.array([minimum_feasible_controls(x,p)['asset_sale'] for x in l]); amin=np.broadcast_to(am[None,:,None],shape).ravel()
    def matrix(a):
        a=np.broadcast_to(a,(size,)); b=np.maximum(0,L-1-p.sale_liquidity_yield*a)
        valid=np.isfinite(a)&(b<=p.max_borrowing+1e-12)&(p.stable_funding_buffer+p.sale_nsfr_relief*a-p.borrowing_nsfr_weight*b>=-1e-12)&(a<=p.max_asset_sale+1e-12)
        ids=np.flatnonzero(valid&(W>1)); av,bv=a[ids],b[ids]; lv,dv=L[ids],D[ids]
        drift=p.asset_return-p.liquidity_cost*np.maximum(lv-1,0)-p.credit_loss_severity*dv-p.borrowing_cost*bv-p.sale_discount*av-.5*p.market_illiquidity*av**2
        mat=csr_matrix((size,size))
        for zw,zl,zi in product((-1.,1.),repeat=3):
            zd=rho*zl+np.sqrt(1-rho*rho)*zi
            pts=(np.exp(logw[ids]+(drift-.5*p.wealth_volatility**2)*dt+p.wealth_volatility*sq*zw),np.exp(logl[ids]+(p.mu_liquidity-.5*p.sigma_liquidity**2)*dt+p.sigma_liquidity*sq*zl),np.exp(logd[ids]+(p.mu_credit+p.fire_sale_credit_feedback*av-.5*p.sigma_credit**2)*dt+p.sigma_credit*sq*zd))
            live=(pts[0]>1+1e-14)&~liquidity_absorbed(pts[1],p); ii=[]; tt=[]
            for g,v in zip(grids,pts):
                v=np.clip(v,g[0],g[-1]); i=np.clip(np.searchsorted(g,v,side='right')-1,0,len(g)-2); ii.append(i); tt.append((v-g[i])/(g[i+1]-g[i]))
            cols=[]; weights=[]
            for bits in product((0,1),repeat=3):
                cols.append(np.ravel_multi_index(tuple(i+k for i,k in zip(ii,bits)),shape)[live]); weights.append((np.prod([t if k else 1-t for t,k in zip(tt,bits)],axis=0)/8)[live])
            mat+=csr_matrix((np.concatenate(weights),(np.tile(ids[live],8),np.concatenate(cols))),shape=(size,size))
        return mat,valid
    mats=[]; masks=[]; feasible=np.zeros(size,bool)
    for a in np.linspace(0,p.max_asset_sale,controls):
        mat,valid=matrix(a); mats.append(mat); masks.append(valid); feasible|=valid
    live=feasible&(W>1)&~liquidity_absorbed(L,p); v=live.astype(float); masks=np.array(masks); fixed=v.copy(); aug=v.copy()
    if benchmark:
        mm,exact=matrix(amin); assert np.array_equal(feasible,exact)
    for _ in range(steps):
        cand=np.array([m@v for m in mats]); cand[~masks]=-1.; idx=cand.argmax(axis=0); v=np.clip(cand[idx,np.arange(size)],0,1); v[~live]=0
        if benchmark:
            fixed=mm@fixed; aug=np.maximum(np.maximum.reduce([m@aug for m in mats]),mm@aug); fixed[~live]=0; aug[~live]=0; fixed=np.clip(fixed,0,1); aug=np.clip(aug,0,1)
    sale=np.linspace(0,p.max_asset_sale,controls)[idx]; borrow=np.maximum(0,L-1-p.sale_liquidity_yield*sale); sale[~feasible]=np.nan; borrow[~feasible]=np.nan
    def sol(z,policy=False):
        a=np.full(shape,np.nan); return SurvivalSolution(*grids,z.reshape(shape),sale.reshape(shape) if policy else a,borrow.reshape(shape) if policy else a,feasible.reshape(shape),p,'eight-node cubature')
    return sol(v,True),sol(fixed),sol(aug)
