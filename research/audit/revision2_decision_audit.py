"""Second-revision decision audit. Cache the released cubature/interpolation operator."""
from pathlib import Path
from dataclasses import replace
from itertools import product
import sys,json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from operational_model import OperationalParameters, minimum_feasible_controls, solve_survival_hjb, SurvivalSolution, interpolate_solution
OUT=ROOT/'audit'; DOMAIN=((1,4),(.4,3.5),(.01,.35))
from cached_solver import solve_cached as _solve_cached
from operational_model import solve_survival_hjb_direct, load_solution

def solve_cached(shape,steps,controls,benchmark=True):
    return _solve_cached(replace(OperationalParameters(),time_steps=steps),shape,controls,DOMAIN,benchmark)
def pd_at(s,pts): return interpolate_solution(s,np.asarray(pts))
def cat(p): return np.digitize(p,[.2,.5])
def crossing(w,values,target):
    idx=np.flatnonzero(values<=target)
    if not len(idx): return np.nan
    k=idx[0]
    if k==0: return w[0]
    return w[k-1]+(w[k]-w[k-1])*(values[k-1]-target)/(values[k-1]-values[k])
def main():
    shape=(9,11,9); p=replace(OperationalParameters(),time_steps=5)
    original=solve_survival_hjb_direct(p,*shape,7); cached,_,_=solve_cached(shape,5,7,False)
    err=float(np.max(np.abs(original.survival_probability-cached.survival_probability))); assert err<1e-12,err
    print('equivalence',err,flush=True)
    c3,_,_=solve_cached((33,37,29),36,21,False); print('C3 complete',flush=True)
    c4,fixed,aug=solve_cached((41,45,35),42,23,True); print('C4 and benchmark complete',flush=True)
    checks=np.array([[1.2,.82,.06],[1.35,.96,.1],[1.55,1.2,.12],[1.85,1.35,.15],[2.2,1.6,.1]])
    ws=np.linspace(1.05,3.8,56); ls=np.linspace(.45,2.45,51); ds=np.linspace(.02,.32,31)
    ls=np.array([l for l in ls if minimum_feasible_controls(l,c4.parameters)['feasible']]); pts=np.array(list(product(ws,ls,ds)))
    a,b=pd_at(c3,pts),pd_at(c4,pts); ca,cb=cat(a),cat(b)
    pd.DataFrame(dict(w=pts[:,0],liquidity=pts[:,1],credit=pts[:,2],pd_C3=a,pd_C4=b,category_C3=ca,category_C4=cb)).to_csv(OUT/'decision_stability_states.csv',index=False)
    trans=pd.crosstab(pd.Series(ca,name='C3'),pd.Series(cb,name='C4')).reindex(index=range(3),columns=range(3),fill_value=0); trans.to_csv(OUT/'decision_transition.csv')
    changes=[]
    for l,d in product(ls,ds):
        for threshold in [.2,.5]:
            roots=[]
            for s in (c3,c4):
                w=s.wealth_grid; vals=pd_at(s,np.column_stack([w,np.full(len(w),l),np.full(len(w),d)])); roots.append(crossing(w,vals,threshold))
            changes.append((l,d,threshold,*roots,roots[1]-roots[0]))
    boundaries=pd.DataFrame(changes,columns=['liquidity','credit','threshold','w_C3','w_C4','delta_w']); boundaries.to_csv(OUT/'decision_boundaries.csv',index=False)
    summary={'solver_equivalence_max_error':err,'n_states':len(pts),'n_changed':int((ca!=cb).sum()),'mean_abs_pd_change':float(np.mean(abs(a-b))),'max_abs_pd_change':float(np.max(abs(a-b))),'threshold_crossings':{str(t):int(((a>=t)!=(b>=t)).sum()) for t in [.2,.5]},'n_boundary_pairs':len(ls)*len(ds),'boundary':{}}
    for t,g in boundaries.groupby('threshold'):
        v=g.delta_w.dropna(); summary['boundary'][str(t)]={'paired':len(v),'C3_only':int((g.w_C3.notna()&g.w_C4.isna()).sum()),'C4_only':int((g.w_C4.notna()&g.w_C3.isna()).sum()),'neither':int((g.w_C3.isna()&g.w_C4.isna()).sum()),'mean_abs':float(v.abs().mean()),'max_abs':float(v.abs().max()),'median_signed':float(v.median())}
    banks=np.array([[80000/60000,115000/120000,.1],[66000/60000,155000/92000,.18]])
    names=['x1','x2','x3','x4','x5','Baseline','Adverse']; pp=np.vstack([checks,banks]); aa,bb,ff,gg=[pd_at(s,pp) for s in (c3,c4,fixed,aug)]
    assert np.min(aug.survival_probability-fixed.survival_probability)>-1e-12; assert np.min(aug.survival_probability-c4.survival_probability)>-1e-12
    pairs=[minimum_feasible_controls(l,c4.parameters) for l in pp[:,1]]
    pd.DataFrame(dict(state=names,w=pp[:,0],liquidity=pp[:,1],credit=pp[:,2],pd_C3=aa,pd_C4=bb,pd_minimum=ff,pd_augmented=gg,gain_grid_pp=100*(ff-bb),gain_augmented_pp=100*(ff-gg),a_min=[x['asset_sale'] for x in pairs],b_min=[x['borrowing'] for x in pairs])).to_csv(OUT/'decision_policy_comparison.csv',index=False)
    bankrows=[]
    for name,point in zip(names[-2:],banks):
        for target in (.2,.5):
            roots=[]
            for sol in (load_solution(ROOT/'model_outputs_v4/operational_survival_solution.npz'),c3,c4):
                w=sol.wealth_grid; roots.append(crossing(w,pd_at(sol,np.column_stack([w,np.full(len(w),point[1]),np.full(len(w),point[2])])),target))
            bankrows.append((name,target,*roots,roots[2]-roots[1]))
    pd.DataFrame(bankrows,columns=['bank','threshold','w_production','w_C3','w_C4','delta_w']).to_csv(OUT/'decision_bank_boundaries.csv',index=False)
    gain=fixed.default_probability-aug.default_probability; ix=np.unravel_index(np.argmax(gain),gain.shape); summary['max_gain_state']=[float(g[i]) for g,i in zip((c4.wealth_grid,c4.liquidity_grid,c4.credit_grid),ix)]
    summary['policy_grid_max_gain_pp']=float(100*np.max(fixed.default_probability-aug.default_probability)); summary['policy_grid_mean_gain_pp']=float(100*np.mean((fixed.default_probability-aug.default_probability)[c4.feasible & (c4.wealth_grid[:,None,None]>1)])); (OUT/'decision_audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
