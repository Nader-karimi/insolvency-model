"""Integration checks against the final manuscript archive, not external forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from hjb_dashboard import pd_at, risk_vs_capital, policy_slice, boundary_surface
from policy_diagnostics import policy_diagnostic
from research.operational_model import load_solution, liquidity_capacity, liquidity_absorbed, capital_boundary, probability_category

R=Path(__file__).resolve().parents[1]/'research'
SOL=load_solution(R/'model_outputs_v4/operational_survival_solution.npz')


def test_exact_absorbing_face_and_no_continuing_policy():
    cap=liquidity_capacity(SOL.parameters)
    assert np.isclose(cap,2.5)
    for lam in (cap,cap+.01,4.):
        assert pd_at(SOL,4.,lam,.01)==1.
        assert policy_diagnostic(SOL,4.,lam,.01) is None
    assert pd_at(SOL,4.,cap-.01,.01)<1.
    assert policy_diagnostic(SOL,1.,.82,.05) is None
    assert np.all(policy_slice(SOL,1.)[1]==3)


def test_boundary_grid_and_crossing_agree_with_released_table():
    data=pd.read_csv(R/'model_outputs_v4/operational_boundaries.csv')
    for alpha in (.2,.5):
        z=boundary_surface(SOL,alpha)
        subset=data[np.isclose(data.default_probability_threshold,alpha)]
        assert len(subset)==z.size
        expected=subset.pivot(index='credit_state',columns='liquidity_state',values='wealth_boundary').to_numpy()
        assert np.allclose(z,expected,equal_nan=True)
        assert np.isnan(z[:,liquidity_absorbed(SOL.liquidity_grid,SOL.parameters)]).all()


def test_two_manuscript_banks_and_static_targets():
    cases=json.loads((R/'model_outputs_v4/sample_bank_assessments.json').read_text())
    targets=pd.read_csv(R/'audit/decision_bank_boundaries.csv')
    for key in ('baseline','adverse'):
        obj=cases[key]; x=obj['states']; w,lam,d=x['wealth_ratio'],x['liquidity_state'],x['credit_state']
        p=pd_at(SOL,w,lam,d)
        assert np.isclose(p,obj['default_probability'],atol=1e-12)
        assert probability_category(p,SOL.parameters)==obj['region']
        wg,pg=risk_vs_capital(SOL,lam,d)
        for alpha in (.2,.5):
            v=capital_boundary(wg,pg,alpha)
            ref=targets.loc[(targets.bank.str.lower()==key)&np.isclose(targets.threshold,alpha),'w_production'].iloc[0]
            assert (v is None and np.isnan(ref)) or np.isclose(v,ref,atol=1e-12)


def test_default_dashboard_hjb_and_category_thresholds():
    assert np.isclose(pd_at(SOL,8000/4500,.82,.05),.039231615740301616,atol=1e-12)
    p=SOL.parameters
    assert [probability_category(v,p) for v in (0.,.1999,.2,.4999,.5,1.)]==['safe','safe','warning','warning','insolvency_region','insolvency_region']
