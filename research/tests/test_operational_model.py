"""Independent invariants for the operational three-state survival engine."""
from __future__ import annotations

import numpy as np
import pytest

from operational_model import (
    feasible_policy_adjustment, parameters_from_bank,
    BankInputs,
    OperationalParameters,
    evaluate_bank,
    load_solution,
    minimum_feasible_controls,
    save_solution,
    solve_survival_hjb,
)


@pytest.fixture(scope="module")
def solution():
    return solve_survival_hjb(n_wealth=11, n_liquidity=13, n_credit=11, n_controls=9)


@pytest.fixture()
def bank():
    return BankInputs(
        name="test bank", total_assets=1_500_000, equity=80_000,
        minimum_required_equity=60_000, hqla=120_000,
        net_cash_outflow_30d=115_000, available_stable_funding=660_000,
        required_stable_funding=600_000, gross_loans=900_000,
        nonperforming_loans=90_000, max_additional_borrowing=80_000,
        max_sellable_assets=120_000,
    )


def test_bank_input_validation_rejects_impossible_npl(bank):
    bad = BankInputs(**{**bank.__dict__, "nonperforming_loans": bank.gross_loans + 1})
    with pytest.raises(ValueError, match="cannot exceed"):
        bad.validate()


def test_minimum_feasible_controls_satisfy_both_constraints():
    p = OperationalParameters(stable_funding_buffer=-0.05, max_borrowing=0.7, max_asset_sale=1.0)
    result = minimum_feasible_controls(1.45, p)
    assert result["feasible"]
    a, b = result["asset_sale"], result["borrowing"]
    assert 1 + b + p.sale_liquidity_yield * a >= 1.45 - 1e-10
    assert p.stable_funding_buffer + p.sale_nsfr_relief * a - p.borrowing_nsfr_weight * b >= -1e-10


def test_solution_is_probability_and_absorbing(solution):
    v = solution.survival_probability
    assert np.isfinite(v).all()
    assert np.min(v) >= 0 and np.max(v) <= 1
    assert np.allclose(v[0], 0)


def test_risk_has_economic_monotonicity(solution):
    pd = solution.default_probability
    assert np.all(np.diff(pd, axis=0) <= 1e-12)  # more capital lowers risk
    assert np.all(np.diff(pd, axis=1) >= -1e-12)  # inverse-LCR raises risk
    assert np.all(np.diff(pd, axis=2) >= -1e-12)  # NPL ratio raises risk


def test_evaluation_returns_actions_and_disclaimer(solution, bank):
    result = evaluate_bank(bank, solution, target_pd=0.20)
    assert 0 <= result["default_probability"] <= 1
    assert result["region"] in {"safe", "warning", "insolvency_region"}
    assert "combined_minimum_effort" in result["exit_actions_to_target_pd"]
    assert "legal insolvency" in result["interpretation_warning"]


def test_solution_roundtrip(tmp_path, solution):
    path = tmp_path / "solution.npz"
    save_solution(solution, path)
    restored = load_solution(path)
    assert np.allclose(restored.survival_probability, solution.survival_probability)
    assert restored.parameters == solution.parameters


def test_bank_outside_grid_never_receives_clipped_prediction():
    import pytest
    from research.operational_model import BankInputs, load_solution, evaluate_bank
    from pathlib import Path
    sol = load_solution(Path(__file__).resolve().parents[1] / "model_outputs_v4/operational_survival_solution.npz")
    bank = BankInputs(total_assets=1000, equity=120, minimum_required_equity=60,
        hqla=100, net_cash_outflow_30d=85, available_stable_funding=120,
        required_stable_funding=100, gross_loans=600, nonperforming_loans=300,
        max_additional_borrowing=20, max_sellable_assets=20)
    with pytest.raises(ValueError, match="outside the validated HJB grid"):
        evaluate_bank(bank, sol)


def test_reference_grid_interpolated_control_needs_exact_state_feasibility_repair():
    # A known off-grid state where naive interpolation violates the liquidity constraint.
    from pathlib import Path
    from operational_model import _policy_at, load_solution, _constraint_margins
    sol = load_solution(Path(__file__).resolve().parents[1] / 'model_outputs_v4/operational_survival_solution.npz')
    point = np.array([1.50, 2.40, 0.15])
    sale, borrow = _policy_at(sol, point)
    raw_slacks = _constraint_margins(sale, borrow, point[1], sol.parameters)
    assert min(raw_slacks) < -0.1
    adjusted = feasible_policy_adjustment(sale, point[1], sol.parameters)
    assert adjusted['feasible']
    assert min(adjusted['liquidity_margin'], adjusted['funding_margin']) >= -1e-9
    assert adjusted['asset_sale'] <= sol.parameters.max_asset_sale
    assert adjusted['borrowing'] <= sol.parameters.max_borrowing


def test_synthetic_adverse_bank_actions_use_own_funding_slack():
    from pathlib import Path
    from operational_model import load_solution
    from generate_operational_outputs import sample_banks
    sol = load_solution(Path(__file__).resolve().parents[1] / 'model_outputs_v4/operational_survival_solution.npz')
    baseline, adverse = sample_banks()
    out = evaluate_bank(adverse, sol)
    check = out['bank_specific_control_feasibility']
    assert check['feasible']
    assert check['stable_funding_slack'] < 0
    assert abs(check['minimum_sale_amount'] - 45607.843137254895) < .001
    assert abs(check['borrowing_associated_with_minimum_sale_amount'] - 26513.725490196073) < .001
    assert min(check['sale_preserving_feasible_pair']['liquidity_margin'],
               check['sale_preserving_feasible_pair']['funding_margin']) >= -1e-10
    assert out['reference_policy_diagnostic']['interpolated_grid_sale'] < check['minimum_sale_pair']['asset_sale']
    assert evaluate_bank(baseline, sol)['bank_specific_control_feasibility']['minimum_sale_amount'] == 0


def test_exact_state_repair_feasible_across_multiple_reference_states():
    from pathlib import Path
    from operational_model import _policy_at, load_solution, _constraint_margins
    sol = load_solution(Path(__file__).resolve().parents[1] / 'model_outputs_v4/operational_survival_solution.npz')
    rng = np.random.default_rng(365)
    for _ in range(220):
        lam = float(rng.uniform(.45, 2.48))
        p = np.array([rng.uniform(1.08, 3.85), lam, rng.uniform(.02, .31)])
        a, _ = _policy_at(sol, p)
        result = feasible_policy_adjustment(a, lam, sol.parameters)
        min_pair = minimum_feasible_controls(lam, sol.parameters)
        assert result['feasible'] == min_pair['feasible']
        if result['feasible']:
            assert min(result['liquidity_margin'], result['funding_margin']) >= -1e-9
            assert 0 <= result['asset_sale'] <= sol.parameters.max_asset_sale+1e-9
            assert 0 <= result['borrowing'] <= sol.parameters.max_borrowing+1e-9


def test_probability_categories_are_disjoint_and_breaches_separate(solution, bank):
    from operational_model import probability_category
    from dataclasses import replace
    p = solution.parameters
    assert [probability_category(x,p) for x in (0,.199999,.2,.499999,.5,1)] == ["safe","safe","warning","warning","insolvency_region","insolvency_region"]
    a=evaluate_bank(bank,solution)
    b=evaluate_bank(replace(bank,available_stable_funding=.9*bank.required_stable_funding),solution)
    assert a["default_probability"] == b["default_probability"]
    assert a["region"] == b["region"]
    assert not a["breaches"]["nsfr"] and b["breaches"]["nsfr"]
    c=evaluate_bank(replace(bank,equity=bank.minimum_required_equity),solution)
    assert c["reference_absorbed"] and c["default_probability"] == 1 and c["region"] == "insolvency_region"


def test_exact_absorbing_successor_and_query():
    from operational_model import interpolate_solution, liquidity_capacity, absorbed_points
    p=OperationalParameters(); cap=liquidity_capacity(p)
    assert cap == pytest.approx(2.5)
    s=solve_survival_hjb(p,9,11,9,7)
    pts=np.array([[4.,cap+.01,.01],[1.,.8,.05],[4.,cap,.01],[.99,.8,.05]])
    assert np.array_equal(absorbed_points(pts,p),[True,True,True,True])
    pd=interpolate_solution(s,pts); v=interpolate_solution(s,pts,'survival_probability')
    assert np.all(pd==1) and np.all(v==0)
    assert np.allclose(pd+v,1)
    from dataclasses import replace
    deterministic=replace(p,sigma_liquidity=0,mu_liquidity=0)
    assert not absorbed_points(np.array([[4.,cap,.01]]),deterministic)[0]


def test_cached_recursion_matches_direct():
    from operational_model import solve_survival_hjb_direct
    from dataclasses import replace
    p=replace(OperationalParameters(),time_steps=5)
    a=solve_survival_hjb_direct(p,9,11,9,7); b=solve_survival_hjb(p,9,11,9,7)
    assert np.max(np.abs(a.survival_probability-b.survival_probability))<1e-12


def test_capital_target_is_interpolated_crossing():
    from operational_model import capital_boundary, interpolate_solution
    w=np.array([1.,2.,3.]); pd=np.array([1.,.3,.1])
    assert capital_boundary(w,pd,.2)==pytest.approx(2.5)
    assert capital_boundary(w,pd,.05) is None
    from generate_operational_outputs import sample_banks
    from pathlib import Path
    s=load_solution(Path(__file__).resolve().parents[1]/'model_outputs_v4/operational_survival_solution.npz')
    b=sample_banks()[0]; r=evaluate_bank(b,s)['exit_actions_to_target_pd']['capital_only']
    assert interpolate_solution(s,np.array([[r['target_wealth_ratio'],b.liquidity_state,b.credit_state]]))[0]==pytest.approx(.2,abs=1e-12)
