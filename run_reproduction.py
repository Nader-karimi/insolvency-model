"""Reviewer entry point: see README.md. All HJB results are conditional research outputs."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
R=ROOT/'research'
OUT=ROOT/'generated_figures'
FIGURES={
    1:('Model workflow','01_model_workflow.png'),
    2:('Public statement proxy panel','11_public_six_bank_panel.png'),
    3:('HJB risk slices','02_hjb_risk_slices.png'),
    4:('Three-dimensional capital boundary','03_insolvency_boundary_3d.png'),
    5:('Reference-grid HJB control regimes','04_optimal_policy_regimes.png'),
    6:('Controlled drift and stress path','05_phase_portrait_and_stress_path.png'),
    7:('Joint stress scenario (not Streamlit)','06_dual_balance_sheet_state_map.png'),
    8:('Numerical discretization comparison','08_numerical_convergence.png'),
    9:('Held-out HJB surrogate validation','07_surrogate_validation.png'),
    10:('Parameter sensitivity','09_parameter_sensitivity.png'),
    11:('Capital targets and joint state adjustments','10_exit_action_plan.png'),
}
TABLES={
 1:('Model input contract', []),
 2:('Two data layers', []),
 3:('HJB algorithm', ['research/operational_model.py','research/cached_solver.py']),
 4:('Illustrative calibration', ['research/model_outputs_v4/operational_summary.json']),
 5:('Production diagnostics', ['research/model_outputs_v4/operational_summary.json']),
 6:('Reference-grid comparison', ['research/model_outputs_v4/operational_convergence.csv']),
 7:('Independent control/time/domain checks', ['research/audit/numerical_controls_time.csv','research/audit/numerical_domain.csv']),
 8:('Joint HJB refinement', ['research/audit/consistent_refinement.csv','research/audit/coupled_refinement.csv']),
 9:('Probability-category transitions', ['research/audit/decision_transition.csv','research/audit/decision_stability_states.csv']),
 10:('Capital-boundary sensitivity', ['research/audit/decision_boundaries.csv','research/audit/decision_audit_summary.json']),
 11:('Analytic solvable-limit benchmark', ['research/audit/analytical_benchmark.csv']),
 12:('Minimum-sale policy comparison', ['research/audit/decision_policy_comparison.csv','research/audit/decision_audit_summary.json']),
 13:('Held-out surrogate approximation', ['research/model_outputs_v4/operational_summary.json','research/model_outputs_v4/operational_surrogate_validation.csv']),
 14:('Synthetic bank assessments', ['research/model_outputs_v4/sample_bank_assessments.json','research/audit/decision_policy_comparison.csv','research/audit/decision_bank_boundaries.csv']),
 15:('One-coordinate diagnostics', ['research/model_outputs_v4/model_counterfactual_risk_attribution.csv']),
 16:('Model-risk safeguards', []),
}

def regenerate_figure(n: int):
    # This is a PLOT-ONLY regeneration using released, saved solution/data files.
    # It does not re-solve the 3D HJB. For re-solving, use --full-solve.
    sys.path.insert(0,str(R))
    if n == 1:
        from reproduce_figure1 import build_figure
        OUT.mkdir(exist_ok=True)
        build_figure(OUT / FIGURES[1][1])
        print(f'Figure 1: {FIGURES[1][0]} --> {OUT / FIGURES[1][1]}')
        return
    import pandas as pd
    import generate_operational_outputs as g
    from operational_model import load_solution
    OUT.mkdir(exist_ok=True)
    g.FIG=OUT
    g.setup_style()
    sol=load_solution(R/'model_outputs_v4/operational_survival_solution.npz')
    if n==2: g.plot_public_bank_panel()
    elif n==3: g.plot_risk_slices(sol)
    elif n==4: g.plot_boundary_surface(sol,g.boundary_surface(sol,.5))
    elif n==5: g.plot_policy_map(sol)
    elif n==6:
        from reproduce_figure6 import build_figure
        build_figure(OUT/FIGURES[n][1])
    elif n==7:
        from reproduce_figure7 import build_figure
        build_figure(OUT/FIGURES[n][1])
    elif n==8:
        frame=pd.read_csv(R/'model_outputs_v4/operational_convergence.csv',encoding='utf-8-sig')
        g.plot_convergence(frame)
    elif n==9:
        frame=pd.read_csv(R/'model_outputs_v4/operational_surrogate_validation.csv',encoding='utf-8-sig')
        metrics=json.loads((R/'model_outputs_v4/operational_summary.json').read_text())['surrogate']
        g.plot_surrogate(frame,metrics)
    elif n==10:
        frame=pd.read_csv(R/'model_outputs_v4/operational_sensitivity.csv',encoding='utf-8-sig')
        g.plot_sensitivity(frame)
    elif n==11:
        g.plot_exit_actions()
    print(f'Figure {n}: {FIGURES[n][0]} --> {OUT/FIGURES[n][1]}')

def show_table(n):
    title,paths=TABLES[n]
    print(f'\nManuscript Table {n}: {title}')
    if n in (1,2,3,16): print('DEFINITION/ALGORITHM TABLE: use the documented manuscript and model source; no independent bank-data estimation.')
    if not paths:
        print('This is a DEFINITIONS/ALGORITHM table typeset in the journal manuscript; no numerical source file is required.')
    for f in paths:
        print(f'  Source: {f}')
        assert (ROOT/f).exists(),f

def run_cmd(cmd,cwd=None):
    print('Running:', ' '.join(str(x) for x in cmd),flush=True)
    subprocess.run(cmd,cwd=cwd or ROOT,check=True)

def main():
    ap=argparse.ArgumentParser(description='Reproduce IREF manuscript figures and tables with a clear identifier.')
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--list',action='store_true',help='List identifiers and their source files')
    group.add_argument('--figure',type=int,choices=FIGURES,metavar='N',help='Regenerate one FIGURE from released, saved data')
    group.add_argument('--all-figures',action='store_true',help='Regenerate all eleven FIGURES from released data')
    group.add_argument('--table',type=int,choices=TABLES,metavar='N',help='Show exact source file(s) for one TABLE')
    group.add_argument('--verify',action='store_true',help='Run archive integrity and released-output tests')
    group.add_argument('--full-solve',action='store_true',help='Re-solve primary/reference HJB and regenerate model outputs (slower)')
    group.add_argument('--numerical-audit',action='store_true',help='Re-run independent sensitivity and domain experiments (slower)')
    group.add_argument('--decision-audit',action='store_true',help='Re-solve C3/C4 and fixed/augmented policies')
    args=ap.parse_args()
    if args.list:
        print('FIGURES (fast PLOT-ONLY replay from saved HJB arrays/data):')
        for n,(title,f) in FIGURES.items(): print(f' F{n:02d}: {title}  ->  {f}')
        print('\nTABLES (manuscript numbers; see FIGURE_TABLE_MAP.csv):')
        for n,(title,files) in TABLES.items(): print(f' T{n:02d}: {title}  ->  {", ".join(files) or "Journal manuscript (definitions)"}')
    elif args.figure:regenerate_figure(args.figure)
    elif args.all_figures:
        for n in FIGURES:regenerate_figure(n)
    elif args.table:show_table(args.table)
    elif args.verify:
        run_cmd([sys.executable,'verify_released_outputs.py'],R)
        run_cmd([sys.executable,'audit/public_panel_completeness.py'],R)
        run_cmd([sys.executable,'-m','pytest','-q','tests'],R)
        print('PASSED archive checks; NOT empirical or certified numerical accuracy validation.')
    elif args.full_solve:
        run_cmd([sys.executable,'generate_operational_outputs.py'],R)
        run_cmd([sys.executable,'counterfactual_risk_attribution.py'],R)
        run_cmd([sys.executable,'audit/revision2_decision_audit.py'],R)
        for n in FIGURES: regenerate_figure(n)
        print('Full HJB outputs regenerated in research/model_outputs_v4/ (overwrites archived snapshots).')
    elif args.decision_audit:
        run_cmd([sys.executable,'audit/revision2_decision_audit.py'],R)
        regenerate_figure(11)
    elif args.numerical_audit:
        run_cmd([sys.executable,'audit/run_independent_checks.py'],R)
        run_cmd([sys.executable,'audit/consistent_refinement.py'],R)
        run_cmd([sys.executable,'audit/reproduce_coupled_refinement.py'],R)
        run_cmd([sys.executable,'audit/matched_domain_sensitivity.py'],R)
        run_cmd([sys.executable,'audit/analytical_benchmark.py'],R)
        print('Numerical audit outputs regenerated; review sensitivity before any accuracy claim.')

if __name__=='__main__':main()
