"""Reproduce manuscript Figure 1 from editable Matplotlib source (no model solving).

This is a conceptual schematic: its arrows describe the dependencies of the
published HJB procedure, not empirical estimates or executable pipeline stages.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY = '#182C46'
SLATE = '#41566F'
BLUE = '#2364AA'
PALE_BLUE = '#F1F5FA'
PALE_GRAY = '#F7F8FA'


def build_figure(output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'figure.facecolor':'white', 'savefig.facecolor':'white'})
    fig,ax=plt.subplots(figsize=(13.8,6.8),facecolor='white')
    ax.set_xlim(0,14);ax.set_ylim(0,7.0);ax.axis('off')
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.03)

    def box(x,y,w,h,title,lines,tint=PALE_BLUE):
        border=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=.07',
                              fc=tint,ec=NAVY,lw=1.05)
        ax.add_patch(border)
        ax.text(x+w/2,y+h-.36,title,ha='center',va='center',fontsize=11.5,
                color=NAVY,weight='bold',clip_on=False)
        # All body strings have deliberate short line lengths and consistent padding.
        ax.text(x+w/2,y+(h-.53)/2, '\n'.join(lines),ha='center',va='center',
                fontsize=10.6,linespacing=1.4,color=SLATE,clip_on=False)
        return border

    def arrow(p,q):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,
                                    linewidth=1.15,color=BLUE,shrinkA=0,shrinkB=0))

    ax.text(7,6.67,'Finite-horizon bank-distress modelling framework',ha='center',
            color=NAVY,weight='bold',fontsize=17)
    ax.text(7,6.29,'Regulatory inputs, constrained HJB approximation, and conditional diagnostics',
            ha='center',color=SLATE,fontsize=10.2)
    top=[
      (.38,4.12,3.06,1.62,'BANK INPUTS',['Equity, HQLA and 30-day NCOF','Gross loans and NPL','Borrowing and sale capacities']),
      (3.78,4.12,3.06,1.62,'NORMALIZED STATES',['w = equity / minimum equity','inverse LCR = NCOF / HQLA','d = NPL / gross loans']),
      (7.18,4.12,3.06,1.62,'ADMISSIBLE CONTROLS',['LCR and NSFR inequalities','Asset sales and borrowing','Institutional capacity bounds']),
      (10.58,4.12,3.06,1.62,'HJB COMPUTATION',['Absorbing distress events','Backward survival recursion','Semi-Lagrangian interpolation']),
    ]
    for x,y,w,h,title,lines in top:box(x,y,w,h,title,lines)
    for x in [3.44,6.84,10.24]:arrow((x,4.93),(x+.34,4.93))
    # Conditional outputs. The lower boxes are computational consequences, not input data.
    low=[
      (1.15,1.48,3.5,1.52,'CONDITIONAL RISK',['Survival and boundary probability','State-dependent capital threshold'],PALE_GRAY),
      (5.25,1.48,3.5,1.52,'CONTROL REGIMES',['Feasible borrowing and sales','Conditional action comparisons'],PALE_GRAY),
      (9.35,1.48,3.5,1.52,'NUMERICAL DIAGNOSTICS',['Spatial, temporal and control checks','Surrogate approximation tests'],PALE_GRAY),
    ]
    for x,y,w,h,title,lines,tint in low:box(x,y,w,h,title,lines,tint)
    # Place branch line in whitespace; final arrows terminate at box tops.
    arrow((12.10,4.10),(12.10,3.55))
    ax.plot([2.90,12.10],[3.55,3.55],lw=1.10,color=BLUE)
    for x in [2.90,7.0,11.10]:arrow((x,3.55),(x,3.00))
    ax.text(7,.58,'Public financial-statement ratios are descriptive proxies, not substitutes for regulatory model inputs.',
            ha='center',color=SLATE,fontsize=9.3)
    fig.savefig(output,dpi=240,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    return output


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',default=str(Path(__file__).resolve().parent/'paper_assets/v4/01_model_workflow.png'))
    args=p.parse_args()
    print(build_figure(args.output))
