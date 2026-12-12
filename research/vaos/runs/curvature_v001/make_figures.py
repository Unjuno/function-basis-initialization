"""Plot saved observations only; no model fits or changes to selection."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'figure.dpi':160})
labels={'baseline':'Selected control','diag_gn':'Diagonal GN','full_gn':'Full GN (fresh)',
        'cached_gn':'Full GN (refresh 10)','cached_gn_momentum':'GN (refresh 10) + momentum'}
colors={'baseline':'#334155','diag_gn':'#d99818','full_gn':'#cf4d2f','cached_gn':'#227bad','cached_gn_momentum':'#00876c'}
protocol=json.loads((ROOT/'protocol.json').read_text())
summary=json.loads((ROOT/'summary.json').read_text())
curves=list(csv.DictReader(open(ROOT/'curves.csv')))
lookup={}
for r in curves:
    key=(r['task'],int(r['seed']),int(r['repeat']),r['method'])
    if int(r['committed']):lookup.setdefault(key,[]).append((float(r['elapsed_seconds']),float(r['validation_mse'])))
grid=np.linspace(0,protocol['budget_seconds'],151)
fig,axs=plt.subplots(2,2,figsize=(12.5,8.3),layout='constrained')
for ax,task in zip(axs.ravel(),protocol['fixed_task_types']):
    baseline=summary['best_control'][task]
    for name in ['baseline']+protocol['curvature_candidates']:
        method=baseline if name=='baseline' else name
        seed_curves=[]
        for seed in protocol['confirmation_seeds']:
            repeats=[]
            for rep in range(2):
                points=sorted(lookup[(task,seed,rep,method)])
                ts=np.array([p[0] for p in points]);vs=np.array([p[1] for p in points])
                idx=np.maximum(0,np.searchsorted(ts,grid,side='right')-1)
                repeats.append(vs[idx])
            seed_curves.append(np.median(repeats,axis=0))
        arr=np.array(seed_curves);med=np.median(arr,axis=0)
        ax.plot(grid*1000,med,color=colors[name],label=labels[name],lw=2)
        if name in ('baseline','full_gn','cached_gn_momentum'):
            lo,hi=np.quantile(arr,[.25,.75],axis=0)
            ax.fill_between(grid*1000,lo,hi,color=colors[name],alpha=.08)
    ax.axhline(.1,color='#64748b',ls='--',lw=1)
    ax.set(yscale='log',xlabel='charged training time (ms)',ylabel='validation normalized MSE',
           title=task+'  |  control: '+baseline,xlim=(0,150))
    ax.grid(alpha=.15)
handles,names=axs[0,0].get_legend_handles_labels()
fig.legend(handles,names,loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Curvature and inertia at the same 150 ms budget',fontsize=16)
fig.savefig(OUT/'learning_time.png',bbox_inches='tight')
fig.savefig(OUT/'learning_time.pdf',bbox_inches='tight')
plt.close(fig)

blocks=list(csv.DictReader(open(ROOT/'seed_blocks.csv')))
fig,axs=plt.subplots(2,2,figsize=(11.5,8.5),layout='constrained')
for ax,method in zip(axs.ravel(),protocol['curvature_candidates']):
    data=[r for r in blocks if r['method']==method]
    x=np.array([float(r['geometric_time_ratio']) for r in data]);y=np.array([float(r['geometric_test_error_ratio']) for r in data])
    successes=np.array([int(r['success']) for r in data],dtype=bool)
    ax.scatter(x[~successes],y[~successes],color=colors[method],s=38,alpha=.65,edgecolor='white',linewidth=.4)
    ax.scatter(x[successes],y[successes],color='#00876c',marker='*',s=115,edgecolor='#164a39',linewidth=.5)
    ax.axvline(.8,color='#334155',ls='--',lw=1);ax.axhline(1,color='#334155',ls='--',lw=1)
    ax.set(xscale='log',yscale='log',xlabel='4-task geometric time ratio',ylabel='4-task geometric test-MSE ratio',
           title=f"{labels[method]}: {successes.sum()}/24, {summary['methods'][method]['verdict']}")
    ax.grid(alpha=.15)
    ax.text(.03,.03,'Target: x <= 0.8, y <= 1\nand no loss of target hits',transform=ax.transAxes,fontsize=8,
            bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
fig.suptitle('Each point is one independent seed block; lower-left is better',fontsize=14)
fig.savefig(OUT/'paired_seed_blocks.png',bbox_inches='tight')
fig.savefig(OUT/'paired_seed_blocks.pdf',bbox_inches='tight')
plt.close(fig)
print('saved figures',OUT)
