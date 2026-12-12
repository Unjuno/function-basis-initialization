"""Figures from saved results, no model selection or new learning trials."""
from pathlib import Path
import sys, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'cycloid_study'))
sys.path.insert(0,str(BASE/'toy'))
from nn_experiment import activation, TASKS
from run_toy import task as toy_task
OUT=BASE/'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':150,'savefig.facecolor':'white'})
colors={'relu':'#334155','cycloid_arc':'#e4572e','cycloid_ease':'#a855f7',
        'hermite_matched':'#a18256','momentum':'#008575','loss_cycloid_exact':'#bc3976',
        'lr_cosine':'#4477cc','lr_cycloid_x':'#86a11d','coordinate_cycloid_half':'#c28b05'}
labels={'relu':'ReLU + GD','cycloid_arc':'Cycloid arc','cycloid_ease':'Cycloidal easing',
        'hermite_matched':'Matched cubic','momentum':'ReLU + momentum',
        'loss_cycloid_exact':'Cycloid loss (exact)','lr_cosine':'Cosine LR',
        'lr_cycloid_x':'Cycloid-x LR','coordinate_cycloid_half':'Cycloid coordinates'}

# The geometry is explicit: fixed-input graph versus trainable-bias loss.
fig=plt.figure(figsize=(12.4,9.2),layout='constrained')
gs=fig.add_gridspec(2,2)
ax=fig.add_subplot(gs[0,0],projection='3d')
u=np.linspace(-1,1,51);xx,yy=np.meshgrid(u,u)
zz=np.maximum(xx,0)+np.maximum(yy,0)
ax.plot_surface(xx,yy,zz,cmap='viridis',linewidth=0,alpha=.92)
ax.set(xlabel='input x1',ylabel='input x2',zlabel='output',title='A. Two ReLUs: input-output surface')
ax.view_init(25,-135)
ax=fig.add_subplot(gs[0,1])
x=np.linspace(-1.25,1.25,801)
for m in ('relu','cycloid_arc','hermite_matched','cycloid_ease'):
    y,_=activation(x,m)
    ax.plot(x,y,label='ReLU' if m=='relu' else labels[m],color=colors[m],lw=2)
ax.set(xlabel='activation input (dimensionless)',ylabel='activation output',title='B. Candidate activation graphs; a = 0.5')
ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9)
ax=fig.add_subplot(gs[1,0])
fg,w0,_,opt=toy_task('two_relu_bias',100)
traces=np.load(BASE/'toy/trajectories.npz')
xg=np.linspace(-1.,1.05,120);yg=np.linspace(-1.,1.05,120);X,Y=np.meshgrid(xg,yg)
Z=np.array([fg(np.array([a,b]))[0] for a,b in zip(X.ravel(),Y.ravel())]).reshape(X.shape)
cf=ax.contourf(X,Y,Z,levels=np.geomspace(max(Z.min(),1e-6),Z.max(),24),norm=LogNorm(),cmap='Blues')
for meth,c,label in [('gd','#334155','GD'),('momentum09','#008575','Momentum'),
                     ('coordinate_cycloid_r05','#c28b05','Cycloid coordinate')]:
    p=traces['two_relu_bias_'+meth+'_path'][:101]
    ax.plot(p[:,0],p[:,1],color=c,label=label,lw=1.7)
ax.scatter(*w0,marker='o',color='black',s=24,zorder=10)
ax.scatter(*opt,marker='*',color='#e4572e',s=90,zorder=10)
ax.set(xlabel='trainable bias 1',ylabel='trainable bias 2',title='C. Actual two-bias loss and first 100 updates')
ax.legend(frameon=True,facecolor='white',framealpha=.9,fontsize=8)
fig.colorbar(cf,ax=ax,label='half-MSE',shrink=.75,ticks=[1e-5,1e-4,1e-3,.01,.1,1])
ax=fig.add_subplot(gs[1,1])
p=json.loads((BASE/'toy/supplementary_physics.json').read_text())
ratios=[p['gravity_cycloid_seconds']/p['gravity_straight_seconds'],
        p['overdamped_cycloid_time']/p['overdamped_straight_time']]
ax.barh(['Gravity + inertia','Gradient flow, no inertia'],ratios,color=['#008575','#e4572e'],height=.45)
ax.axvline(1,color='#334155',ls='--',lw=1)
for i,r in enumerate(ratios):ax.text(r+.015,i,f'{r:.4f} x',va='center')
ax.set(xlim=(0,1.3),xlabel='cycloid time / straight-path time',
       title='D. Same curves, different dynamics')
ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
fig.suptitle('Cycloid shape and learning dynamics are different choices',fontsize=16)
fig.savefig(OUT/'geometry_and_counterexample.png',bbox_inches='tight')
fig.savefig(OUT/'geometry_and_counterexample.pdf',bbox_inches='tight')
plt.close(fig)

rows=list(csv.DictReader(open(BASE/'cycloid_study/curves.csv')))
fig,axes=plt.subplots(2,2,figsize=(12.5,8.2),layout='constrained')
methods=('relu','cycloid_arc','hermite_matched','momentum','loss_cycloid_exact','lr_cosine')
for ax,task in zip(axes.ravel(),TASKS):
    for method in methods:
        rr=[r for r in rows if r['task']==task and r['method']==method]
        seeds=sorted(set(int(r['seed']) for r in rr))
        vals=np.array([[float(r['validation_mse']) for r in rr if int(r['seed'])==s] for s in seeds])
        steps=np.arange(0,601,10)
        med=np.median(vals,axis=0)
        ax.plot(steps,med,color=colors[method],label=labels[method],lw=2)
        if method in ('relu','cycloid_arc','momentum'):
            lo,hi=np.quantile(vals,[.25,.75],axis=0)
            ax.fill_between(steps,lo,hi,color=colors[method],alpha=.08)
    ax.axhline(.1,color='#64748b',ls='--',lw=1)
    ax.set(yscale='log',xlabel='gradient updates',ylabel='validation normalized MSE',title=task)
    ax.grid(alpha=.2)
handles,leglabels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,leglabels,loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('Held-out learning curves: median of 16 paired seeds per task',fontsize=15)
fig.savefig(OUT/'learning_curves.png',bbox_inches='tight')
fig.savefig(OUT/'learning_curves.pdf',bbox_inches='tight')
plt.close(fig)

s=json.loads((BASE/'cycloid_study/summary.json').read_text())
timing=json.loads((BASE/'cycloid_study/serial_timing_summary.json').read_text())
ms=['relu','hermite_matched','cycloid_arc','cycloid_ease','loss_cycloid_half','loss_cycloid_exact',
    'coordinate_cycloid_half','lr_cosine','lr_cycloid_x','momentum']
names=[labels.get(m,'Cycloid loss (regularized)') for m in ms]
fig,axs=plt.subplots(1,2,figsize=(12,6.5),layout='constrained')
y=np.arange(len(ms));cs=[colors.get(m,'#8d6990') for m in ms]
for ax,values,title,xlabel in [
    (axs[0],[s[m]['paired_test_mse_ratio_median'] for m in ms],
     'Final test error: paired median ratio','test MSE / matched ReLU MSE'),
    (axs[1],[timing['aggregate'][m]['median_cost_ratio_to_relu'] for m in ms],
     'CPU implementation cost for 600 updates','serial training time / ReLU time')]:
    ax.barh(y,values,color=cs,height=.63)
    ax.axvline(1,color='#334155',ls='--',lw=1)
    ax.set_yticks(y,names);ax.invert_yaxis();ax.set(xscale='log',title=title,xlabel=xlabel)
    ax.grid(axis='x',alpha=.15)
    for yi,v in zip(y,values): ax.text(v*1.04,yi,f'{v:.3f}',va='center',fontsize=9)
    ax.set_xlim(.25,max(values)*1.55)
fig.suptitle('Small float64 CPU study; lower is better in both panels',fontsize=15)
fig.savefig(OUT/'paired_results_and_cost.png',bbox_inches='tight')
fig.savefig(OUT/'paired_results_and_cost.pdf',bbox_inches='tight')
plt.close(fig)
print('figures complete',OUT)
