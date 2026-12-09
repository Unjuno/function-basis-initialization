"""Rebuild the descriptive figure directly from the frozen v003 summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / 'experiments/guarded_cascade_v003/results/summary.json').read_text())
OUT = ROOT / 'results/research_review_20261209'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.labelcolor': '#334155',
                     'text.color': '#17243b', 'axes.edgecolor': '#cbd5e1',
                     'savefig.facecolor': 'white'})
blue, teal, orange = '#5371a2', '#18776b', '#c87a33'
fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
fig.subplots_adjust(left=.06, right=.98, bottom=.27, top=.78, wspace=.36)
fig.suptitle('検証点の配置を変えた新規実験：無雑音192関数', x=.06, y=.96, ha='left', fontsize=17, fontweight='bold')
fig.text(.06, .875, '既知3段sin・11係数 ／ 訓練96点・検証96点 ／ 比較の方法ごとに観測192点', fontsize=11)

clean = S['conditions']['clean']
labels = ['内側96点\n直接法', '内側96点\n切替法', '内80＋外16点\n直接法', '内80＋外16点\n切替法']
values = [clean[l][m]['full'] for l,m in [('interior','direct'),('interior','strict'),('mixed','direct'),('mixed','strict')]]
ax=axs[0]
bars=ax.bar(np.arange(4), values, color=[blue,orange,blue,teal], width=.65)
ax.set(ylim=(0,192), ylabel='検証・内外評価点で合格した関数数', title='1  精度を保った対象数')
ax.set_xticks(np.arange(4), labels, fontsize=8)
ax.set_yticks([0,48,96,144,192])
for bar,n in zip(bars,values): ax.text(bar.get_x()+bar.get_width()/2,n+3,str(n),ha='center',fontweight='bold')
ax.grid(axis='y', alpha=.15);ax.set_axisbelow(True)

ax=axs[1]
v=[clean[l]['strict']['harm_upper']*100 for l in ('interior','mixed')]
bars=ax.bar([0,1], v, color=[orange,teal],width=.55)
ax.axhline(5,color='#a33d3d',ls='--',lw=1.2)
ax.text(1.46,5.12,'目標5%',ha='right',color='#a33d3d',fontsize=9)
ax.set(ylim=(0,10),ylabel='害確率の保守的片側95%上限（%）',title='2  直接法の成功を失うリスク')
ax.set_xticks([0,1],['内側96点\n切替法','内側80＋外側16点\n切替法'],fontsize=9)
for j,(bar,n) in enumerate(zip(bars,v)):
    ax.text(j,n+.25,f'{n:.2f}%',ha='center',fontweight='bold')
    ax.text(j,.4,f'観測された害：{[4,0][j]}/192',ha='center',fontsize=8,color='white')
ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)

ax=axs[2]
z=clean['mixed']['strict']
rows=[z['residual_calls'],z['cpu']]
v=np.array([r['ratio'] for r in rows]);lo=np.array([r['p05'] for r in rows]);hi=np.array([r['p95'] for r in rows])
ax.bar([0,1],v,color=[teal,blue],width=.55)
ax.errorbar([0,1],v,yerr=np.array([v-lo,hi-v]),fmt='none',ecolor='#17243b',capsize=5,lw=1.5)
ax.axhline(1,color='#64748b',lw=1,ls=':')
ax.axhline(.9,color='#a33d3d',lw=1,ls='--')
ax.set(ylim=(0,1.12),ylabel='同じ配置の直接法に対する比',title='3  回数削減とCPUは別指標')
ax.set_xticks([0,1],['残差評価回数\n一次指標','CPU時間の合算\n副次指標'],fontsize=9)
for j,r in enumerate(rows):
    ax.text(j,r['p95']+.035,f"上限 {r['p95']:.4f}",ha='center',fontsize=9)
    ax.text(j,.08,f"比 {r['ratio']:.4f}",ha='center',fontsize=9,color='white')
ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.text(.06,.125,'線分はbootstrap 5–95百分位。一次判定は「害上限5%未満」かつ「残差評価回数比の上限0.90未満」。',fontsize=9)
fig.text(.06,.075,'外側16点は正解を観測した校正点。有限評価点の合格であり、未観測領域の保証や元素の認定ではない。',fontsize=9)
fig.text(.06,.025,'Xeon Platinum 8573C / 2.30 GHz記録時（非固定）/ 4 worker / BLAS各1 / float64 / 残差バッチ96点。CPUは構成要素の合算。',fontsize=8,color='#64748b')
fig.savefig(OUT/'guarded_cascade_v003_results.png',dpi=190)
fig.savefig(OUT/'guarded_cascade_v003_results.pdf')
plt.close(fig)
print('Wrote research result figure from summary.json')
