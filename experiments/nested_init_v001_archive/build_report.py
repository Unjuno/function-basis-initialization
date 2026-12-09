"""Build the human-readable report and figures from sealed result summaries."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def main():
    dev=read('results_development/summary.json')
    confirm=read('results_confirm/summary.json')
    cascade=read('results_cascade_v001/summary.json')
    verdicts=[read(f'results_{p}/verification.json') for p in ('development','confirm','cascade_v001')]
    direct, adaptive=cascade['arms']['direct'],cascade['arms']['cascade']
    primary=cascade['primary']
    reduction=100*(1-primary['cpu']['ratio_of_stratified_means'])
    total_fits=sum(s['physical_fits'] for s in (dev,confirm,cascade))
    total_ls=sum(s['physical_ls'] for s in (dev,confirm,cascade))

    fig,axs=plt.subplots(2,2,figsize=(12.4,8.0),constrained_layout=True)
    fig.suptitle('Nested-phase fitting: initialization and validation-gated compute',fontsize=16,fontweight='bold')
    colors=['#235789','#e3a333','#b94a48']
    labels=['Direct\nmultistart','Staged\nrandom','Staged\ntangent']
    names=['direct','staged_random','staged_tangent']
    vals=[confirm['arms'][n]['passed']/96*100 for n in names]
    ax=axs[0,0]
    bars=ax.bar(labels,vals,color=colors,width=.60)
    ax.set_ylim(0,110);ax.set_ylabel('Validation + test success (%)')
    ax.set_title('A. Independent initialization comparison (n = 96)',loc='left',fontsize=11)
    for bar,n,v in zip(bars,names,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v+2,f"{confirm['arms'][n]['passed']}/96",ha='center',fontweight='bold')
    ax.text(.02,.08,'Tangent minus direct: -20.83 pp\n95% paired CI: [-29.17, -13.54] pp',transform=ax.transAxes,fontsize=9,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.93,pad=5))

    ax=axs[0,1]
    pos=np.arange(2); width=.32
    ax.bar(pos-width/2,[100*direct['passed']/192,100*adaptive['passed']/192],width,label='In-range success',color='#235789')
    ax.bar(pos+width/2,[100*direct['outer_pass']/192,100*adaptive['outer_pass']/192],width,label='Also passes outer grid',color='#9ab7c9')
    ax.set_xticks(pos,['Direct','Validation-gated cascade']);ax.set_ylim(0,111);ax.set_ylabel('Success (%)')
    ax.set_title('B. Fresh policy confirmation (n = 192)',loc='left',fontsize=11)
    for i,arm in enumerate([direct,adaptive]):
        ax.text(i-width/2,100*arm['passed']/192+2,f"{arm['passed']}/192",ha='center',fontweight='bold',fontsize=9)
        ax.text(i+width/2,100*arm['outer_pass']/192+2,f"{arm['outer_pass']}/192",ha='center',fontsize=9)
    ax.legend(loc='lower left',fontsize=8,frameon=True,facecolor='white',framealpha=.94)

    ax=axs[1,0]
    for i,arm in enumerate([direct,adaptive]):
        q=arm['cpu_seconds_quantiles']
        ax.errorbar(q[2],i,xerr=[[q[2]-q[1]],[q[3]-q[2]]],fmt='o',color=['#235789','#32826d'][i],capsize=6,markersize=8)
        ax.text(q[3]+.035,i,f'median {q[2]:.3f} s',va='center',fontsize=10)
    ax.set_yticks([0,1],['Direct','Cascade']);ax.set_ylim(-.55,1.55);ax.set_xlim(0,.98)
    ax.set_xlabel('Per-function CPU seconds (point = median, whisker = IQR)')
    ax.set_title('C. Actual compute on the same 192 functions',loc='left',fontsize=11)
    ax.text(.03,.91,f'Mean CPU ratio: {primary["cpu"]["ratio_of_stratified_means"]:.3f} ({reduction:.1f}% lower)\nOne-sided 95% bootstrap upper: {primary["cpu"]["bootstrap_upper_95"]:.3f}',transform=ax.transAxes,fontsize=9,va='top')

    ax=axs[1,1];ax.axis('off')
    ax.set_title('D. Prespecified policy criteria and limits',loc='left',fontsize=11)
    block=(f"Joint decision: {primary['decision']}\n\n"
           f"Harm: {primary['harm']['count']}/192 (direct passes, cascade fails)\n"
           f"Conservative 95% upper: {primary['harm']['upper_95']*100:.3f}% < 5%\n"
           f"CPU-ratio upper: {primary['cpu']['bootstrap_upper_95']:.3f} < 0.80\n\n"
           f"Early acceptance: {cascade['early_accepted']}/192; fallback: {cascade['fallback_count']}/192\n"
           "1 early acceptance missed the test maximum-error limit.\n"
           "Outer-grid success fell from 161 to 158.\n"
           "Known structure, noiseless, scalar inputs; no element certified.")
    ax.text(.02,.92,block,transform=ax.transAxes,fontsize=10,va='top',linespacing=1.4)
    for ax in axs.flat[:3]:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y' if ax is not axs[1,0] else 'x',alpha=.15)
        ax.set_axisbelow(True)
    fig.supxlabel('Intel Xeon Platinum 8573C; clock snapshot 2.30 GHz; 4 workers, BLAS 1 thread; float64; 96 training points.\nIn-range: [-2, 2], validation 96 / test 512; outer: 512 points. Timing is one-environment evidence.',fontsize=8)
    fig.savefig(ROOT/'results_overview.png',dpi=180)
    fig.savefig(ROOT/'results_overview.pdf')
    plt.close(fig)

    report=f'''# パラメータ元素研究：初期化の検証と計算の切替

2026-12-08（Asia/Tokyo）／nested-init-v001・cascade-v001

## 1. 〈本論〉

**正しい構造を与えても適合に失敗する問題について、新規304関数で実験を進めた。残差を使う段階的初期化は直接探索より悪く、採用根拠を得られなかった。一方、軽い段階法を検証し、基準未達なら直接探索へ切り替える方式は、区間内の害の許容幅とCPU削減の事前基準を両方満たした。**

自然学習されたネットワークからの元素認定は引き続き**0件**。今回の成果は、既知構造の適合を安定して評価するための実装・検証である。

![結果概要](results_overview.png)

### 1.1 目的から逆算した今回の位置

目的は、パラメータ／部分グラフの機能と合成可能性を調べ、再利用できる要素を発見すること。そのためには、ある構造が失敗したときに「表現できない」のか「最適化できなかった」のかを区別する能力が必要になる。

前回の正解構造による二重位相変調の適合は4/16、別実験で7/16だった。今回も同じ生成分布を使うが、全て新しいseedの関数である。今回directは24開始点・初期LS1216回であり、前回の2開始点より大きい予算を使う。**前回との差を初期化だけの因果効果とは解釈しない。** 今回の同じ上限を持つ3法の比較が一次実験である。

### 1.2 初期化の比較：新規96関数

開発用16関数の結果を保存した後、アルゴリズムを変更せず、新規96関数で確認した。

| 方法 | 区間内合格 | 同じ対象で外挿まで合格 | 各関数の非線形適合数 | 初期化LS回数 |
|---|---:|---:|---:|---:|
| 直接多始点探索 | **91/96（94.79%）** | 78/96 | 3段を24回 | 1216 |
| ランダムな段階的初期化 | 83/96（86.46%） | 71/96 | 1段4回→2段8回→3段12回 | 1216 |
| 残差接線による段階的初期化 | 71/96（73.96%） | 59/96 | 同上 | 1216 |

一次仮説は「残差接線法が直接法を10ポイント超改善する」。観測差は**−20.83ポイント**、対応のある層別bootstrap95%区間は**[−29.17,−13.54]ポイント**で、事前判定は**FAIL**。この実装・予算・生成分布では、残差接線法の優位性は支持されず、むしろ成功率が低かった。

同じなのはLS呼出回数、非線形適合数、各適合の残差評価上限80回である。LSの列数・モデルの深さ・実評価回数・実時間は異なる。等FLOP・等実時間比較とは記していない。接線法は追加の2列LSを使うため、初期候補は832個、他の2法は1216個である。

根拠：[事前条件](protocol.md)、[確認集計](results_confirm/summary.json)、[関数別結果](results_confirm/metrics.csv)、[独立検算](results_confirm/verification.json)。

### 1.3 失敗について分かったこと

**事実：** 残差接線法の不合格25件のうち22件では、12本すべての最終適合が反復上限前に停止していた。全3法で「選ばれた適合は不合格だが、別の保存済み最終適合は合格」という例は0件だった。単純な最終選択順位の変更だけでは今回の失敗を救えない。

**事後診断：** 直接法が成功し接線法が失敗した20件では、最終12本の予測をRMS距離.01でcomplete-linkage分類した類似群数の中央値が、直接法の先頭12本では9、ランダム段階法では3、接線法では1だった。ランダム段階法の成否はこの対象群の選定条件に含めていない。

**推論：** 段階法が似た予測へ集まり、独立な開始点の役割を失う可能性と整合する。ただし、この類似群は最適化盆地の同定ではない。浅い4本の集約は成功例にもほぼ同様に起きていたため、「浅い親の集約が失敗原因」とは断定できない。

根拠：[診断の解釈](failure_diagnostic/INTERPRETATION.md)、[全診断データ](failure_diagnostic/summary.json)、[診断コード](failure_diagnostic.py)。

### 1.4 計算の切替：別の新規192関数

上の96件を見た後で別のプロトコルを固定し、未使用seedの192関数で確認した。切替法は、ランダム段階法を実行して検証基準を満たせば受理し、満たさなければ直接探索を実行する。教師係数・評価点・外挿点は受理判断に使わない。

| 指標 | 常に直接探索 | 検証結果で切り替える方式 |
|---|---:|---:|
| 区間内合格 | 173/192（90.10%） | **176/192（91.67%）** |
| 同じ対象で外挿まで合格 | **161/192（83.85%）** | 158/192（82.29%） |
| CPU時間中央値［四分位範囲］ | 0.465秒［0.413,0.704］ | **0.279秒［0.209,0.513］** |
| CPU時間の観測範囲 | 0.303〜2.399秒 | 0.166〜1.797秒 |
| 残差評価回数の中央値 | 1133 | 406.5 |
| 非線形適合数・全体 | 4608 | 5544 |
| 初期化LS回数・全体 | 233472 | 280896 |

早期受理153件、直接探索への切替39件。切替時には先行した段階法の費用も全て含めている。適合本数・LS回数は増えるが、浅い段階や早く停止する適合が多いため、実残差評価回数と実CPU時間は小さくなった。

平均CPU時間は直接法0.586秒、切替法0.405秒。**層別平均CPU時間の比は0.6903、観測削減率は30.97%**。比の片側95%bootstrap上限は0.7534で、事前基準0.80未満を満たした。これは1環境での関数抽出変動に対する近似区間であり、別ハードウェアや別日の速度保証ではない。

成功率の差だけでは「悪化しない」と結論しない。**直接法が成功し切替法が失敗した対象は1件、逆は4件**。利得で害を相殺せず、害の母確率の片側95%上限を評価すると**4.7186%**で、事前許容幅5%未満を満たした。各層の97.5%Clopper–Pearson上限を平均し、2層に対する被覆をBonferroniで扱っている。

したがって、事前に定めた「害の上限5%未満、CPU比上限0.80未満」の共同判定は**PASS**。成功率の完全維持や一般的な優位性を証明したわけではない。

根拠：[切替プロトコル](cascade_protocol.md)、[集計](results_cascade_v001/summary.json)、[関数別結果](results_cascade_v001/metrics.csv)、[統計の導出](STATISTICS.md)、[独立検算](results_cascade_v001/verification.json)。

### 1.5 取り逃した具体例と外挿の制限

唯一の区間内の害はindex126だった。検証での閾値比は0.71167と合格したが、評価での最大絶対誤差は**0.05636**となり、基準**0.05**を超えた。評価RMSEは0.008606で合格しており、最大誤差を併用したため不合格と判定できた。

外挿では、直接法が成功して切替法が失敗した例が7件、逆が4件あり、合計は3件低下した。したがって、**この切替法を外挿性能や生成構造の回復を保証する手段としては採用しない。** 今回の採用範囲は、既知構造・既定分布・既定の区間内基準を用いる適合計算の実験用方策である。

### 1.6 変数・判定基準・実装前提

| 記号 | 意味（日本語） | SI単位 | 定義 | 定義域・前提 | 型 |
|---|---|---|---|---|---|
| x | 入力座標 | 1 | 正規化された1次元座標 | 訓練・検証・評価[-2,2] | 実数スカラー／ベクトル |
| y | 観測出力 | 1 | 訓練出力の平均と標準偏差で正規化 | 無雑音合成関数 | 実数スカラー／ベクトル |
| E_rms | RMSE | 1 | 各分割の二乗誤差平均の平方根 | 非負、合格上限.01 | 実数スカラー |
| E_max | 最大絶対誤差 | 1 | 各分割での絶対誤差最大値 | 非負、合格上限.05 | 実数スカラー |
| U_H | 害の母確率上限 | 1 | 2層の片側97.5%二項上限の平均 | [0,1]、事前基準.05未満 | 実数スカラー |
| t | 1対象のCPU時間 | s | process_timeの差 | 正実数、同一実行環境 | 実数スカラー |
| R | CPU時間比 | 1 | 切替法の層別平均を直接法の層別平均で割る | 正実数、片側上限.80未満 | 実数スカラー |

学習96点、検証96点、未使用評価512点、外側512点。検証と評価の両方でRMSEと最大絶対誤差の両基準を満たしたときだけ区間内合格。最終評価モデルは既知の3段sine構造、11個の実数係数、bounds±20。段階法の中間モデルは5個または8個の係数を持つ。解析微分と表現可能性の完全な導出・変数表・次元確認は[METHODS.md](METHODS.md)に記した。

Python3.12.16、NumPy2.3.5、SciPy1.17.0、OpenBLAS0.3.30、float64。NumPyはILP64、SciPyはLP64の別BLASビルド。Intel Xeon Platinum8573C、周波数表示スナップショット2.30GHz、4プロセス、BLAS各1スレッド、各残差評価は96訓練点を一括処理。固定クロックではない。量子化・zero-pointなし。初期出力係数は無制約LS後にclipするため、有界LSの厳密解とは呼ばない。開発・初回確認ではclip0件、切替確認のcascade側では27件発生した。

次元チェック：入力・位相・正規化出力・誤差は無次元。CPU比は秒／秒で無次元となる。物理的な時間・周波数をこの数値へそのまま読み替えない。

### 1.7 H / T / D / C / U

| 項目 | 初期化比較 | 切替方式 |
|---|---|---|
| H | 接線法が直接法を10ポイント超改善 | 害上限5%未満とCPU比上限0.80未満を両達成 |
| T | 新規96、対応比較、2層、bootstrap20000回 | 別の新規192、各層96、直接法との対応比較 |
| D | 95%区間上端も+.10未満のためFAIL | 4.7186%<5%、0.7534<0.80でPASS |
| C | 有限結合での線形化不良、予測多様性低下、直接法の独立開始点 | 早期受理の見逃し、fallback費用増、外挿劣化 |
| U | 有限関数・有限点・局所最適化・既知事前分布 | 同左＋CPU環境依存、二項仮定、bootstrap近似 |

確認集合は途中で増減せず、良い結果で早期停止していない。全てローカルの事前固定であり、外部タイムスタンプ付きの事前登録ではない。合成標準不確かさu_cと包含係数kは、物理測定モデルがないため設定していない。

### 1.8 ERROR CHECK

- 開発16、初期化確認96、切替確認192の計**304新規関数**。各実験の成功率は統合せず、開発結果を確認結果に混ぜていない。
- 実際の非線形適合**{total_fits:,}回**、初期化線形LS**{total_ls:,}回**を保存した。これらは計算数であり独立標本数ではない。
- 全適合係数、初期係数、候補生成、候補集合hash、最終選択、評価誤差、集計、bootstrapを別実装で監査した。最初の初期係数との差は全件0、保存誤差との差は最大**3.55e-15**。
- 全304対象の正解係数構成はbounds内。実装の再構成誤差は最大1.78e-15。表現可能性は適合成功の保証ではない。
- 切替39件のbaseline/fallback直接法は別々に実計算し、全係数・選択・評価回数が一致した。
- SciPyの残差・Jacobian回数を独自カウンタと照合した。停止コードと研究上の合否を区別した。
- 原本アーカイブの26項目hashを照合し、変更していない。今回の公開GitHubへの変更・pushは行っていない。
- 独立監査は保存記録と初期化の再計算であり、別環境・別最適化器による再学習ではない。

## 2. 〈応用・転用例〉

以下は転用案であり、この合成実験から各分野への有効性を実証したとは主張しない。

| 分野 | 今回の結果をどう使うか | 次に必要な証拠 |
|---|---|---|
| 信号処理 | 入れ子の位相変調を近似するとき、検証結果で計算を配分する | 雑音、未知の変調次数、実時間軸での評価 |
| システム同定・逆問題 | 表現不能と最適化失敗を、正解構造の陽性対照で区別する | 識別可能性、観測域外の予測、物理制約 |
| ニューラルネットワークの構造探索 | 候補部分グラフの適合を、最適化不足だけで棄却する危険を減らす | 生成族を伏せた探索、除去・再注入・別課題への転移 |

今の最短ルートは、切替関数を既知構造の適合用部品として保持し、外挿・雑音・文法外対象での受理条件を検証すること。その後に、学習済み教師から抽出した構造へ適用する。既知のsine生成式の再発見だけで元素認定を進めない。

## 3. 再実行と成果物

- `nested_init.py`：3法の実験、データ生成、解析Jacobian。
- `cascade.py`：`run_cascade(identity, observations)`と新規確認実験。
- `verify.py` / `verify_cascade.py`：元の予測・教師実装をimportしない独立監査。
- `protocol.md` / `cascade_protocol.md`：実行前に固定した条件。
- `METHODS.md` / `STATISTICS.md`：数式、変数表、証明、実装依存と限界。
- `results_*/frozen_fits.json.gz`：初期・最終の全係数、各適合の計算費用と選択記録。
- `results_*/metrics.csv` / `summary.json` / `verification.json`：関数別・集計・監査結果。
- `failure_diagnostic/`：事後診断。新しい一次検証と混同しない。
- `build_report.py`：同じ結果からこの報告と図を再作成。
- `SHA256SUMS`：同梱ファイルの完全性確認。

最初に展開したディレクトリで `sha256sum -c SHA256SUMS` を実行すると、保存された全ファイルの完全性を確認できる。

保存済み結果の監査をやり直す場合は、展開ディレクトリ全体を作業用にコピーし、そのコピー内で次を実行する。既存の監査結果を別名に残すのは、検証コードも上書きを拒否するためである。

```bash
mv results_development/verification.json results_development/verification_original.json
mv results_confirm/verification.json results_confirm/verification_original.json
mv results_cascade_v001/verification.json results_cascade_v001/verification_original.json
python3 verify.py --phase development
python3 verify.py --phase confirm
python3 verify_cascade.py
```

最適化を最初から再実行する場合は、元結果を残したまま新しいディレクトリへ必要なソースをコピーする。

```bash
python3 -m pip install -r requirements.txt
mkdir reproduction
cp nested_init.py cascade.py verify.py verify_cascade.py development_plan.md protocol.md cascade_protocol.md reproduction/
cd reproduction
python3 nested_init.py --phase development
python3 nested_init.py --phase confirm
python3 cascade.py
python3 verify.py --phase development
python3 verify.py --phase confirm
python3 verify_cascade.py
```

既存のresultsディレクトリがあると実験コードは停止し、上書きしない。検証コードも既存のverification.jsonを上書きしない。再監査では実行時間などが変わるため、元アーカイブのmanifest一致を求める作業と、作業コピーでの再監査を分ける。別環境では係数・停止位置・計算時間の一致を保証しない。

### 一次資料

測定値の一次根拠は同梱の係数・CSV・検証記録。外部資料は手法の定義を裏付ける。

1. [SciPy1.17.0 least_squares公式文書](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.least_squares.html)：有界非線形LS、解析Jacobian、nfevと停止条件。
2. Clopper, C.J. & Pearson, E.S. (1934), *Biometrika*26(4),404–413. [DOI](https://doi.org/10.1093/biomet/26.4.404)／[原著PDF](https://dornsife.usc.edu/sergey-lototsky/wp-content/uploads/sites/211/2025/06/Clopper-Pearson-Original.pdf)：二項確率を反転する信頼限界。

## 4. 〈次に考える問い〉

**区間内では合格しても外挿で壊れる構造を元素候補として認めるには、どの追加条件が必要か。**

## 〈50字超要約〉

残差を使う段階的初期化は同じ計算上限の直接探索に劣った。検証結果で計算を切り替える方法は新規192関数で平均CPUを約31%減らし、害の確率上限5%未満の基準も達成した。ただし早期受理の見逃し1件と外挿性能の低下があり、元素認定には至っていない。
'''
    (ROOT/'README.md').write_text(report,encoding='utf-8')
    print(json.dumps({'report':'README.md','figure':'results_overview.png',
                      'total_fits':total_fits,'total_ls':total_ls,'cpu_reduction_percent':reduction},indent=2))


if __name__=='__main__':
    main()
