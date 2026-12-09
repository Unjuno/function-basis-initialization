# budget-transfer-v001 — results (2026-12-10)

**Primary decision: UNCERTAIN.** A new synthetic learned-block pilot, not a direct replication of v001. At 32 total student fits/teacher, with 1,280 development fits charged to each library policy and amortized over 128 targets, rank-warm (22 online fits) succeeds on 69/128 and uniform-cold (32 online fits) on 63/128. Paired wins/losses 10/4, difference +4.6875 pp; frozen one-sided 95% Hoeffding lower and upper bounds -16.9477 / +26.3227 pp; exploratory stratified bootstrap interval [-0.78125,10.15625] pp. The improvement threshold was >5 pp. Equal candidate-fit counts (4096 per policy portfolio), not equal end-to-end CPU/FLOPs.

| Total candidate budget | uniform-cold | uniform-warm | rank-cold | rank-warm | rank-scrambled |
|---:|---:|---:|---:|---:|---:|
|12|53|40|45|47|43|
|16|55|49|54|60|53|
|24|60|58|62|65|60|
|32|63|61|68|69|63|

Equal online 22 fits: rank-cold 68 vs uniform-cold 58, +7.8125 pp, 10 wins/0 losses, exploratory bootstrap interval [3.90625,12.5] pp. Rank-warm vs rank-cold +0.78125 pp, interval [-3.90625,6.25] pp. Rank-warm vs rank-scrambled +4.6875 pp, interval [0,10.15625] pp. Secondary contrasts not adjusted for multiplicity. Rank restricts/repeats the top eight graphs while uniform cycles all twenty, so task-specific ranking vs concentration is not isolated. Next trial should include random eight and global fixed eight controls, fresh teachers and a preplanned paired interval. OOD rank-warm 3/32 vs uniform-cold 2/32. Exterior: no success at any prefix of any of five policies across 160 evaluation teachers. Scalar count 57 to 18; successful rank-warm JSON ratio median .326235, range .317804–.335366. No certified elements.

## Verification and limits

Protocol public before fit: 27500eecef23dee88933628eef3dd39fac247ada. Source hash and selection-record hashes public before test: f8c3884617bde78bcc63d3c2fc355270c9cce96d. The frozen local source is published verbatim as gzip/base64 in study.py.gz.b64 (Git blob d2796a9d4e57893bcf4512b9b524fbb1e358b45a). All 25,600 binary prefix outcomes are in outcomes.json. Full original raw records and independent verifier have been produced locally and a compact reproducibility package is supplied to the project owner in chat; the large coefficient/prediction artifacts have NOT been uploaded to GitHub in this pass. The public code permits refitting, not checking all original stored coefficients without that package. No external preregistration or peer review claimed.

Full independent verification (no import of study.py): PASS, 58,272,325 numeric scalar checks, max absolute difference 9.094947017729282e-13, 192 teachers, 1,280 development / 25,600 online candidates. Compact package verification: PASS, 928,325 numeric scalar checks with same maximum discrepancy, omits direct comparison with reconstructible full candidate prediction tensor. These are numerical consistency checks, not additional statistical samples or full optimizer replay. Original summary SHA256 7d607ca47f26f051a8ef53ae2f2718caea6bafda0edcddf9e61a09669c1a660e; full evaluation SHA256 8f1e0944c0e528f533e7a0e0bf20eada95e8e91a4a232b0e643af848cd4478da; compact evaluation SHA256 b18d7ecad24ffa6a337b3189166c2be2fe4931eee534e183f3cb7b86623b5b96.

Runtime CPython 3.13.5, NumPy 2.3.5, SciPy 1.17.0, OpenBLAS 0.3.30, float64, Xeon Platinum 8573C (2300 MHz snapshot, not fixed), four processes, 96 student residual points/256 teacher, online candidate batch 32. Parent snapshot shows NumPy BLAS 5/SciPy BLAS 1; confirmation workers request 1 via threadpoolctl, development-worker effective counts not recorded. Full 32-batch CPU times median .04988s uniform-cold and .04416s rank-warm; not actual 22-versus-32 latency or a speed claim. Development candidate CPU 1.635s; shared teacher CPU 43.426s. Teacher cap status 0 on 156/160 evaluation teachers (124/128 confirmation); no exclusions. RNG keys include split/family/task index, not strict metadata blinding. Fixed port, synthetic scalar inputs; no domain-wide certification.

## Decode the exact source and recompute from scratch

```sh
cd experiments/budget_transfer_v001
python -c "import gzip,base64,pathlib; pathlib.Path('study.py').write_bytes(gzip.decompress(base64.b64decode(pathlib.Path('study.py.gz.b64').read_text())))"
sha256sum study.py
# expected 9dd9ce042247149397bb45ac82b8981c3e2792d0017a096e58d57e3ad2ccb240
python -m pip install numpy==2.3.5 scipy==1.17.0 threadpoolctl==3.6.0
python study.py fit --out rerun
python study.py evaluate --out rerun
```

The evaluation file is around 424 MiB; allow sufficient disk and memory. For public outcome-only verification without refitting:

```python
import base64, gzip, json, numpy as np
o=json.load(open('outcomes.json'))
s=np.unpackbits(np.frombuffer(gzip.decompress(base64.b64decode(o['data'])),dtype=np.uint8)).reshape(o['shape'])
d=s[:128,3,21].astype(int)-s[:128,0,31].astype(int)
assert (int(s[:128,3,21].sum()),int(s[:128,0,31].sum()))==(69,63)
assert (int((d==1).sum()),int((d==-1).sum()))==(10,4)
print(d.mean(), d.mean()-np.sqrt(2*np.log(20)/128), d.mean()+np.sqrt(2*np.log(20)/128))
```
