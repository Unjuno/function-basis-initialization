"""Recompute only the two posthoc descriptive summaries; no fits or file writes."""
from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parent
protocol = json.loads((root / 'protocol.json').read_text())
controls = json.loads((root / 'selection.json').read_text())['best_control']
with (root / 'case_results.csv').open() as f:
    cases = list(csv.DictReader(f))
with (root / 'confirmation.csv').open() as f:
    raw = list(csv.DictReader(f))
lookup = {(r['task'], int(r['seed']), r['method']): r for r in cases}
raw_lookup = {(r['task'], int(r['seed']), r['method'], int(r['repeat'])): r for r in raw}

def compare(method, baseline, repeat=None):
    times, errors, successes = [], [], []
    for seed in protocol['confirmation_seeds']:
        tr, er, hits, bhits, failure = [], [], 0, 0, False
        for task in protocol['fixed_task_types']:
            bm = baseline[task] if isinstance(baseline, dict) else baseline
            if repeat is None:
                r, b = lookup[task, seed, method], lookup[task, seed, bm]
                error_key, fail_key = 'test_mse', 'failure'
            else:
                r, b = raw_lookup[task, seed, method, repeat], raw_lookup[task, seed, bm, repeat]
                error_key, fail_key = 'scored_test_mse', 'numerical_failure'
            tr.append((float(r['capped_hit_seconds']) + 1e-6) / (float(b['capped_hit_seconds']) + 1e-6))
            er.append(max(float(r[error_key]), 1e-15) / max(float(b[error_key]), 1e-15))
            hits += int(r['hit'])
            bhits += int(b['hit'])
            failure = failure or bool(int(r[fail_key]))
        tg, eg = float(np.exp(np.mean(np.log(tr)))), float(np.exp(np.mean(np.log(er))))
        times.append(tg)
        errors.append(eg)
        successes.append(tg <= .8 and eg <= 1 and hits >= bhits and not failure)
    return {'successful_blocks': int(sum(successes)), 'median_time_ratio': float(np.median(times)),
            'median_error_ratio': float(np.median(errors))}

expected_fixed = json.loads((root / 'fixed_control_sensitivity.json').read_text())['comparisons']
expected_repeats = json.loads((root / 'timing_sensitivity.json').read_text())['repetitions']
checks = 0
max_difference = 0.
for method in protocol['curvature_candidates']:
    for baseline in protocol['controls']:
        observed = compare(method, baseline)
        for name, value in observed.items():
            expected = expected_fixed[method][baseline][name]
            difference = abs(value - expected)
            max_difference = max(max_difference, difference)
            if not np.isclose(value, expected, rtol=1e-12, atol=1e-14):
                raise AssertionError((method, baseline, name, value, expected))
            checks += 1
    for repeat in range(2):
        observed = compare(method, controls, repeat)
        for name, value in observed.items():
            key = 'successes' if name == 'successful_blocks' else name
            expected = expected_repeats[method][str(repeat)][key]
            difference = abs(value - expected)
            max_difference = max(max_difference, difference)
            if not np.isclose(value, expected, rtol=1e-12, atol=1e-14):
                raise AssertionError((method, repeat, name, value, expected))
            checks += 1
print(json.dumps({'status': 'PASS', 'statistics_checked': checks,
                  'maximum_difference': max_difference,
                  'scope': 'Posthoc descriptive only. No fits or added statistical samples.'}, indent=2))
