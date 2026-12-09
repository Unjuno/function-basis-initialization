"""Essential integration checks on unrelated small fixtures, never study targets."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import fitter
import models
import run
import teachers


class PipelineChecks(unittest.TestCase):
    def test_restricted_configuration_has_no_teacher_information(self):
        q = json.loads((Path(__file__).with_name('config.json')).read_text())
        clean = run.q_fit(q)
        self.assertEqual(set(clean), {'fitting', 'thresholds', 'arms', 'scramble_seed'})
        q['teacher'] = {'hidden_private_information': 'changed'}
        q['confirmation'] = {'families': ['changed']}
        q['root_seeds']['confirmation'] += 100
        self.assertEqual(clean, run.q_fit(q))

    def test_small_fixture_through_library_fit_and_standalone_deployment(self):
        q = json.loads((Path(__file__).with_name('config.json')).read_text())
        q['root_seeds'] = {k: 99810000 + i for i, k in enumerate(q['root_seeds'])}
        q['teacher'].update(n_train=64, max_nfev=2)
        q['observations'].update(n_train=24, n_val=17, n_test=31, n_outer=32)
        q['fitting'].update(development_max_nfev=2, max_nfev=2)
        with threadpool_limits(1):
            dev_t = [teachers.train_teacher(s, q) for s in teachers.specifications(q, 'development')]
            dev_r = [fitter.fit_development(teachers.observations(t, q), run.q_fit(q)) for t in dev_t]
            library = fitter.build_library(dev_r, run.q_fit(q))
            target = teachers.train_teacher(teachers.specifications(q, 'confirmation')[0], q)
            obs = teachers.observations(target, q)
            result = fitter.fit_confirmation(obs, library, run.q_fit(q))
            dep = run.make_selection_bundle(target, result, library, q)
        self.assertEqual(len(dep['models']), 8)
        for label in run.POLICIES:
            model = dep['models'][label]['bundle']
            self.assertEqual(set(model), {'schema', 'kind', 'graph', 'p', 'head'})
            self.assertEqual(model['head'], target['bundle']['head'])
            serialized = run.canonical(model)
            standalone = json.loads(serialized)
            r = result['records'][result['selections'][label]]
            p = np.array(r['p'] if label.endswith('_fit') else r['p0'])
            arm = models.candidate_bank()[r['graph_id']]
            local = models.predict(p, arm, obs['xv']) * obs['sd'] + obs['mu']
            expected = teachers.head_predict(target['bundle']['head'], obs['xv'], local)
            np.testing.assert_allclose(models.deploy_predict(standalone, obs['xv']), expected, rtol=2e-13, atol=2e-13)
            self.assertEqual(models.deployment_sizes(standalone)['json_bytes'], len(serialized))
            self.assertLess(models.deployment_sizes(standalone)['scalar_count'], 57)
        private_changed = copy.deepcopy(target)
        private_changed['family'] = 'not_visible_to_fitter'
        private_changed['training']['train_rmse'] = 999.
        self.assertEqual(run.canonical(run.serialized_observations(teachers.observations(private_changed, q))),
                         run.canonical(run.serialized_observations(obs)))
        self.assertEqual(set(obs), {'id', 'fit_seed', 'x', 'y', 'xv', 'yv', 'mu', 'sd'})
        self.assertNotIn('teacher', result)

    def test_primary_extreme_outcomes_and_uncertain_boundary(self):
        q = json.loads((Path(__file__).with_name('config.json')).read_text())
        def rows(k):
            return [{'split': 'confirmation', 'policy': 'warm_fit', 'family': f, 'success': int(i < k)}
                    for f in q['confirmation']['families'] for i in range(32)]
        self.assertEqual(run.primary_summary(rows(32), q)['decision'], 'PASS')
        self.assertEqual(run.primary_summary(rows(0), q)['decision'], 'FAIL')
        self.assertEqual(run.primary_summary(rows(16), q)['decision'], 'UNCERTAIN')


if __name__ == '__main__':
    unittest.main()
