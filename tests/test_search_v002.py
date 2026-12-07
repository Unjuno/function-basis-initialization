import unittest
from collections import Counter
import numpy as np
from fbi import search_v002 as s
from fbi import dag_search as b
class TestStratified(unittest.TestCase):
    def test_quota_and_templates(self):
        q=s.load(s.CONFIG);r=np.random.default_rng(22)
        self.assertEqual(Counter(s.schedule(q,r)),{2:7,3:7,4:8})
        for n in (2,3,4):
            self.assertGreaterEqual(sum(len(g[0])==n for g in b.templates(q)),q['quota'][str(n)])
            seen=set()
            for i in range(10):
                g=s.random_n(r,q,n,seen);self.assertEqual(len(g[0]),n);self.assertEqual(b.allowed(g,q),g);seen.add(g)
    def test_data_boundary_and_reference(self):
        q=s.load(s.CONFIG);ts=s.tasks(q);self.assertEqual(len(ts),120)
        self.assertEqual(len({tuple(t['identity']) for t in ts}),120)
        for f in q['families']:
            t=next(t for t in ts if t['family']==f);d=s.observed(t,q)
            self.assertNotIn('yt',d);self.assertEqual(len(s.observed(t,q,True)['xt']),512)
            rs=s.reference(d,q)
            for k in s.REFS:
                for n,z in enumerate(rs[k]['fits'],1):
                    self.assertEqual(s.matrix(k,n,d['x'],q).shape,(96,n))
                    self.assertEqual(len(z['p']),n)
                    np.testing.assert_allclose(b.error(s.matrix(k,n,d['xv'],q)@z['p'],d['yv']),z['val'])
    def test_small_run(self):
        q=s.load(s.CONFIG);t={'id':'fixture','family':'windowed','identity':[1,8,9],'scale':2.,'center':0.,'width':.5,'phase':.1,'mod':1.,'depth':.5}
        d=s.observed(t,q);r=s.one_task((t,q))
        self.assertEqual(len(r['searches']),8)
        for a in r['searches']:
            self.assertEqual(len(a['fits']),32)
            if a['method']!='unstrat_adaptive':self.assertEqual(Counter(len(z['g'][0]) for z in a['fits'][10:]),{2:7,3:7,4:8})
if __name__=='__main__':unittest.main()
