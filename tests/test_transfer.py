import unittest
import itertools
import numpy as np
from fbi import transfer as t
from fbi import dag_search as b
class TestTransfer(unittest.TestCase):
    def test_library_controls(self):
        q=t.load(t.CONFIG);lib=t.library(q);self.assertEqual(len(lib),13);self.assertEqual(sum(z['wire_control'] is not None for z in lib),7)
        for z in lib:
            g,a=z['original'],z['activation_control']
            self.assertEqual(b.slots(g),b.slots(a));self.assertNotEqual(b.canon(g),b.canon(a));self.assertEqual(g[1],a[1])
            self.assertEqual(tuple(p for _,p in g[0]),tuple(p for _,p in a[0]))
            self.assertEqual(sorted(k for k,_ in g[0]),sorted(k for k,_ in a[0]))
            if z['wire_control']:
                w=z['wire_control'];self.assertEqual(t.degrees(g),t.degrees(w));self.assertEqual(b.slots(g),b.slots(w));self.assertNotEqual(b.canon(g),b.canon(w))
    def test_pair_jacobian_and_square(self):
        r=np.random.default_rng(112);x=r.uniform(-2,2,41)
        for pair in itertools.combinations_with_replacement(range(4),2):
            p=r.uniform(-1,1,7)
            for mode in t.PRODUCTS:
                y,J=t.pair_predict(p,pair,mode,x,True)
                for j in range(7):
                    e=np.zeros(7);e[j]=1e-6
                    np.testing.assert_allclose(J[:,j],(t.pair_predict(p+e,pair,mode,x)-t.pair_predict(p-e,pair,mode,x))/2e-6,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(t.pair_predict(p,pair,'product',x),t.square_expansion(p,pair,x),atol=1e-14)
    def test_paired_initialization(self):
        q=t.load(t.CONFIG);z=t.library(q)[0];task=t.tasks(q)[0];d=t.s.observed(task,q)
        a=b.init(z['original'],d['x'],d['y'],11,q['bound']);c=b.init(z['activation_control'],d['x'],d['y'],11,q['bound'])
        k=sum(len(p)+1 for _,p in z['original'][0])
        np.testing.assert_array_equal(a[:k],c[:k])
    def test_task_count(self):
        q=t.load(t.CONFIG);ts=t.tasks(q);self.assertEqual(len(ts),100);self.assertEqual(len({tuple(z['identity']) for z in ts}),100)
        self.assertNotIn('yt',t.s.observed(ts[0],q))
if __name__=='__main__':unittest.main()
