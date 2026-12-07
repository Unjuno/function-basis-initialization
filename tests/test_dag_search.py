import unittest
import numpy as np
from fbi.dag_search import *
from fbi.translation import predict as old_predict
class DAGTests(unittest.TestCase):
    def test_canonical_swap(self):
        a=(((0,(0,)),(1,(0,)),(2,(1,2))),(0,3))
        b=(((1,(0,)),(0,(0,)),(2,(1,2))),(0,3))
        self.assertEqual(canon(a),canon(b))
        self.assertFalse(valid((((0,(0,)),(1,(0,))),(2,))))
    def test_chain_and_jacobian(self):
        x=np.linspace(-1.9,1.8,29);g=(((1,(0,)),(1,(0,1))),(0,2))
        p=np.array([2,.3,1.4,.7,.2,0.1,1.1,-.2])
        # graph order: first w,b; second xw,prevw,b; output xw,hw,b
        arm={'seq':['sin','sin'],'top':'chain','slots':8}
        old=p[[0,1,2,3,4,6,5,7]]
        np.testing.assert_allclose(predict(p,g,x),old_predict(old,arm,x),atol=1e-14)
        y,J=predict(p,g,x,jac=True)
        for j in range(len(p)):
            e=np.zeros(len(p));e[j]=1e-6
            np.testing.assert_allclose(J[:,j],(predict(p+e,g,x)-predict(p-e,g,x))/2e-6,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(predict(p,g,x,dx=True)[1],(predict(p,g,x+1e-6)-predict(p,g,x-1e-6))/2e-6,rtol=1e-6,atol=1e-7)
    def test_all_template_jacobians_and_budget(self):
        q=load(CONFIG);rng=np.random.default_rng(111);x=rng.uniform(-2,2,19)
        for g in templates(q):
            self.assertTrue(valid(g));self.assertEqual(canon(g),g)
            self.assertLessEqual(slots(g),q['max_slots'])
            p=rng.uniform(-1,1,slots(g));_,J=predict(p,g,x,jac=True)
            for j in range(len(p)):
                e=np.zeros(len(p));e[j]=1e-6
                np.testing.assert_allclose(J[:,j],(predict(p+e,g,x)-predict(p-e,g,x))/2e-6,rtol=1e-5,atol=1e-6)
        self.assertGreaterEqual(len(templates(q)),q['fit_budget'])
    def test_random_and_mutation(self):
        q=load(CONFIG);r=np.random.default_rng(419)
        for i in range(200):
            g=random_graph(r,q);self.assertEqual(g,allowed(g,q))
            z=mutate(g,r,q)
            if z is not None:self.assertEqual(z,allowed(z,q))
    def test_task_boundary(self):
        q=load(CONFIG);ts=tasks(q)
        self.assertEqual(len(ts),120);self.assertEqual(len({tuple(t['identity']) for t in ts}),120)
        for t in ts:
            d=observed(t,q);self.assertNotIn('yt',d)
            d=observed(t,q,True);self.assertEqual(len(d['xt']),512)
if __name__=='__main__':unittest.main()
