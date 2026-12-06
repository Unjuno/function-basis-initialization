import unittest
import numpy as np
from fbi.layer_atlas import arms,masks,param_count,init_batch,loss_grad,forward,mask_for
class TestLayers(unittest.TestCase):
    def test_budget_and_degrees(self):
        aa=arms();self.assertEqual(len(aa),104)
        self.assertEqual(len({a["id"] for a in aa}),104)
        for a in aa:self.assertEqual(param_count(masks(a)),a["budget"])
        for k in ("block","cross"):
            m=mask_for(k)
            np.testing.assert_equal(m.sum(0),4);np.testing.assert_equal(m.sum(1),4)
    def test_gradient_and_pairing(self):
        aa={a["id"]:a for a in arms()}
        specs=[(aa["d2:relu-sin:cross"],11),(aa["d2:sin-relu:cross"],11)]
        W,B,M,c=init_batch(specs,{"initial_scale":2.})
        for p in W+B:np.testing.assert_equal(p[0],p[1])
        rng=np.random.default_rng(15);x=rng.normal(size=(7,2));y=rng.normal(size=7)
        loss,gw,gb=loss_grad(W,B,M,c,x,y)
        for l in range(len(W)):
            self.assertTrue(np.all(gw[l][M[l]==0]==0))
            i,j=np.argwhere(M[l][0]==1)[0]
            a=W[l][0,i,j];eps=1e-6
            W[l][0,i,j]=a+eps;p=np.mean((forward(W,B,c,x)[0][0]-y)**2)
            W[l][0,i,j]=a-eps;q=np.mean((forward(W,B,c,x)[0][0]-y)**2)
            W[l][0,i,j]=a
            self.assertAlmostEqual(gw[l][0,i,j],(p-q)/(2*eps),places=6)
if __name__=="__main__":unittest.main()
