import unittest
import numpy as np
from fbi.pilot_v002 import fit, predict, cv_select, comparison, folds_for
class V002Tests(unittest.TestCase):
    def test_ridge_and_guard(self):
        x=np.arange(-10,11,dtype=float)[:,None]
        y=np.column_stack([np.zeros(len(x)),1-2*x[:,0]])
        model=fit(x,y,{"method":"ridge","alpha":.1,"margin":.2})
        self.assertEqual(predict(model,[10]),1)
        self.assertEqual(predict(model,[-10]),0)
        model["spec"]["margin"]=100
        self.assertEqual(predict(model,[-10]),model["base"])
    def test_constant_baseline_and_cv_no_gain(self):
        x=np.arange(20)[:,None].astype(float);y=np.tile([0.,1.],(20,1))
        tasks=[{"family":str(i//10)} for i in range(20)]
        q={"folds":5,"ridge_alphas":[1.],"knn_neighbors":[3],"log_gain_margins":[0.],"cv_min_improvement":.05}
        j,res,folds=cv_select(x,y,tasks,q)
        self.assertEqual(j,0)
        self.assertTrue(np.all(np.bincount(folds)==4))
    def test_comparison(self):
        cfg={"error_floor":1e-12,"families":["a","b"]}
        q={"bootstrap_seed":1,"bootstrap_replicates":100,"practical_improvement":.1}
        a=np.array([.5,.5,.5,.5]);b=np.ones(4)
        r=comparison(a,b,["a","a","b","b"],cfg,q,True)
        self.assertAlmostEqual(r["relative_improvement"],.5)
        self.assertEqual(r["decision"],"PASS")
        self.assertEqual(comparison(b,b,["a","a","b","b"],cfg,q,True)["decision"],"FAIL")
if __name__=="__main__":unittest.main()
