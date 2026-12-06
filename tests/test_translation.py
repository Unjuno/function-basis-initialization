import unittest
import numpy as np
from fbi.translation import arms,predict
class TestTranslation(unittest.TestCase):
    def test_jacobian(self):
        rng=np.random.default_rng(443);x=rng.uniform(-2,2,31)
        aa=arms();self.assertEqual(len(aa),52);self.assertEqual(len({a['id'] for a in aa}),52)
        for a in aa:
            p=rng.uniform(-1,1,a['slots']);v,J=predict(p,a,x,True)
            np.testing.assert_allclose(v,predict(p,a,x))
            h=1e-6
            for i in range(len(p)):
                d=np.zeros_like(p);d[i]=h
                np.testing.assert_allclose(J[:,i],(predict(p+d,a,x)-predict(p-d,a,x))/(2*h),rtol=1e-5,atol=1e-6)
    def test_exact_same_activation(self):
        a={'seq':['sin'],'top':'parallel','slots':5};x=np.linspace(-2,2,21)
        np.testing.assert_allclose(predict([2,.3,1,0,0],a,x),np.sin(2*x+.3))
