import unittest
import numpy as np
from fbi.audit_relu_knots import canonical,predict,peaks

class TestReLUCanonical(unittest.TestCase):
    def test_equivalence_and_scaling_permutation(self):
        rng=np.random.default_rng(881)
        x=np.linspace(-2,2,401)
        w=rng.uniform(.1,3,20)*rng.choice([-1,1],20)
        b,c=rng.normal(size=(2,20));d=.4
        original=np.maximum(x[:,None]*w+b,0)@c+d
        p=rng.permutation(len(w));s=np.exp(rng.normal(size=len(w)))
        np.testing.assert_allclose(predict(x,*canonical(w,b,c,d)),original,atol=1e-12)
        np.testing.assert_allclose(predict(x,*canonical((s*w)[p],(s*b)[p],(c/s)[p],d)),original,atol=1e-12)
    def test_training_peak_locations(self):
        x=np.linspace(-1,1,129)
        y=abs(x+.5)+2*abs(x)+3*abs(x-.5)
        np.testing.assert_allclose(np.sort(peaks(x,y)),[-.5,0,.5])
