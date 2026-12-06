import unittest
import numpy as np
from fbi.motifs import tent,windowed,phase_mod,graph,library,select,predict_record
class MotifTests(unittest.TestCase):
    def test_graph_exact_identities(self):
        x=np.linspace(-2,2,1001)
        np.testing.assert_allclose(graph(tent(.2,.3),x),np.maximum(0.,1-abs(x-.2)/.3),atol=1e-14)
        np.testing.assert_allclose(graph(windowed(.1,.3,9.,.7),x),np.exp(-.5*((x-.1)/.3)**2)*np.sin(9*x+.7),atol=1e-14)
        np.testing.assert_allclose(graph(phase_mod(9.,3.,1.5,.1),x),np.sin(9*x+1.5*np.sin(3*x)+.1),atol=1e-14)
    def test_slot_counts_and_dictionary_size(self):
        self.assertEqual(tent(0,.2)["slots"],9)
        self.assertEqual(windowed(0,.2,1,0)["slots"],12)
        self.assertEqual(phase_mod(1,2,3,0)["slots"],6)
        a,b,c=library();self.assertEqual(len(b),len(c));self.assertLess(len(a),len(b))
    def test_selection_has_budget_and_predicts_known_atom(self):
        g=windowed(0,.3,7.,.2)
        x=np.linspace(-1,1,64); xv=x+.001
        d={"x":x,"xv":xv,"y":.3+.2*x+2*graph(g,x),"yv":.3+.2*xv+2*graph(g,xv)}
        result=select([g],d,{"slot_budget":14,"ridge":1e-7})
        self.assertEqual(result["slots"],14)
        self.assertLess(np.mean((predict_record(result,[g],xv)-d["yv"])**2),1e-12)
        self.assertEqual(select([g],d,{"slot_budget":13,"ridge":1e-7})["ids"],[])
if __name__=="__main__":unittest.main()
