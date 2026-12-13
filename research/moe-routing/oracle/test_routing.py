"""No models needed. Run python -B -m unittest test_routing.py in this folder."""
import math
import random
import unittest

from routing import routed, time_budget

class ExpertMassTests(unittest.TestCase):
    def test_uniform(self):
        for active in (4, 8, 16):
            for x in (-1000., 0., 900.):
                w = routed([x] * 256, active)
                self.assertEqual(w, {i: 0.125 for i in range(active)})

    def test_direct_probability_and_shared_expert(self):
        rng = random.Random(118909)
        for _ in range(2048):
            x = [rng.uniform(-20., 20.) for _ in range(256)]
            p = [math.exp(z) for z in x]
            total = math.fsum(p)
            p = [z/total for z in p]
            top = sorted(range(256), key=p.__getitem__, reverse=True)
            d = math.fsum(p[i] for i in top[:8])
            base = routed(x, 8)
            out = [rng.uniform(-1., 1.) for _ in range(256)]
            shared = 1.37
            y = shared + math.fsum(base[i] * out[i] for i in base)
            for r in (4, 8, 16):
                w = routed(x, r)
                self.assertEqual(list(w), top[:r])
                for i in w:
                    self.assertAlmostEqual(w[i], p[i]/d, places=13)
                for i in w.keys() & base.keys():
                    self.assertEqual(w[i], base[i])
                v = shared + math.fsum(w[i]*out[i] for i in w)
                self.assertLessEqual(abs(v-y), abs(math.fsum(w.values())-1.) + 1e-14)

    def test_reject_bad(self):
        for x,k in (([],1),([0]*32,0),([1]*16,17),([math.inf]*16,16),([math.nan]*16,8)):
            with self.assertRaises(ValueError): routed(x,k)
        self.assertAlmostEqual(time_budget(1728,1311), 1728/1311)

if __name__ == "__main__":
    unittest.main()
