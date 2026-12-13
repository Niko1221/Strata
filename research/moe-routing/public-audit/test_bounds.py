"""Small exact enumeration including all ties."""
import itertools, unittest
from fractions import Fraction
from margin_bounds import bounds, exact


class Check(unittest.TestCase):
    def test_small(self):
        self.assertEqual(exact(0,0),1)
        self.assertEqual(exact(4,0),Fraction(1,8))
        self.assertEqual(exact(6,1),Fraction(1,8))
        for n in range(1,7):
            ys=list(itertools.product((0,1),repeat=n))
            paired={}
            for a in ys:
                for b in ys:
                    p=exact(sum(x>y for x,y in zip(a,b)),sum(x<y for x,y in zip(a,b)))
                    paired.setdefault((sum(a),sum(b)),set()).add(p)
            for (u,v),vals in paired.items():
                self.assertEqual(bounds(n,u,v),(min(vals),max(vals)))
    def test_battery(self):
        for u,v in [(144,157),(139,157),(150,157),(142,161),(155,161)]:
            low,high=bounds(210,u,v)
            self.assertLess(low,Fraction(1,20))
            self.assertGreater(high,Fraction(1,20))
    def test_input(self):
        for counts in [(3,2,4),(0,0,0),(3,-1,2)]:
            with self.assertRaises(ValueError):bounds(*counts)

if __name__=="__main__":unittest.main()
