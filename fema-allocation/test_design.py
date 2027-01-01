import unittest
from design import CASES,jobs,next_share,scales

class Checks(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(CASES)),28)
        self.assertEqual(len(set(jobs())),120)
    def test_rule(self):
        for rule in ("corrected","adaptive","strong","random","fixed40","fixed60","equal"):
            for m in (4,6,8,10):
                for coin in (0,1):
                    for energy in ([0,0],[1,1],[1,4],[9,0],[0,12]):
                        w=next_share(rule,energy,[1,1],coin)
                        self.assertTrue(.049999<=w<=.950001)
                        self.assertAlmostEqual(sum((.5/v)**2/2 for v in scales(m,w)),.5/m**2)
        self.assertEqual(next_share('corrected',[1,2],[2,3],0),.5)
        self.assertAlmostEqual(next_share('corrected',[5,2],[1,1],0),.55)
        self.assertAlmostEqual(next_share('strong',[4,1],[1,1],0),.65)
        self.assertAlmostEqual(next_share('adaptive',[4,1],[1,1],0),.55)
        self.assertEqual(next_share('random',[4,1],[1,1],0),.35)
        self.assertEqual(next_share('random',[4,1],[1,1],1),.65)

if __name__=="__main__":unittest.main()
