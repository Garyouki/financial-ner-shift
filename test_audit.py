import unittest
from audit import summarize, DOMAINS

rows = [dict(model="demo", domain=d, seed=1, f1=f)
        for d, f in zip(DOMAINS, [.8, .6, .4])]


class TestAudit(unittest.TestCase):
    def test_paired(self):
        self.assertAlmostEqual(summarize(rows)[1]["delta_pp"], -20)

    def test_invalid(self):
        for bad in ([], rows[:-1], rows + rows, [dict(r, f1="nan") for r in rows]):
            with self.assertRaises(ValueError):
                summarize(bad)
