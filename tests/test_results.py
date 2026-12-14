import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
from summarize import summarize


class EndpointTests(unittest.TestCase):
    def load(self, name):
        return json.loads((ROOT / 'data' / (name + '.json')).read_text())

    def test_matrix_and_metrics(self):
        for name, count in [('initial', 27), ('matched', 9)]:
            rows = self.load(name)
            self.assertEqual(len(rows), count)
            self.assertEqual(len({(r['model'], r['recipe'], r['seed']) for r in rows}), count)
            for r in rows:
                self.assertEqual(r['step'], 1500)
                self.assertEqual(len(r['mode_counts']), 10)
                self.assertEqual(r['covered_modes'], sum(n >= 20 for n in r['mode_counts']))
                self.assertAlmostEqual(r['accepted_fraction'], sum(r['mode_counts']) / 2000, places=6)
                self.assertTrue(all(0 <= r[k] <= 1 for k in ('feature_precision', 'feature_recall')))
                counts = [n for n in r['mode_counts'] if n]
                effective = math.exp(-sum((n / sum(counts)) * math.log(n / sum(counts)) for n in counts)) if counts else 0
                self.assertAlmostEqual(r['effective_modes'], effective, places=5)

    def test_published_means(self):
        initial = summarize(self.load('initial'))
        matched = summarize(self.load('matched'))
        self.assertAlmostEqual(initial['vanilla', 'label-smoothing']['covered_modes'], 8/3)
        self.assertEqual(initial['dcgan', 'baseline']['feature_recall'], 0)
        self.assertAlmostEqual(matched['dcgan', 'baseline']['covered_modes'], 29/3)
        self.assertAlmostEqual(matched['dcgan', 'baseline']['feature_recall'], .8507, places=4)


if __name__ == '__main__':
    unittest.main()
