"""Check the hashed corpus and the boundary for optional private rescoring."""
import csv
import hashlib
import sys
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wti_rescore import verify_headline_hashes
import gdelt_sentiment_durable as scorer

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ROOT / 'data/gdelt_headlines_20190923_20260921_merged/exports'
SCORES = ROOT / 'data/gdelt_sentiment_20190923_20260921_merged'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


class PrivateInputTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'headline': 'Example headline', 'batch_date_utc': '2023-01-01'}]
        self.hashes = [{'index': '0', 'headline_sha256': hashlib.sha256(
            self.rows[0]['headline'].encode('utf-8')).hexdigest(),
            'batch_date_utc': '2023-01-01'}]

    def test_exact_headline_is_accepted(self):
        verify_headline_hashes(self.rows, self.hashes)

    def test_changed_headline_is_rejected(self):
        self.rows[0]['headline'] += ' changed'
        with self.assertRaises(ValueError):
            verify_headline_hashes(self.rows, self.hashes)

    def test_changed_date_is_rejected(self):
        self.rows[0]['batch_date_utc'] = '2023-01-02'
        with self.assertRaises(ValueError):
            verify_headline_hashes(self.rows, self.hashes)

    def test_changed_order_is_rejected(self):
        self.hashes[0]['index'] = '1'
        with self.assertRaises(ValueError):
            verify_headline_hashes(self.rows, self.hashes)

    def test_missing_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            verify_headline_hashes([], self.hashes)


class PrivatePathTests(unittest.TestCase):
    def test_private_input_path_and_checksum_are_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / 'private-source.csv'
            private.write_text('headline,batch_date_utc,publisher\nExample,2023-01-01,Example\n')
            (root / 'coverage.csv').write_text('batch_date_utc\n2023-01-01\n')
            job = {'headline_sha256': scorer.fingerprint(private),
                   'coverage_sha256': scorer.fingerprint(root / 'coverage.csv')}
            with patch.object(scorer, 'HEADLINES', private), patch.object(scorer, 'INPUT', root):
                scorer.validate_inputs(job)
                rows, coverage = scorer.input_rows()
                self.assertEqual(rows[0]['headline'], 'Example')
                self.assertEqual(len(coverage), 1)
                private.write_text('changed')
                with self.assertRaises(ValueError):
                    scorer.validate_inputs(job)


class ReleasedCorpusTests(unittest.TestCase):
    def test_hash_inventory_and_scores_are_aligned(self):
        hashes = read_csv(EXPORTS / 'headline_hashes.csv')
        scores = read_csv(SCORES / 'headline_scores.csv')
        self.assertEqual(len(hashes), 9803)
        self.assertEqual(len(scores), len(hashes))
        self.assertEqual(set(hashes[0]), {'index', 'headline_sha256', 'batch_date_utc'})
        self.assertFalse({'headline', 'url', 'publisher'} & scores[0].keys())
        for index, (headline, score) in enumerate(zip(hashes, scores, strict=True)):
            self.assertEqual(headline['index'], str(index))
            self.assertRegex(headline['headline_sha256'], r'^[0-9a-f]{64}$')
            for key, value in headline.items():
                self.assertEqual(value, score[key])

    def test_hash_only_scores_reconstruct_the_preserved_daily_means(self):
        groups = {}
        for row in read_csv(SCORES / 'headline_scores.csv'):
            groups.setdefault(row['batch_date_utc'], []).append(row)
        for day in read_csv(SCORES / 'daily_sentiment.csv'):
            rows = groups.get(day['batch_date_utc'], [])
            self.assertEqual(len(rows), int(day['headlines_scored']))
            if not rows:
                self.assertEqual(day['mean_crudebert_score'], '')
                self.assertEqual(day['mean_finbert_score'], '')
                continue
            for model, column in [('crude', 'mean_crudebert_score'), ('finbert', 'mean_finbert_score')]:
                mean = np.mean([float(row[f'{model}_score']) for row in rows])
                np.testing.assert_allclose(mean, float(day[column]), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
