"""The fixed-SNR transfer plot must never silently relabel binned data."""
import unittest
import pandas as pd

from src.plotting.elevation_transfer import ANGLES, SNR, aggregate_transfer
from src.experiments.elevation_fixed_snr import decode_pass


class FixedGridTests(unittest.TestCase):
    def setUp(self):
        self.seeds=(41,73,107,149,211)
        self.runs=pd.DataFrame([dict(held_angle=a,seed=s,snr_db=float(n),samples=672,accuracy_percent=80.)
            for a in ANGLES for s in self.seeds for n in SNR])

    def test_full_balanced_grid(self):
        table=aggregate_transfer(self.runs,self.seeds)
        self.assertEqual(len(table),66)
        self.assertTrue(table.seed_count.eq(5).all())

    def test_continuous_or_relabelled_snr_rejected(self):
        self.runs.loc[0,"snr_db"]=-9.8
        with self.assertRaisesRegex(ValueError,"Exact"):
            aggregate_transfer(self.runs,self.seeds)

    def test_missing_seed_rejected(self):
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            aggregate_transfer(self.runs.iloc[1:],self.seeds)

    def test_unequal_frame_counts_rejected(self):
        self.runs.loc[0,"samples"]=600
        with self.assertRaisesRegex(ValueError,"Inconsistent|inconsistent"):
            aggregate_transfer(self.runs,self.seeds)

    def test_independent_pass_indexing_covers_every_cell(self):
        keys={decode_pass(i,4) for i in range(7*11*4)}
        expected={(label,snr,rep) for label in range(7) for snr in range(11) for rep in range(4)}
        self.assertEqual(keys,expected)


if __name__=="__main__":
    unittest.main()
