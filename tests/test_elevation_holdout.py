"""Leakage checks for complete-pass, leave-one-elevation-out splits."""
import unittest
import numpy as np

from src.experiments.elevation_holdout import ANGLES, make_fold, audit_split


class ElevationSplitTests(unittest.TestCase):
    def setUp(self):
        tracks, angles, labels = [], [], []
        base = {name: [] for name in ("train", "val", "calibration", "test")}
        tid = 0
        for label in range(7):
            for angle in ANGLES:
                for repeat in range(8):
                    name = "train" if repeat < 5 else ("val", "calibration", "test")[repeat-5]
                    ids = np.arange(tid*24, (tid+1)*24)
                    base[name].extend(ids)
                    tracks.extend([tid]*24)
                    angles.extend([angle]*24)
                    labels.extend([label]*24)
                    tid += 1
        self.base = {k: np.asarray(v, dtype=int) for k,v in base.items()}
        self.meta = dict(track_id=np.array(tracks), maximum_elevation_deg=np.array(angles),
                         label=np.array(labels), snr_db=np.tile(np.linspace(-10,20,24), tid))

    def test_all_six_folds_and_exactly_once_out_of_fold_testing(self):
        tests = []
        for angle in ANGLES:
            groups = make_fold(self.base, self.meta, angle)
            self.assertEqual({k:len(v) for k,v in groups.items()},
                             dict(train=4200,val=840,calibration=840,seen_test=840,test=1344))
            self.assertTrue(np.all(self.meta["maximum_elevation_deg"][groups["test"]] == angle))
            tests.extend(groups["test"])
        np.testing.assert_array_equal(np.sort(tests), np.arange(len(self.meta["label"])))

    def test_partial_pass_rejected(self):
        groups = make_fold(self.base, self.meta, 90)
        groups["test"] = groups["test"][1:]
        with self.assertRaisesRegex(ValueError, "Partial pass"):
            audit_split(groups, self.meta, 90)

    def test_target_elevation_in_training_rejected(self):
        groups = make_fold(self.base, self.meta, 90)
        groups["train"] = np.sort(np.r_[groups["train"], groups["test"][:24]])
        with self.assertRaisesRegex(ValueError, "Held-angle leakage"):
            audit_split(groups, self.meta, 90)

    def test_shared_validation_pass_rejected(self):
        groups = make_fold(self.base, self.meta, 90)
        groups["val"] = np.sort(np.r_[groups["val"], groups["train"][:24]])
        with self.assertRaisesRegex(ValueError, "Shared passes"):
            audit_split(groups, self.meta, 90)

    def test_smoke_uses_complete_passes_and_all_classes(self):
        groups = make_fold(self.base, self.meta, 90, smoke=True)
        for ids in groups.values():
            self.assertEqual(len(ids), 168)
            np.testing.assert_array_equal(np.bincount(self.meta["label"][ids]), [24]*7)


if __name__ == "__main__":
    unittest.main()
