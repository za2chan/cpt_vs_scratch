import unittest
import numpy as np
import pandas as pd
import torch
from run_eval_tuned import check_encoder_state, fc_datasets


def fake_state():
    return {'patch_embedding.value_embedding.weight': torch.zeros(512, 8),
            'patch_embedding.mask_embedding': torch.zeros(512),
            'encoder.block.0.layer.0.SelfAttention.q.weight': torch.zeros(384, 512),
            'head.linear.weight': torch.zeros(8, 512)}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.state = fake_state()
        self.keys = set(self.state)
        self.shapes = {k: v.shape for k, v in self.state.items()}

    def test_full_load_drops_head(self):
        wanted = check_encoder_state(self.keys, self.shapes, self.state)
        self.assertEqual(set(wanted), self.keys - {'head.linear.weight'})

    def test_missing_key_refused(self):
        state = dict(self.state); del state['patch_embedding.mask_embedding']
        with self.assertRaises(ValueError):
            check_encoder_state(self.keys, self.shapes, state)

    def test_unexpected_key_refused(self):
        state = dict(self.state); state['encoder.extra'] = torch.zeros(1)
        with self.assertRaises(ValueError):
            check_encoder_state(self.keys, self.shapes, state)

    def test_shape_mismatch_refused(self):
        state = dict(self.state); state['patch_embedding.mask_embedding'] = torch.zeros(1024)
        with self.assertRaises(ValueError):
            check_encoder_state(self.keys, self.shapes, state)

    def test_stray_model_key_refused(self):
        keys = self.keys | {'normalizer.affine_weight'}
        shapes = {**self.shapes, 'normalizer.affine_weight': (1,)}
        with self.assertRaises(ValueError):
            check_encoder_state(keys, shapes, self.state)


class ForecastSplitTests(unittest.TestCase):
    def test_forecast_target_disjoint_and_scaler(self):
        df = pd.DataFrame({'TimeStamp': pd.date_range('2020-01-01', periods=4000, freq='10min'),
                           'v': np.arange(4000, dtype=float)})
        ds, meta = fc_datasets(df, 'v', 10, 144)
        for left, right in [('train', 'val'), ('val', 'test')]:
            self.assertLessEqual(meta['splits'][left]['target_end_max_exclusive'], meta['splits'][right]['target_start_min'])
        boundary = meta['splits']['val']['target_start_min']
        self.assertAlmostEqual(meta['scaler_mean'], np.mean(np.arange(boundary)), places=4)
        self.assertEqual(ds['train'][0][0].shape, (1, 512))

    def test_gap_and_outliers(self):
        df = pd.DataFrame({'TimeStamp': pd.date_range('2020-01-01', periods=12000, freq='10min'),
                           'v': np.arange(12000, dtype=float), 'outlier': 0})
        df.loc[4000:5000, 'outlier'] = 1
        df.loc[8000:, 'TimeStamp'] += pd.Timedelta(hours=1)
        ds, _ = fc_datasets(df, 'v', 10, 36)
        for dataset in ds.values():
            for t in dataset.starts:
                self.assertFalse(t-512 <= 5000 and t+36 > 4000)
                self.assertFalse(t-512 < 8000 < t+36)


if __name__ == '__main__':
    unittest.main()
