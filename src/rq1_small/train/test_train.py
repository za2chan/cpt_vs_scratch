import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data import N_PATCHES, SEQ_LEN, TrainStream, ValStream, WindowCache, input_mask, patch_mask
from schedule import branch_step, decay_lr, stable_lr


def fake_cache(root, n_train=100, n_val=20, padded=(3, 7)):
    root = Path(root)
    rng = np.random.default_rng(0)
    rng.standard_normal((n_train, SEQ_LEN)).astype('float32').tofile(root/'train_windows.bin')
    rng.standard_normal((n_val, SEQ_LEN)).astype('float32').tofile(root/'val_windows.bin')
    (root/'cache_config.json').write_text(json.dumps({'config_hash': 'fake', 'n_train': n_train, 'n_val': n_val, 'seq_len': SEQ_LEN}))
    (root/'pad_lengths.json').write_text(json.dumps({'train': {str(i): 500 for i in padded}, 'val': {}}))
    return WindowCache(root)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = fake_cache(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_epoch_is_permutation_without_replacement(self):
        s = TrainStream(self.cache, seed=0, batch_size=8, start=0, stop=100)
        self.assertEqual(s.steps_per_epoch, 12)                      # 100 // 8, drop_last
        for epoch in (0, 1):
            seen = np.concatenate([s.indices(epoch*12 + k) for k in range(12)])
            self.assertEqual(len(seen), 96)
            self.assertEqual(len(np.unique(seen)), 96)
        e0 = np.concatenate([s.indices(k) for k in range(12)])
        e1 = np.concatenate([s.indices(12 + k) for k in range(12)])
        self.assertFalse(np.array_equal(e0, e1))                      # a new order every epoch

    def test_same_seed_same_batches_any_start(self):
        a = TrainStream(self.cache, 3, 8, 0, 30)
        b = TrainStream(fake_cache(self.tmp.name), 3, 8, 17, 30)    # fresh object, mid-stream start
        for step in (17, 23, 29):
            x, y = a.batch(step), b.batch(step)
            self.assertEqual((x['idx_hash'], x['mask_hash']), (y['idx_hash'], y['mask_hash']))
            np.testing.assert_array_equal(x['x'].numpy(), y['x'].numpy())

    def test_different_seed_different_order(self):
        a, b = TrainStream(self.cache, 0, 8, 0, 5), TrainStream(self.cache, 1, 8, 0, 5)
        self.assertNotEqual(a.batch(0)['idx_hash'], b.batch(0)['idx_hash'])

    def test_rows_match_indices(self):
        s = TrainStream(self.cache, 0, 8, 0, 5)
        b = s.batch(2)
        np.testing.assert_array_equal(b['x'].numpy(), np.asarray(self.cache.windows('train'))[s.indices(2)])

    def test_val_fixed_masks(self):
        a, b = ValStream(self.cache, 8), ValStream(fake_cache(self.tmp.name), 8)
        self.assertEqual(len(a), 3)
        np.testing.assert_array_equal(a[1]['patch_mask'].numpy(), b[1]['patch_mask'].numpy())


class MaskTests(unittest.TestCase):
    def test_counts_and_padding(self):
        obs = np.array([512] * 50 + [500] * 50, dtype=np.int16)
        pm = patch_mask(obs, np.random.default_rng(0))
        masked = (pm == 0).sum(1)
        self.assertTrue((masked[:50] == 19).all())                   # int(64 * 0.3)
        self.assertTrue((masked[50:] == 18).all())                   # int(62 * 0.3)
        self.assertTrue((pm[50:, :2] == 1).all())                    # padded patches never masked
        im = input_mask(obs)
        self.assertTrue((im[50:, :12] == 0).all() and (im[50:, 12:] == 1).all() and (im[:50] == 1).all())

    def test_uniform_choice(self):
        pm = patch_mask(np.full(20000, 512, dtype=np.int16), np.random.default_rng(1))
        rate = (pm == 0).mean(0)
        self.assertLess(np.abs(rate - 19 / N_PATCHES).max(), 0.02)


class ScheduleTests(unittest.TestCase):
    def test_warmup_stable(self):
        self.assertAlmostEqual(stable_lr(0, 1.0), 1 / 500)
        self.assertAlmostEqual(stable_lr(499, 1.0), 1.0)
        self.assertEqual(stable_lr(57599, 1e-4), 1e-4)

    def test_branch_points(self):
        self.assertEqual([branch_step(n) for n in (2000, 4000, 8000, 16000, 32000, 64000, 11780)],
                         [1800, 3600, 7200, 14400, 28800, 57600, 10602])
        with self.assertRaises(ValueError):
            branch_step(2005)

    def test_decay_endpoints(self):
        peak = 1e-4
        self.assertLess(abs(decay_lr(57600, 64000, peak) - peak) / peak, 1e-6)
        self.assertAlmostEqual(decay_lr(63999, 64000, peak), 0.1 * peak)
        lrs = [decay_lr(s, 2000, peak) for s in range(1800, 2000)]
        self.assertTrue(all(a >= b for a, b in zip(lrs, lrs[1:])))
        with self.assertRaises(ValueError):
            decay_lr(1799, 2000, peak)


if __name__ == '__main__':
    unittest.main()
