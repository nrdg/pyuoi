"""Check vectorized batches against the original row-wise DataLoader."""
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from PrismEM_Workhorse3c import PairDataset, make_pair_loader


class VectorizedLoaderTest(unittest.TestCase):
    def test_exact_batches_shards_shuffle_and_live_state_updates(self):
        yp = np.arange(23 * 5, dtype=np.float32).reshape(23, 5)
        yc = yp + 0.5
        c = np.eye(2, dtype=np.float32)[np.arange(23) % 2]
        for world, rank in ((1, 0), (4, 0), (4, 3)):
            for shuffle in (False, True):
                ctx = SimpleNamespace(is_dist=world > 1, world_size=world, rank=rank)
                loader, sampler = make_pair_loader(yp, yc, c, SimpleNamespace(batch_size=4), ctx, shuffle)
                reference_dataset = PairDataset(yp, yc, c)
                old_sampler = DistributedSampler(reference_dataset, num_replicas=world, rank=rank,
                                                 shuffle=shuffle, drop_last=False) if world > 1 else None
                old_loader = DataLoader(reference_dataset, batch_size=4, sampler=old_sampler,
                                        shuffle=shuffle if old_sampler is None else False,
                                        drop_last=False, pin_memory=True, num_workers=0)
                for epoch in (3, 4):
                    c[:] = np.eye(2, dtype=np.float32)[(np.arange(23) + epoch) % 2]
                    if sampler is not None:
                        sampler.set_epoch(epoch)
                        old_sampler.set_epoch(epoch)
                    torch.manual_seed(91)
                    expected = list(old_loader)
                    torch.manual_seed(91)
                    actual = list(loader)
                    self.assertEqual(len(actual), len(expected))
                    self.assertEqual(len(loader), len(old_loader))
                    for before, after in zip(expected, actual):
                        for x, y in zip(before, after):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                            self.assertTrue(y.is_contiguous())


if __name__ == '__main__':
    unittest.main()
