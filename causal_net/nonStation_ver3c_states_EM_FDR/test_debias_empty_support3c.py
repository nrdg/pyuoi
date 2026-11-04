"""Exercise repeated DDP steps when FDR selects no off-diagonal edges."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from PrismDeBias_Workhorse3c import DebiasActiveSetGLM, build_debias_active_set


class EmptyDebiasSupportTest(unittest.TestCase):
    def test_repeated_ddp_steps_with_empty_and_nonempty_dale_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group('gloo', init_method=(Path(directory) / 'rendezvous').as_uri(),
                                    rank=0, world_size=1)
            try:
                for selected in (False, True):
                    mask = np.zeros((3, 3), dtype=bool)
                    mask[0, 1] = selected
                    active = build_debias_active_set(np.zeros((3, 3)), mask,
                                                     np.array([1, -1, 1]), 0.01)
                    model = DebiasActiveSetGLM(
                        3, 1, 5., active['dale_i'], active['dale_j'], active['dale_sign'],
                        active['free_i'], active['free_j'], active['u_init'], active['v_init'],
                        np.zeros((1, 3), dtype=np.float32))
                    self.assertEqual(model.u.requires_grad, selected)
                    wrapped = DistributedDataParallel(model)
                    optimizer = torch.optim.Adam(wrapped.parameters(), lr=0.01)
                    for _ in range(3):
                        optimizer.zero_grad()
                        prediction = wrapped(torch.ones((4, 3)), torch.ones((4, 1)), 0.01)
                        loss = (prediction - 1.).square().mean()
                        loss.backward()
                        optimizer.step()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(torch.any(model.B != 0))
                    self.assertEqual(model.u.grad is not None, selected)
            finally:
                dist.destroy_process_group()


if __name__ == '__main__':
    unittest.main()
